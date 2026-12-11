"""Read English station names and addresses using visual and language evidence."""

from math import exp, isfinite, log1p
import re

import cv2
import numpy as np

from ._primitives import ctc_loglik, trim
from .booth_language import BoothLanguage, tokens
from .layout import _norm, _window, locate_station_fields
from .model_hub import resolve_pack_file
from .visual import ENGLISH_ALTERNATE, VisualReader


BEAM_WIDTH = 12
TOP_PER_FRAME = 5
VISUAL_LIMIT = 2.5
LANGUAGE_WEIGHT = 0.45
LANGUAGE_LIMIT = 2.0
_NEG = float("-inf")
_NUMBER = re.compile(r"(?<![^\W_])\d+(?![^\W_])")
VISUAL_MODELS = {"Latn": ENGLISH_ALTERNATE, "Deva": "unroll_hin_cover_v1"}


def _logadd(a, b):
    high, low = max(a, b), min(a, b)
    return high + log1p(exp(low - high)) if isfinite(low) else high


def _visual_beam(probabilities):
    beam = {(): (0.0, _NEG)}
    logs = np.log(np.maximum(probabilities, 1e-12))
    for row in logs:
        labels = np.argsort(-row, kind="stable")[:TOP_PER_FRAME]
        next_beam = {}
        for prefix, (blank, emitted) in beam.items():
            total = _logadd(blank, emitted)
            _, old_emitted = next_beam.get(prefix, (_NEG, _NEG))
            next_beam[prefix] = (total + row[0], old_emitted)
            for label in labels:
                if label == 0 or row[label] < row[labels[0]] - 5:
                    continue
                repeated = bool(prefix and prefix[-1] == label)
                if repeated:
                    previous_blank, previous_emit = next_beam[prefix]
                    next_beam[prefix] = (previous_blank, _logadd(previous_emit, emitted + row[label]))
                extended = (*prefix, label)
                prev_blank, prev_emit = next_beam.get(extended, (_NEG, _NEG))
                previous = blank if repeated else total
                next_beam[extended] = (prev_blank, _logadd(prev_emit, previous + row[label]))
        beam = dict(sorted(next_beam.items(), key=lambda item: _logadd(*item[1]), reverse=True)[:BEAM_WIDTH])
    return [prefix for prefix in beam if prefix]


def decode_line(visual, language):
    """Rerank a small set of visual hypotheses with a bounded language score."""
    raw, confidence, (probabilities, charset) = visual
    result = {
        "raw": raw or None, "value": raw or None, "visual_value": raw or None,
        "visual_score": round(confidence, 5) if raw else None, "status": "unreadable",
    }
    if not raw.strip():
        return result
    result["status"] = "read" if confidence >= 0.70 else "low_visual_score"
    if confidence >= 0.94 or not len(probabilities):
        return result

    index = {char: label for label, char in enumerate(charset, 1)}
    baseline = tuple(index[char] for char in raw)
    choices = list(dict.fromkeys([baseline, *_visual_beam(probabilities)]))
    raw_labels = np.log(np.maximum(probabilities, 1e-12))
    scores = ctc_loglik(raw_labels, choices)
    candidates = sorted(zip(choices, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    visual_text = "".join(charset[label - 1] for label in candidates[0][0])
    visual_score = candidates[0][1]
    reference_length = len(visual_text)
    reference_tokens = len(tokens(visual_text, language.script))
    anchor_language = language.score(visual_text, reference_length, reference_tokens)
    numbers = _NUMBER.findall(visual_text)
    ranked = []
    for labels, score in candidates:
        delta = float(score - visual_score)
        if delta < -VISUAL_LIMIT:
            break
        text = "".join(charset[label - 1] for label in labels)
        if _NUMBER.findall(text) != numbers:
            continue
        change = language.score(text, reference_length, reference_tokens) - anchor_language
        bonus = max(-LANGUAGE_LIMIT, min(LANGUAGE_LIMIT, LANGUAGE_WEIGHT * change))
        ranked.append((delta + bonus, text, delta, bonus))
    _, value, delta, bonus = max(ranked, key=lambda row: row[0])
    result.update(
        value=value, visual_value=visual_text, ctc_log_likelihood_delta=round(delta, 5),
        language_bonus=round(bonus, 5),
    )
    if value != raw:
        result["status"] = "context_review" if value != visual_text else "visual_review"
    return result


def _split_devanagari(ink, regions):
    """Split merged lines at valleys between Devanagari headlines."""
    output = []
    for top, bottom in regions:
        if bottom - top < 23:
            output.append((top, bottom))
            continue
        headlines = []
        for row in range(top, bottom):
            amount = ink[row]
            if amount < 12 or (headlines and row - headlines[-1] < 8):
                continue
            neighbors = ink[max(top, row - 3):min(bottom, row + 4)]
            if amount == neighbors.max() and amount > 2.1 * np.median(neighbors):
                headlines.append(row)
        cuts = [top]
        for previous, current in zip(headlines, headlines[1:]):
            cut = min(range(previous + 6, current), key=lambda y: (ink[y], abs(y - current + 3)))
            cuts.append(cut)
        cuts.append(bottom)
        output.extend(zip(cuts, cuts[1:]))
    return output


def _line_regions(crop, script="Latn"):
    """Find lines in an already located field and preserve their reading order."""
    ink = (crop < 160).sum(axis=1)
    rows = np.flatnonzero((ink >= 1) & (ink < crop.shape[1] * 0.75))
    if not len(rows):
        return []
    lines = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)
    regions = [(max(0, int(line[0]) - 1), min(crop.shape[0], int(line[-1]) + 2))
               for line in lines if len(line) >= 3]
    return _split_devanagari(ink, regions) if script == "Deva" else regions


def _prepare_line(crop):
    # Retain thin terminal glyphs when the visual decoder trims its CTC frames.
    crop = trim(crop, margin=4, dark=170)
    return cv2.copyMakeBorder(crop, 0, 0, 2, 0, cv2.BORDER_CONSTANT, value=255)


class BoothReader:
    """Apply the state-specific prior only to a polling-station field."""

    def __init__(self, pack_path, visual=None):
        self.language = BoothLanguage.load(resolve_pack_file(pack_path))
        self.visual = visual or VisualReader(VISUAL_MODELS[self.language.script])

    @property
    def state(self):
        return self.language.metadata["state"]

    @property
    def script(self):
        return self.language.script

    def read_cover(self, image):
        regions = locate_station_fields(image, self.script)
        fields = {role: self.read(image, bbox, role) for role, bbox in regions.items()}
        if not fields:
            status = "region_missing"
        elif any(field["status"] != "read" for field in fields.values()):
            status = "needs_review"
        else:
            status = "read"
        return {"status": status, "fields": fields}

    def read(self, image, bbox, role):
        if role not in {"polling_station_name", "polling_station_address"}:
            raise ValueError(f"Unsupported polling-station field: {role}")
        if len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
            raise ValueError("Use normalized left, top, right, bottom coordinates")
        left, top, right, bottom = _window(image, bbox)
        crop = image[top:bottom, left:right]
        spans = _line_regions(crop, self.script)
        lines = []
        if spans:
            images = [_prepare_line(crop[a:b]) for a, b in spans]
            readings = self.visual.read(images, keep_probabilities=True)
            for (a, b), prediction in zip(spans, readings, strict=True):
                line = decode_line(prediction, self.language)
                line["bbox"] = _norm((left, top + a, right, top + b), image.shape)
                lines.append(line)
        raw = "\n".join(line["raw"] or "" for line in lines).strip()
        value = "\n".join(line["value"] or "" for line in lines).strip()
        return {
            "role": role, "state": self.state, "script": self.script, "bbox": bbox,
            "raw": raw or None, "value": value or None, "lines": lines,
            "status": ("unreadable" if not value else
                       "needs_review" if any(line["status"] != "read" for line in lines) else "read"),
        }


def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode image {path}")
    return image
