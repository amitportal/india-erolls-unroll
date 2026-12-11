"""Read the small bold print used beside English page heading labels."""

from functools import lru_cache
import json
import re

import cv2
import numpy as np

from .fields import heading_value


THRESHOLDS = (150, 128, 174, 105)
SIZE = (12, 16)
FEATURES = 3 + SIZE[0] * SIZE[1]


def _runs(columns):
    columns = np.flatnonzero(columns)
    return [(int(group[0]), int(group[-1]) + 1)
            for group in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1) if group.size]


def clean_header(crop):
    """Cut the value before nearby logos or rules."""
    ink = crop < 150
    if not ink.any():
        return crop
    crop = crop.copy()
    for y, row in enumerate(ink):
        if row.sum() > 0.45 * len(row) and any(end - start > max(30, len(row) // 3) for start, end in _runs(row)):
            crop[y, :] = 255
    spans = _runs((crop < 150).any(axis=0))
    if not spans:
        return crop
    for (_, end), (next_start, _) in zip(spans, spans[1:]):
        if next_start - end > max(23, int(1.6 * crop.shape[0])):
            return crop[:, :end + 2]
    return crop


def glyphs(crop, threshold):
    mask = crop < threshold
    spans = _runs(mask.any(axis=0))
    if not spans:
        return [], []
    glyph_vectors = []
    glyph_edges = []
    row_ink = mask.sum(axis=1)
    strong_rows = np.flatnonzero(row_ink >= min(row_ink.max(), max(1, mask.shape[1] // 30)))
    baseline = int(strong_rows[-1])
    for start, end in spans:
        cut = mask[:, start:end]
        rows = np.flatnonzero(cut.any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        resized = cv2.resize(cut[top:bottom].astype(np.float32), SIZE, interpolation=cv2.INTER_AREA)
        # Size and baseline resolve shapes such as O/o and hyphen/period.
        vector = np.concatenate((
            [end - start, bottom - top, bottom - 1 - baseline], resized.ravel()
        )).astype(np.float32)
        glyph_vectors.append(vector)
        glyph_edges.append((start, end))
    return glyph_vectors, glyph_edges


class HeaderGlyphs:
    """Recognize a line of heading print from labelled source glyphs."""

    def __init__(self, model):
        if model.get("version") != 1 or model.get("size") != list(SIZE):
            raise ValueError("The header glyph model has an invalid format")
        labels = sorted(model["templates"])
        self.labels = np.array(labels)
        self.offsets = np.cumsum([0, *(len(model["templates"][label]) for label in labels[:-1])])
        raw = [item for label in labels for item in model["templates"][label]]
        self.templates = np.array([[*item[:3], *bytes.fromhex(item[3])] for item in raw], dtype=np.float32)
        if not labels or self.templates.shape != (len(raw), FEATURES):
            raise ValueError("The header glyph model has invalid templates")
        self.templates[:, 3:] /= 255
        self.digits = np.isin(self.labels, list("0123456789"))
        self._predict_cached = lru_cache(maxsize=512)(self._predict)

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def _distances(self, vectors):
        edits = np.abs(np.asarray(vectors)[:, None] - self.templates)
        distances = edits[:, :, 3:].mean(axis=-1) + edits[:, :, :3] @ np.array([0.017, 0.028, 0.015])
        return np.minimum.reduceat(distances, self.offsets, axis=1)

    def _predict(self, role, shape, pixels):
        crop = np.frombuffer(pixels, np.uint8).reshape(shape)
        guesses = []
        for threshold in THRESHOLDS:
            vectors, edges = glyphs(crop, threshold)
            if not vectors:
                continue
            distances = self._distances(vectors)
            if role == "part":
                distances[:, ~self.digits] = np.inf
            selected = np.argmin(distances, axis=1)
            chars = self.labels[selected]
            best = distances[np.arange(len(chars)), selected]
            runner_up = np.partition(distances, 1, axis=1)[:, 1]
            text = "".join(
                (" " if index and edges[index][0] - edges[index-1][1] >= 4 else "") + char
                for index, char in enumerate(chars)
            )
            # Join adjacent digits when the input asks for a single number.
            if role == "part":
                text = text.replace(" ", "")
            elif role in ("assembly", "section"):
                text = re.sub(r"^([0-9]+) -", r"\1-", text)
            if heading_value(role, text) is None:
                continue
            if (best > 0.17).any() or ((runner_up - best) < 0.009).any():
                continue
            score = float(best.mean() + 0.4 * best.max())
            guesses.append((score, text))
        if guesses:
            distance, text = min(guesses)
            return text, max(0.0, 1.0 - 2.0 * distance)
        return None

    def read(self, crop, role):
        return self._predict_cached(role, crop.shape, crop.tobytes())


class HeaderOCR:
    """Read an unresolved heading crop with the optional system `tesseract` binary."""

    def __init__(self):
        import shutil

        self.binary = shutil.which("tesseract")
        if not self.binary:
            raise RuntimeError("Optional --header-ocr requires the `tesseract` binary on PATH")
        self._read_cached = lru_cache(maxsize=512)(self._read)

    def _read(self, shape, pixels, digits):
        import subprocess

        crop = np.frombuffer(pixels, np.uint8).reshape(shape)
        image = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(image, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        ok, buf = cv2.imencode(".png", padded)
        if not ok:
            return ""
        cmd = [self.binary, "stdin", "stdout", "-l", "eng", "--psm", "7"]
        if digits:
            cmd.extend(["-c", "tessedit_char_whitelist=0123456789"])
        proc = subprocess.run(cmd, input=buf.tobytes(), capture_output=True, check=False)
        return proc.stdout.decode("utf-8", errors="ignore").strip()

    def read(self, crop, role):
        return self._read_cached(crop.shape, crop.tobytes(), role == "part")
