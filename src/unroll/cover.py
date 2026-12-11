"""Locate an elastic cover grid and read its variable fields."""

from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import cv2
import numpy as np

from .layout import _evidence, _load_literals, _match, _norm, _window


PROFILE_DIR = Path(__file__).with_name("profiles") / "covers"
SCRIPTS = {"en": "Latn", "hi": "Deva", "gu": "Gujr"}
READERS = {"en": "unroll_eng_cover_v1", "hi": "unroll_hin_cover_v1", "gu": "unroll_guj_cover_v1"}
REVISION = ("revision_year", "qualifying_date", "revision_type", "revision_date")
GEOGRAPHY = ("main_town_village", "ward", "post_office", "police_station", "subdistrict", "district", "pin_code")
COUNTS = ("starting_serial", "ending_serial", "male", "female", "third_gender", "total")
NUMERIC = {"part_number", "revision_year", "pin_code", "auxiliary_station_count", *COUNTS}
CORE = ("assembly", "parliamentary", "part_number", "polling_station_name", "polling_station_address")
REQUIRED = (*CORE, *REVISION, "roll_identification", "included_sections")
NUMBER_NAME = re.compile(r"^(\d+)\s*[-–—−]\s*(\S.*)$")
NUMBER_WITHOUT_SEPARATOR = re.compile(r"^(\d+)\s*([^\W\d_].*)$")
HEADING_VALUE = re.compile(r"^(\d+)\s*[-–—−:]\s*(\S.*)$")


def _centers(active):
    points = np.flatnonzero(active)
    return [round(group.mean()) for group in np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
            if group.size]


def _axis_rules(ink, y0, y1):
    return _centers(ink[y0 + 3:y1 - 3].sum(axis=0) >= 0.84 * (y1 - y0 - 6))


def _components(crop):
    _, _, stats, _ = cv2.connectedComponentsWithStats((crop < 160).astype(np.uint8))
    return stats[1:]


def _geography_value_x(image, nominal, hits):
    """Confirm the separator column across multiple printed label rows."""
    left = max(0, nominal - 9)
    right = min(image.shape[1], nominal + 5)
    edges = []
    for role in GEOGRAPHY:
        if role not in hits:
            continue
        _, top, _, bottom = hits[role].bbox
        crop = image[max(0, top - 2):bottom + 2, left:right]
        dots = sorted((y, x, w, h) for x, y, w, h, area in _components(crop)
                      if 2 <= area <= 12 and w <= 4 and h <= 4)
        for i, (y, x, w, h) in enumerate(dots):
            if any(abs(x - lower_x) <= 1 and 1 <= lower_y - y - h <= 5
                   for lower_y, lower_x, _, _ in dots[i + 1:]):
                edges.append(left + x + w)
                break
    if len(edges) >= 2 and max(edges) - min(edges) <= 2:
        return max(nominal, max(edges))
    return nominal


def _pin_separator_x(image, label_box, value_box):
    """Find a displaced colon followed by a gap and the PIN's printed digits."""
    _, top, _, _ = _window(image, label_box)
    value_left, _, right, _ = _window(image, value_box)
    left = max(0, value_left - 8)
    crop = image[max(0, top - 2):top + 17, left:min(right, value_left + 25)]
    dots = sorted((x, y, w, h) for x, y, w, h, area in _components(crop)
                  if 2 <= area <= 10 and 1 <= w <= 4 and 1 <= h <= 4)
    for index, (x, y, width, height) in enumerate(dots):
        if y < 6 or x + left > value_left + 13:
            continue
        for lower_x, lower_y, lower_width, _ in dots[index + 1:]:
            if abs(lower_x - x) > 1 or not 1 <= lower_y - y - height <= 5:
                continue
            edge = int(max(x + width, lower_x + lower_width))
            following = np.flatnonzero((crop[:, edge:] < 170).sum(axis=0) >= 2)
            if len(following) and 2 <= following[0] <= 8:
                return left + edge if left + edge > value_left else None
    return None


def cover_grid(image):
    """Find the shared topology using rule intersections at observed heights."""
    h, w = image.shape
    ink = image < 170
    ys = _centers(ink.sum(axis=1) >= 0.78 * w)
    if len(ys) not in (10, 11, 12):
        return None
    gaps = np.diff(ys)[:9]
    if not (0.045 * h < ys[0] < 0.15 * h and min(gaps) >= 0.013 * h
            and max(gaps[[0, 2, 4, 6, 8]]) < 0.060 * h
            and min(gaps[[3, 5, 7]]) > 0.064 * h):
        return None
    y = ys
    top = _axis_rules(ink, y[0], y[1])
    revision = _axis_rules(ink, y[3], y[4])
    booth = _axis_rules(ink, y[7], y[8])
    if len(top) != 3 or len(revision) != 3 or len(booth) != 4:
        return None
    left, split_right, right = top
    _, split_left, booth_right, _ = booth
    if not (0.9 * w < right-left and 0.35 * w < split_left < 0.49 * w
            and 0.72 * w < split_right < 0.88 * w
            and abs(booth_right-split_right) < 0.015*w and abs(revision[1]-split_left) < 0.015*w
            and all(abs(cols[0]-left) < 0.012*w and abs(cols[-1]-right) < 0.012*w for cols in (revision, booth))):
        return None
    x0, x1 = left + 3, right - 3
    s2 = ink[y[5]+3:y[6]-3, split_left+5:x1]
    inner = _centers(s2.sum(axis=1) >= 0.82 * s2.shape[1])
    s3 = ink[y[7]+3:y[8]-3, split_left+3:x1]
    station_split = _centers(s3.sum(axis=1) >= 0.90 * s3.shape[1])
    if len(inner) != 1 or len(station_split) != 1:
        return None
    geo_top = y[5] + 3 + inner[0]
    station_mid = y[7] + 3 + station_split[0]
    if not (10 < geo_top-y[5] < gaps[5]-20 and 12 < station_mid-y[7] < gaps[7]-12):
        return None

    def band(a, b, left=x0, right=x1):
        return left, y[a]+3, right, y[b]-3

    areas = {
        "publication_heading": (x0, round(0.025*h), x1, y[0]-3),
        "assembly": band(0, 1, right=split_right-3),
        "part_number": band(0, 1, left=split_right+3),
        "parliamentary": band(1, 2),
        "revision": band(3, 4, right=split_left-3),
        "identification": band(3, 4, left=split_left+3),
        "sections": band(5, 6, right=split_left-3),
        "station": band(7, 8, right=split_left-3),
        "geography": (split_left+6, geo_top+3, x1, y[6]-3),
        "station_type": (split_right+3, y[7]+3, x1, station_mid-3),
        "auxiliary_station_count": (split_right+3, station_mid+3, x1, y[8]-3),
    }
    if len(y) == 12:
        columns = _axis_rules(ink, y[-2], y[-1])
        if len(columns) == 7 and all(np.diff(columns) > 0.05*w):
            areas.update({role: (a+3, y[-2]+3, b-3, y[-1]-3)
                          for role, a, b in zip(COUNTS, columns, columns[1:])})
    rules = {
        "horizontal": [round(row/h, 6) for row in y],
        "columns": {"outer_left": round(left/w, 6), "outer_right": round(right/w, 6),
                    "section_split": round(split_left/w, 6), "part_split": round(split_right/w, 6)},
    }
    return areas, rules


@lru_cache(maxsize=16)
def _profile(language, profile_root=None):
    base = Path(profile_root) if profile_root else PROFILE_DIR
    directory = base / language if (base / language / "profile.json").is_file() else base
    spec = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
    return spec, _load_literals(spec["literals"], directory)


def check_identity(record, *, ac=None, pc=None, part=None):
    """Compare optional caller metadata against printed cover numbers."""
    if ac is None and pc is None and part is None:
        return None
    fields = record.get("fields", {})
    assembly = fields.get("assembly", {}).get("value") or {}
    parliament = fields.get("parliamentary", {}).get("value") or {}
    checks = {}
    if ac is not None:
        obs = assembly.get("number") if isinstance(assembly, dict) else None
        checks["ac"] = {"expected": int(ac), "observed": obs, "match": obs == int(ac)}
    if pc is not None:
        obs = parliament.get("number") if isinstance(parliament, dict) else None
        checks["pc"] = {"expected": int(pc), "observed": obs, "match": obs == int(pc)}
    if part is not None:
        obs = fields.get("part_number", {}).get("value")
        checks["part"] = {"expected": int(part), "observed": obs, "match": obs == int(part)}
    if any(item["observed"] is None for item in checks.values()):
        status = "unresolved"
    elif all(item["match"] for item in checks.values()):
        status = "printed_numbers_agree"
    else:
        status = "printed_number_conflict"
    return {"status": status, "fields": checks}


def locate_cover(image, language="auto", *, profile_dir=None):
    grid = cover_grid(image)
    if grid is None:
        return None
    areas, rules = grid
    for lang in SCRIPTS if language == "auto" else (language,):
        spec, literals = _profile(lang, str(profile_dir) if profile_dir else None)
        proto_geo_left = min(
            (spec["literals"][k]["bbox"][0] for k in GEOGRAPHY if k in spec["literals"]),
            default=410,
        )
        geo_shift = max(0, areas["geography"][0] - round(proto_geo_left * image.shape[1] / 960))
        hits = {}
        for key in (*CORE[:3], *(key for key in literals if key not in CORE[:3])):
            literal = literals[key]
            info = spec["literals"][key]
            x0, y0, x1, y1 = areas[info["area"]]
            expected_x = round(info["bbox"][0]*image.shape[1]/960)
            if info["area"] == "geography":
                expected_x += geo_shift
            margin = round(0.15*image.shape[1]) if info["area"] == "publication_heading" else 13
            x0 = max(x0, expected_x-margin)
            x1 = min(x1, expected_x+margin+1+max(variant.shape[1] for variant in literal.variants))
            if info["area"] == "revision":
                x1 = min(x1, round(0.197 * image.shape[1]))
            elif info["area"] == "geography":
                x1 = min(x1, round(0.68 * image.shape[1]) + geo_shift)
                y1 = min(y1, y0+round(0.13*image.shape[0]))
            hit = _match(image, literal, (x0, y0, x1, y1), info.get("threshold", 0.80))
            if hit is not None:
                role = info.get("role", key)
                if role not in hits or hit.score > hits[role].score:
                    hits[role] = hit
            if key == "part_number" and not all(role in hits for role in CORE[:3]):
                break
        if not all(role in hits for role in CORE[:3]) or not any(role in hits for role in CORE[3:]):
            continue

        def next_top(role, roles, limit):
            bottom = hits[role].bbox[3]
            return min((hits[other].bbox[1] for other in roles if other in hits and hits[other].bbox[1] >= bottom),
                       default=limit)

        values = {}
        geography_x = _geography_value_x(image, round(spec["geography_x"] * image.shape[1]) + geo_shift, hits)
        for role, hit in hits.items():
            a, b, c, d = hit.bbox
            info = spec["literals"][hit.literal.key]
            x0, y0, x1, y1 = areas[info["area"]]
            if role in (*CORE[:3], "publication_heading"):
                value = [(c, b, x1, d)]
                if role in ("assembly", "parliamentary") and y1-d >= 6:
                    value.append((x0, d, x1, y1))
            elif role in REVISION:
                value = [(round(spec["revision_x"]*image.shape[1]), max(y0, b-2),
                          x1, next_top(role, REVISION, y1))]
            elif role in GEOGRAPHY:
                value = [(geography_x, max(y0, b-1),
                          x1, next_top(role, GEOGRAPHY, y1))]
            else:
                limit = next_top(role, CORE[3:], y1) if role in CORE[3:] else y1
                value = [(x0, d, x1, limit)]
            values[role] = [_norm(box, image.shape) for box in value if box[0]<box[2] and box[1]<box[3]]
        for role in ("station_type", "auxiliary_station_count", *COUNTS):
            if role in areas:
                values[role] = [_norm(areas[role], image.shape)]
        return {
            "language": lang, "script": SCRIPTS[lang], "profile_version": spec["version"], "rules": rules,
            "counts_status": ("located" if "total" in areas else
                              "unresolved" if len(rules["horizontal"]) == 12 else "not_on_page"),
            "regions": {role: _norm(box, image.shape) for role, box in areas.items()},
            "labels": {role: _evidence(hit, image.shape) for role, hit in hits.items()},
            "fields": values,
        }
    return None


def _line_ink(image, line):
    left, top, right, bottom = _window(image, line["bbox"])
    crop = image[top:bottom, left:right]
    if not crop.size:
        return None
    columns = np.flatnonzero((crop < 160).sum(axis=0) >= 2)
    if not len(columns):
        return None
    return int(columns[0]), right - left - int(columns[-1]) - 1, bottom - top


def _included_sections(lines, image=None):
    entries, fragments, inferred = [], [], []
    for index, line in enumerate(lines):
        text = line["text"].strip()
        if not text:
            continue
        match = NUMBER_NAME.fullmatch(text)
        if not match and image is not None and index and entries:
            possible = NUMBER_WITHOUT_SEPARATOR.fullmatch(text)
            if possible and int(possible[1]) == entries[-1]["number"] + 1:
                previous = _line_ink(image, lines[index - 1])
                current = _line_ink(image, line)
                if previous and current:
                    left, _, height = current
                    prev_left, space, prev_height = previous
                    if left <= height / 2 and abs(left - prev_left) <= height / 2 and space >= 3 * prev_height:
                        match = possible
                        inferred.append({"line_index": index, "number": int(match[1])})
        if match:
            entries.append({"number": int(match[1]), "lines": [match[2]]})
        elif entries:
            entries[-1]["lines"].append(text)
        else:
            fragments.append(text)
    result = {"entries": entries, "unassigned_lines": fragments}
    if inferred:
        result["inferred_boundaries"] = inferred
    return result


def _heading_name_box(image, line, digit_count):
    """Find an isolated printed dash after the opening digit groups."""
    left, top, right, bottom = _window(image, line["bbox"])
    height = bottom - top
    crop = image[top:bottom, left:min(right, left + 5 * height)]
    if not crop.size:
        return None
    ink = (crop < 160).any(axis=0)
    for x, y, width, thickness, _ in sorted(_components(crop), key=lambda component: component[0]):
        end = x + width
        if not (x >= 4 and end + 3 < len(ink) and 3 <= width <= 0.45 * height
                and width >= 2 * thickness and 0.25 * height <= y <= 0.65 * height):
            continue
        if ink[x - 2:x].any() or ink[end:end + 3].any() or not ink[end + 3:].any():
            continue
        prefix = ink[:x - 2]
        groups = int(np.count_nonzero(prefix & ~np.r_[False, prefix[:-1]]))
        if groups == digit_count:
            return left + int(end), top, right, bottom
    return None


def _read_heading_after_dash(role, image, lines, reader):
    from .booth_reader import _prepare_line

    prefix = re.match(r"\s*(\d{1,5})(?=\D|$)", lines[0]["text"])
    if not prefix:
        return None
    box = _heading_name_box(image, lines[0], len(prefix[1]))
    if not box:
        return None
    left, top, right, bottom = box
    name, score, *_ = reader.read([_prepare_line(image[top:bottom, left:right])])[0]
    if not any(char.isalpha() for char in name):
        return None
    text = "\n".join([f"{prefix[1]}-{name}", *(line["text"] for line in lines[1:])])
    value = _typed(role, text)
    if value is not None:
        return value, {"method": "printed_dash", "bbox": _norm(box, image.shape), "name_score": round(score, 5)}
    return None


def _typed(role, raw):
    if not raw:
        return None
    flat = " ".join(raw.split())
    if role == "publication_heading":
        match = re.fullmatch(r"(\d{4})\s+([SU])\s*(\d{2})\s+(\S.*)", flat)
        if match:
            year, prefix, state_code, state = match.groups()
            return {"year": int(year), "state_code": f"{prefix}{int(state_code):02d}", "state_name": state}
        return None
    if role in {"qualifying_date", "revision_date"}:
        match = re.fullmatch(r"(\d{2})\s*[-/.]\s*(\d{2})\s*[-/.]\s*(\d{4})", flat)
        if match:
            day, month, year = map(int, match.groups())
            try:
                return date(year, month, day).isoformat()
            except ValueError:
                pass
        return None
    if role == "included_sections":
        return _included_sections([{"text": line} for line in raw.splitlines()])
    if role in NUMERIC:
        if flat.isdecimal() and (role != "pin_code" or len(flat) == 6):
            return flat.translate({ord(c): str(unicodedata.decimal(c)) for c in flat}) if role == "pin_code" else int(flat)
        return None
    if role in ("assembly", "parliamentary", "polling_station_name"):
        match = HEADING_VALUE.fullmatch(flat)
        if match:
            number, name = match.groups()
            reservation = ""
            if role != "polling_station_name" and name.endswith(")") and "(" in name:
                name, _, reservation = name.rpartition("(")
            result = {"number": int(number), "name": name.strip()}
            if reservation:
                result["reservation_raw"] = reservation[:-1].strip()
            return result
        return None
    return flat


def _cover_lines(crop, script):
    from .booth_reader import _line_regions

    ink = (crop < 160).sum(axis=1)
    limit = 23 if script == "Latn" else 25

    def split(top, bottom):
        if bottom-top <= limit:
            return [(top, bottom)]
        candidates = range(top+10, bottom-9)
        cut = min(candidates, key=lambda y: (ink[y], abs(2*y-top-bottom)))
        if ink[cut] > 0.27*ink[top:bottom].max():
            return [(top, bottom)]
        return [*split(top, cut), *split(cut, bottom)]

    return [line for top, bottom in _line_regions(crop, script) for line in split(top, bottom)]


def _read_pin_after_colon(image, located, field, crops, locations, reader):
    from .booth_reader import _prepare_line

    box = field["regions"][0]
    x = _pin_separator_x(image, located["labels"]["pin_code"]["bbox"], box)
    if x is None:
        return None
    _, y, right, bottom = _window(image, box)
    crop = image[y:bottom, x:right]
    lines = [_prepare_line(crop[top:end]) for top, end in _cover_lines(crop, located["script"])]
    indices = [index for index, (role, _) in enumerate(locations) if role == "pin_code"]
    if not lines or not indices:
        return None
    first, last = indices[0], indices[-1] + 1
    # Preserve the padding context of the full-page visual batch.
    guesses = reader.read([*crops[:first], *lines, *crops[last:]])[first:first + len(lines)]
    raw = "\n".join(text for text, *_ in guesses).strip()
    value = _typed("pin_code", raw)
    if value is None:
        return None
    return value, {
        "method": "printed_colon", "bbox": _norm((x, y, right, bottom), image.shape),
        "text": raw, "score": round(min(score for _, score, *_ in guesses), 5),
    }


class CoverReader:
    """Use the fixed labels to direct one batch of visual value readings."""

    def __init__(self, language="auto", *, booth_model=None, entity_model=None, profile_dir=None):
        self.language = language
        self.profile_dir = Path(profile_dir) if profile_dir else None
        self.readers = {}
        self.digits = None
        self.booth = self.entities = None
        if booth_model:
            from .booth_reader import BoothReader

            self.booth = BoothReader(booth_model)
        if entity_model:
            from .entity_ner import EntityNER
            from .model_hub import resolve_pack_file

            self.entities = EntityNER.load(resolve_pack_file(entity_model))

    def read(self, image, *, layout_only=False):
        start = perf_counter()
        located = locate_cover(image, self.language, profile_dir=self.profile_dir)
        layout_ms = round(1000 * (perf_counter()-start), 3)
        if located is None:
            return {"status": "unsupported_layout", "timings_ms": {"layout": layout_ms}}
        if layout_only:
            return {"status": "located", **located, "timings_ms": {"layout": layout_ms}}
        from .booth_reader import _prepare_line
        from .visual import VisualReader

        begin_reading = perf_counter()
        language, script = located["language"], located["script"]
        if language not in self.readers:
            self.readers[language] = VisualReader(READERS[language])
        if language == "en" and self.digits is None:
            from .headers import HeaderGlyphs
            from .layout import PROFILE_DIR as ENGLISH_PROFILE

            self.digits = HeaderGlyphs.load(ENGLISH_PROFILE / "header_glyphs.json")
        crops, locations = [], []
        fields = {}
        for role, boxes in located.pop("fields").items():
            fields[role] = {"regions": boxes, "lines": []}
            for box in boxes:
                x0, y0, x1, y1 = _window(image, box)
                crop = image[y0:y1, x0:x1]
                for top, bottom in _cover_lines(crop, script):
                    crops.append(_prepare_line(crop[top:bottom]))
                    locations.append((role, _norm((x0, y0+top, x1, y0+bottom), image.shape)))
        guesses = self.readers[language].read(crops)
        for (role, bbox), crop, (text, score, *_) in zip(locations, crops, guesses, strict=True):
            line = {}
            if language == "en" and role in NUMERIC:
                digits = self.digits.read(crop, "part")
                if digits and _typed(role, digits[0]) is not None:
                    line["visual_candidate"] = text
                    text, score = digits
            line.update(text=text, score=round(score, 5), bbox=bbox)
            fields[role]["lines"].append(line)
        for role, field in fields.items():
            lines = field["lines"]
            raw = "\n".join(line["text"] for line in lines).strip()
            value = _included_sections(lines, image) if role == "included_sections" and raw else _typed(role, raw)
            status = ("unreadable" if not raw else "needs_review" if value is None
                      or any(not line["text"].strip() or line["score"] < 0.70 for line in lines) else "read")
            if value is None and raw and role in ("assembly", "parliamentary", "polling_station_name"):
                recovered = _read_heading_after_dash(role, image, lines, self.readers[language])
                if recovered:
                    value, field["boundary_evidence"] = recovered
            if value is None and raw and role == "pin_code" and language == "gu":
                recovered = _read_pin_after_colon(image, located, field, crops, locations, self.readers[language])
                if recovered:
                    value, field["boundary_evidence"] = recovered
            if role == "included_sections" and value and (
                not value["entries"] or value["unassigned_lines"] or value.get("inferred_boundaries")
            ):
                status = "needs_review"
            field.update(raw=raw or None, value=value, status=status)
        if self.booth and self.booth.script == script:
            for role in CORE[3:]:
                if role in fields and fields[role]["regions"]:
                    fields[role]["context_candidate"] = self.booth.read(image, fields[role]["regions"][0], role)
        if self.entities and self.entities.metadata["language"] == language:
            for role in (*CORE[3:], *GEOGRAPHY[:-1]):
                if role in fields and fields[role]["raw"]:
                    fields[role]["entities"] = self.entities.entities(fields[role]["raw"].split())
        missing = [role for role in REQUIRED if role not in fields]
        checks = {}
        if all(role in fields and fields[role]["value"] is not None for role in COUNTS[2:]):
            checks["elector_total"] = sum(fields[role]["value"] for role in COUNTS[2:-1]) == fields["total"]["value"]
        return {
            "status": "needs_review" if missing or located["counts_status"] == "unresolved"
            or any(not valid for valid in checks.values())
            or any(field["status"] != "read" for field in fields.values()) else "read",
            **located, "fields": fields, "unlocated_required_fields": missing, "checks": checks,
            "visual_reader": READERS[language],
            "timings_ms": {"layout": layout_ms, "read": round(1000*(perf_counter()-begin_reading), 3)},
        }
