"""Find fixed English literals and the variable regions they identify."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from ._primitives import cells, find_boxes


PROFILE_DIR = Path(__file__).parent / "profiles" / "eci_ge_2024_eng"
HINDI_PROFILE_DIR = PROFILE_DIR.with_name("eci_ge_2024_hin")
PAGE_TYPES = ("map", "summary", "modifications", "section_directory", "cover", "cover_continuation")
RELATIVE_LITERALS = ("father", "husband", "mother", "other")
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Literal:
    key: str
    text: str
    variants: tuple[np.ndarray, ...]
    window: tuple[float, ...] | None


@dataclass(frozen=True)
class Match:
    literal: Literal
    bbox: Box
    score: float


def _load_literals(specs, directory):
    literals = {}
    for key, spec in specs.items():
        image = cv2.imread(str(directory / f"{key}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or image.std() == 0:
            raise ValueError(f"Missing or empty template for {key}")
        variants = tuple(
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            for scale in (1.0, 0.94, 1.06)
        )
        window = tuple(spec["window"]) if "window" in spec else None
        literals[key] = Literal(key, spec["text"], variants, window)
    return literals


@lru_cache(maxsize=1)
def load_profile():
    profile = json.loads((PROFILE_DIR / "profile.json").read_text(encoding="utf-8"))
    for section in ("page_literals", "heading_literals", "box_literals", "cover_literals"):
        profile[section] = _load_literals(profile[section], PROFILE_DIR)
    return profile


@lru_cache(maxsize=1)
def _hindi_cover_literals():
    profile = json.loads((HINDI_PROFILE_DIR / "profile.json").read_text(encoding="utf-8"))
    return _load_literals(profile["cover_literals"], HINDI_PROFILE_DIR)


def _window(image, fractions):
    h, w = image.shape
    x0, y0, x1, y1 = fractions
    return round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)


def _match(image, literal, window, threshold):
    x0, y0, x1, y1 = window
    region = image[y0:y1, x0:x1]
    best = None
    for variant in literal.variants:
        h, w = variant.shape
        if h > region.shape[0] or w > region.shape[1]:
            continue
        scores = cv2.matchTemplate(region, variant, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score >= threshold and (best is None or score > best.score):
            x, y = x0 + dx, y0 + dy
            best = Match(literal, (x, y, x + w, y + h), min(score, 1.0))
    return best


def _norm(bbox, shape):
    h, w = shape
    return [round(value / size, 6) for value, size in zip(bbox, (w, h, w, h))]


def _evidence(hit, shape, x=0, y=0):
    left, top, right, bottom = hit.bbox
    return {
        "literal_id": hit.literal.key,
        "text": hit.literal.text,
        "bbox": _norm((left + x, top + y, right + x, bottom + y), shape),
        "score": round(hit.score, 5),
        "method": "image_template",
    }


def _page_anchors(image, literals):
    hits = {}
    for key, literal in literals.items():
        hit = _match(image, literal, _window(image, literal.window), threshold=0.80)
        if hit is not None:
            hits[key] = hit
    return hits


def locate_station_fields(image, script="Latn"):
    """Find station name and address fields using the matching print profile."""
    literals = {"Latn": lambda: load_profile()["cover_literals"], "Deva": _hindi_cover_literals}
    anchors = _page_anchors(image, literals[script]())
    name = anchors.get("station_name_label")
    address = anchors.get("station_address_label")
    if not name or not address:
        return {}
    h, w = image.shape
    left = max(0, min(name.bbox[0], address.bbox[0]) - 1)
    name_top = name.bbox[3] + 2
    name_bottom = address.bbox[1] - 2
    address_top = address.bbox[3] + 2
    if not 8 <= name_bottom - name_top <= 0.12 * h:
        return {}
    x0, x1 = round(0.35 * w), round(0.53 * w)
    columns = (image[name_top:address_top, x0:x1] < 160).mean(axis=0)
    ruled = np.flatnonzero(columns >= 0.65)
    if not len(ruled):
        return {}
    right = x0 + int(ruled[0]) - 1
    if right <= left or right <= max(name.bbox[2], address.bbox[2]):
        return {}
    rows = (image[address_top:min(h, address_top + round(0.14 * h)), left:right] < 160).mean(axis=1)
    border = np.flatnonzero(rows >= 0.75)
    if not len(border) or border[0] < 8:
        return {}
    return {
        "polling_station_name": _norm((left, name_top, right, name_bottom), image.shape),
        "polling_station_address": _norm((left, address_top, right, address_top + int(border[0])), image.shape),
    }


def _rows(boxes, image_height):
    rows = []
    for box in sorted(boxes, key=lambda bbox: bbox[1]):
        if not rows or box[1] - rows[-1][0][1] >= 0.02 * image_height:
            rows.append([])
        rows[-1].append(box)
    return [sorted(row) for row in rows]


def _headings(image, rows, literals):
    height, width = image.shape
    windows = [(0, 0, int(0.28 * width), int(0.065 * height))]
    for previous, current in zip(rows, rows[1:]):
        bottom = max(y + h for _, y, _, h in previous)
        top = min(y for _, y, _, _ in current)
        if top - bottom >= 12:
            windows.append((0, bottom, int(0.28 * width), top))
    hits = []
    for window in windows:
        matches = [_match(image, literal, window, threshold=0.80) for literal in literals.values()]
        hits.extend(hit for hit in matches if hit is not None)
    return sorted(hits, key=lambda hit: hit.bbox[1])


def _box_matches(card, literals):
    hits = {}
    for key, literal in literals.items():
        threshold = 0.80 if key in ("mother", "other") else 0.71
        hit = _match(card, literal, _window(card, literal.window), threshold=threshold)
        if hit is not None:
            hits[key] = hit
    relative = sorted((hits.pop(key) for key in RELATIVE_LITERALS if key in hits),
                      key=lambda hit: hit.score, reverse=True)
    if relative and (len(relative) == 1 or relative[0].score - relative[1].score >= 0.06):
        hits["relative_name"] = relative[0]
    if "age" in hits and "gender" in hits:
        age_y = hits["age"].bbox[1]
        gender_y = hits["gender"].bbox[1]
        if abs(age_y - gender_y) > max(3, 0.04 * card.shape[0]):
            del hits["gender"]
    return hits


def _ink_regions(card, x0, top, x1, bottom):
    """Locate every visible line between adjacent printed fields."""
    if x0 >= x1 or top >= bottom:
        return []
    ink = (card[top:bottom, x0:x1] < 145).astype(np.uint8)
    row_ink = ink.sum(axis=1)
    ink[row_ink >= ink.shape[1] * 0.65] = 0
    indices = np.flatnonzero(ink.sum(axis=1) > 1)
    regions = []
    for rows in np.split(indices, np.flatnonzero(np.diff(indices) > 3) + 1):
        if not rows.size:
            continue
        start, end = int(rows[0]), int(rows[-1]) + 1
        band = ink[start:end]
        if np.count_nonzero(band) < 20:
            continue
        x, y, w, h = cv2.boundingRect(band)
        if w >= 8 and h >= 4:
            regions.append((x0+x, top+start+y, x0+x+w, top+start+y+h))
    return regions


def _box_record(image, box, hits, row, column, page_id, box_index, heading_index, accepted):
    x, y, w, h = box
    card = image[y:y+h, x:x+w]
    _, photo, small_cells = cells(card)

    def position(bbox):
        x0, y0, x1, y1 = bbox
        return _norm((x0+x, y0+y, x1+x, y1+y), image.shape)

    def cell_bounds(cell):
        cx, cy, cw, ch = cell
        return cx, cy, cx+cw, cy+ch

    regions = {}
    if small_cells:
        regions["serial_no"] = [position(cell_bounds(small_cells[0]))]
    if len(small_cells) > 1:
        regions["extra_header_cell"] = [position(cell_bounds(small_cells[1]))]
    header_end = max((cy + ch for _, cy, _, ch in small_cells[:2]), default=round(h * 0.16))
    epic_start = max(round(0.50 * w), max((cx + cw for cx, _, cw, _ in small_cells[:2]), default=0))
    if epic_start < w - 2 and header_end > 2:
        regions["epic"] = [position((epic_start, 2, w-2, header_end))]
    body_end = photo[0]-2 if photo else round(0.72 * w)
    ordered = sorted(hits.items(), key=lambda item: (item[1].bbox[1], item[1].bbox[0]))
    for role, hit in ordered:
        left, top, right, bottom = hit.bbox
        end = body_end
        if role == "age" and "gender" in hits:
            end = min(end, hits["gender"].bbox[0])
        if right >= end:
            continue
        field = "house_no" if role == "house" else role
        regions[field] = [position((right, max(0, top-2), end, min(h, bottom+2)))]
        if role in ("name", "relative_name", "house"):
            next_top = min((other.bbox[1] for _, other in ordered if other.bbox[1] > top+5), default=bottom)
            if next_top - bottom >= max(7, round(0.06 * h)):
                wraps = _ink_regions(card, max(3, left-2), bottom+2, end, next_top-2)
                regions[field].extend(position(wrap) for wrap in wraps)

    return {
        "schema_version": 1,
        "page_id": page_id,
        "box_id": f"{page_id}:{box_index}",
        "box_index": box_index,
        "row": row,
        "column": column,
        "bbox": position((0, 0, w, h)),
        "heading_index": heading_index,
        "status": "located" if accepted else "needs_review",
        "labels": {key: _evidence(hit, image.shape, x, y) for key, hit in hits.items()},
        "regions": regions,
        "photo_bbox": position(cell_bounds(photo)) if photo else None,
        "unresolved_fields": [
            field for field in ("serial_no", "epic", "name", "relative_name", "house_no", "age", "gender")
            if field not in regions
        ],
    }


def detect_layout(page, source_id, source_unit):
    """Return page and box records without transcribing variable fields."""
    profile = load_profile()
    image = page.image
    h, w = image.shape
    page_id = f"{source_id}:{page.index}"
    anchors = _page_anchors(image, profile["page_literals"])
    page_type = next((kind for kind in PAGE_TYPES if kind in anchors), "unknown")
    if page_type == "cover_continuation" and "assembly" not in anchors:
        page_type = "unknown"

    headings = []
    candidates = []
    if page_type == "unknown":
        rows = _rows(find_boxes(image), h)
        headings = _headings(image, rows, profile["heading_literals"])
        for row_index, row in enumerate(rows):
            for box in row:
                x, y, bw, bh = box
                column = min(2, int(3 * (x + bw / 2) / w))
                hits = _box_matches(image[y:y+bh, x:x+bw], profile["box_literals"])
                accepted = "name" in hits and len(hits) >= 3
                candidates.append((box, hits, row_index, column, accepted))
        if any(item[-1] for item in candidates):
            page_type = "electors"

    heading_records = []
    for index, hit in enumerate(headings):
        left, top, right, bottom = hit.bbox
        end = int(0.98*w)
        first = _norm((right, max(0, top-2), end, min(h, bottom+2)), image.shape)
        card_top = min((box[1] for box, *_ in candidates if box[1] > bottom), default=bottom)
        next_heading = headings[index+1].bbox[1] if index+1 < len(headings) else h
        wraps = _ink_regions(image, left, bottom+2, end, min(card_top, next_heading)-2)
        heading_records.append({
            **_evidence(hit, image.shape),
            "value_bbox": first,
            "value_regions": [first, *(_norm(wrap, image.shape) for wrap in wraps)],
        })
    boxes = []
    if page_type == "electors":
        for index, (box, hits, row, column, accepted) in enumerate(candidates):
            heading = next((i for i in reversed(range(len(headings))) if headings[i].bbox[3] <= box[1]+2), None)
            boxes.append(_box_record(image, box, hits, row, column, page_id, index, heading, accepted))
    headers = {}
    for key, endpoint in (("assembly", 0.78), ("part", 0.98)):
        if key in anchors:
            hit = anchors[key]
            left, top, right, bottom = hit.bbox
            end = int(endpoint*w)
            value = _norm((right, max(0, top-2), end, min(h, bottom+2)), image.shape) if right < end else None
            regions = [value] if value else []
            if key == "assembly" and value and page_type == "electors":
                next_y = min([heading.bbox[1] for heading in headings] +
                             [box[1] for box, *_ in candidates])
                wraps = _ink_regions(image, left, bottom+2, end, next_y-2)
                regions.extend(_norm(wrap, image.shape) for wrap in wraps)
            headers[key] = {
                **_evidence(hit, image.shape),
                "value_bbox": value,
                "value_regions": regions,
            }
    return {
        "schema_version": 1,
        "source_sha256": source_id,
        "page_id": page_id,
        "page_index": page.index,
        "raster_size": [w, h],
        "source_size": list(page.source_size),
        "source_unit": source_unit,
        "rotation": page.rotation,
        "source_to_display": list(page.source_to_display),
        "profile": profile["id"],
        "profile_version": profile["version"],
        "page_type": page_type,
        "classification_anchor": _evidence(anchors[page_type], image.shape) if page_type in anchors else None,
        "headers": headers,
        "headings": heading_records,
        "candidate_count": len(candidates),
        "unconfirmed_candidates": [
            _norm((x, y, x+bw, y+bh), image.shape)
            for (x, y, bw, bh), _, _, _, _ in candidates
        ] if page_type == "unknown" else [],
        "box_count": len(boxes),
        "review_count": sum(box["status"] == "needs_review" for box in boxes),
    }, boxes
