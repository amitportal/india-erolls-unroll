"""Build and evaluate page-level Gujarati cover assignment experiments."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import cover
from .document import open_pages
from .layout import _norm, _window


ROLES = (
    "publication_heading", "assembly", "parliamentary", "part_number",
    "revision_year", "qualifying_date", "revision_type", "revision_date", "roll_identification",
    "included_sections", "main_town_village", "police_station", "subdistrict", "district",
    "polling_station_name", "polling_station_address", "pin_code",
)
PIN = len(ROLES) - 1
PIN_COLUMNS = np.arange(661, 686)


def _pin_bounds(image, anchor):
    """Obtain training targets from isolated printed dots and the following ink."""
    _, top, _, _ = anchor
    left = 658
    crop = image[top-2:top+17, left:691]
    dots = sorted((x, y, w, h) for x, y, w, h, area in cover._components(crop)
                  if 2 <= area <= 10 and 1 <= w <= 4 and 1 <= h <= 4)
    for i, (x, y, w, h) in enumerate(dots):
        if y < 6 or x + left > 679:
            continue
        for u, v, width, _ in dots[i+1:]:
            if abs(u - x) > 1 or not 1 <= v - y - h <= 5:
                continue
            edge = max(x + w, u + width)
            following = np.flatnonzero((crop[:, edge:] < 170).sum(axis=0) >= 2)
            if len(following) and 2 <= following[0] <= 8:
                return int(left + edge), int(left + edge + following[0])
    return None


def _candidate_features(image, box):
    x, y, right, bottom = box
    row = image[y:min(y+18, bottom), x-5:min(x+20, right)]
    local = cv2.resize(255 - row, (25, 9), interpolation=cv2.INTER_AREA) / 255.0
    crop = image[y:bottom, x:right] < 170
    active_rows = np.count_nonzero(crop.sum(axis=1) >= 2)
    active_columns = np.count_nonzero(crop.sum(axis=0) >= 2)
    return np.r_[local.flatten(), active_rows / 30, active_columns / 80, crop.mean()]


def _sample(image, result, *, training, rng):
    if not all(role in result["labels"] and role in result["fields"] for role in ROLES):
        return None
    labels = [_window(image, result["labels"][role]["bbox"]) for role in ROLES]
    values = [_window(image, result["fields"][role]["regions"][0]) for role in ROLES]
    if any(right <= x or bottom <= y for x, y, right, bottom in values):
        return None
    target = _pin_bounds(image, labels[PIN]) if training else None
    if training and target is None:
        return None
    if training:
        # Shift only the aligned geography value column in training copies.
        shift = int(rng.integers(-4, 10))
        for role in ("main_town_village", "police_station", "subdistrict", "district", "pin_code"):
            _, y, right, bottom = values[ROLES.index(role)]
            span = image[y:bottom, 650:right].copy()
            image[y:bottom, 650:right] = cv2.warpAffine(
                span, np.float32([[1, 0, shift], [0, 1, 0]]), span.shape[::-1], borderValue=255,
            )
        target = tuple(x + shift for x in target)
    _, y, right, bottom = values[PIN]
    boxes = values[:-1] + [(int(x), y, right, bottom) for x in PIN_COLUMNS]
    visuals = np.asarray([_candidate_features(image, box) for box in boxes], dtype=np.float32)
    height, width = image.shape
    scale = np.array([width, height, width, height], dtype=np.float32)
    anchors = np.asarray(labels, dtype=np.float32) / scale
    locations = np.asarray(boxes, dtype=np.float32) / scale
    labels = np.eye(len(boxes), dtype=bool)[:len(ROLES)]
    if training:
        labels[PIN, PIN:] = (PIN_COLUMNS >= target[0]) & (PIN_COLUMNS <= target[1])
        if not labels[PIN].any():
            return None
    return anchors, locations, visuals, labels


def _prepare(work):
    manifest = json.loads((work / "manifest.json").read_text())
    rng = np.random.default_rng(8190)
    for split, rows in manifest.items():
        data = []
        for row in rows:
            path = Path(row["pdf"])
            result = json.loads(path.with_suffix(".json").read_text())
            with open_pages([path]) as (_, _, pages):
                image = next(pages).image
            replicas = 4 if split == "train" else 1
            for _ in range(replicas):
                record = _sample(image.copy(), result, training=split == "train", rng=rng)
                if record is not None:
                    data.append(record)
                elif split != "train":
                    raise ValueError(f"Incomplete held-out layout on {row['ac']}/{row['part']}")
        np.savez_compressed(work / f"{split}.npz", *map(np.stack, zip(*data, strict=True)))
        print(f"{split}: {len(data)} page layouts", flush=True)


def _read_pin(reader, image, value_x):
    locate = cover.locate_cover

    def recrop(page, language):
        result = locate(page, language)
        bounds = result["fields"]["pin_code"][0]
        _, y, right, bottom = _window(page, bounds)
        result["fields"]["pin_code"][0] = _norm((value_x, y, right, bottom), page.shape)
        return result

    with patch.object(cover, "locate_cover", recrop):
        return reader.read(image)["fields"]["pin_code"]


def _evaluate(work, split):
    predictions = np.load(work / f"{split}-predictions.npz", allow_pickle=False)
    manifest = json.loads((work / "manifest.json").read_text())[split]
    truth = json.loads((work / "pin_transcripts.json").read_text())[split]
    reader = cover.CoverReader("gu")
    rows = []
    for i, (page, expected) in enumerate(zip(manifest, truth, strict=True)):
        path = Path(page["pdf"])
        cached = json.loads(path.with_suffix(".json").read_text())
        original = cached["fields"]["pin_code"]
        row = {"ac": page["ac"], "part": page["part"], "printed": expected, "current": original["value"]}
        with open_pages([path]) as (_, _, pages):
            image = next(pages).image
        revised = {}
        for method, choices in predictions.items():
            index = int(choices[i, PIN])
            value_x = int(PIN_COLUMNS[index-PIN]) if index >= PIN else None
            revised[method] = None if value_x is None else (value_x, _read_pin(reader, image, value_x)["value"])
        anchor = _window(image, cached["labels"]["pin_code"]["bbox"])
        bounds = _pin_bounds(image, anchor)
        revised["local_separator"] = None if bounds is None else (bounds[0], _read_pin(reader, image, bounds[0])["value"])
        for method, proposal in revised.items():
            row[method] = (original["value"] if original["status"] == "read" or proposal is None or proposal[1] is None
                           else proposal[1])
            row[f"{method}_unconditional"] = proposal[1] if proposal is not None else None
            row[f"{method}_boundary"] = proposal[0] if proposal is not None else None
        rows.append(row)
    proposals = [*predictions.files, "local_separator"]
    methods = ["current", *proposals, *(f"{method}_unconditional" for method in proposals)]
    balance = {name: Counter(correct=0, improve=0, harm=0, unresolved=0, wrong_typed=0) for name in methods}
    for row in rows:
        for name, result in balance.items():
            value, current, printed = row[name], row["current"], row["printed"]
            result.update(correct=int(value == printed), improve=int(value == printed and current != printed),
                          harm=int(value != printed and current == printed), unresolved=int(value is None),
                          wrong_typed=int(value is not None and value != printed))
    (work / f"{split}-rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"split": split, "count": len(rows), "methods": balance}, indent=2))


def main():
    command = ArgumentParser(description=__doc__)
    command.add_argument("work", type=Path)
    command.add_argument("--evaluate", choices=("development", "test", "challenge"))
    args = command.parse_args()
    cv2.setNumThreads(1)
    if args.evaluate:
        _evaluate(args.work, args.evaluate)
    else:
        _prepare(args.work)


if __name__ == "__main__":
    main()
