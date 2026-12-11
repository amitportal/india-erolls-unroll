"""Compare visual decoding and the booth prior on rendered, held-out UP names."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from random import Random
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features
from rapidfuzz.distance import Levenshtein

from .booth_language import tokens
from .booth_reader import BoothReader, decode_line, _prepare_line
from .train_booth_language import _devanagari_name, _up_names
from .word_ranker import normalize


SEED = 20261126


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=3)
def _font(path, size):
    return ImageFont.truetype(path, size=size, layout_engine=ImageFont.Layout.RAQM)


def _render(text, path, index, degraded):
    size = (15, 18, 21)[index % 3]
    font = _font(path, size)
    left, top, right, bottom = font.getbbox(text, language="hi")
    image = Image.new("L", (right - left + 14, bottom - top + 10), 255)
    ImageDraw.Draw(image).text((6-left, 5-top), text, font=font, fill=0, language="hi")
    bitmap = np.asarray(image)
    if degraded:
        bitmap = cv2.GaussianBlur(bitmap, (3, 3), 0.7)
        ok, encoded = cv2.imencode(".jpg", bitmap, [cv2.IMWRITE_JPEG_QUALITY, 50])
        if not ok:
            raise ValueError("Could not encode the degraded benchmark image")
        bitmap = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return _prepare_line(bitmap)


def _measure(reader, names, font, degraded):
    start = time.perf_counter()
    crops = [_render(name, font, index, degraded) for index, name in enumerate(names)]
    visual = reader.visual.read(crops, keep_probabilities=True)
    counts = Counter()
    errors = Counter()
    for target, reading in zip(names, visual, strict=True):
        chosen = decode_line(reading, reader.language)
        values = {role: normalize(chosen[key] or "") for role, key in
                  (("greedy", "raw"), ("visual", "visual_value"), ("context", "value"))}
        for role, value in values.items():
            counts[f"{role}_exact"] += value == target
            errors[role] += Levenshtein.distance(target, value)
        counts["context_changes"] += values["context"] != values["visual"]
        counts["context_recovers_exact"] += values["context"] == target and values["visual"] != target
        counts["context_loses_exact"] += values["context"] != target and values["visual"] == target
    return {
        "images": len(names), "target_codepoints": sum(map(len, names)), **counts,
        "codepoint_edits": errors, "seconds": round(time.perf_counter() - start, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--booth-model", type=Path, required=True)
    parser.add_argument("--up-2023-csv", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--names", type=int, default=192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not features.check_feature("raqm"):
        parser.error("Install Pillow with Raqm support for Devanagari shaping")
    if args.names <= 0 or args.out.exists():
        parser.error("Supply a positive sample size and a new output path")
    cv2.setNumThreads(1)
    reader = BoothReader(args.booth_model)
    metadata = reader.language.metadata
    held_out = metadata.get("holdout_up_ac")
    if reader.script != "Deva" or not held_out:
        parser.error("Use a Devanagari pack with held-out UP constituencies")
    csv_sha = _sha256(args.up_2023_csv)
    if not any(source["year"] == 2023 and source["sha256"] == csv_sha for source in metadata["local_sources"]):
        parser.error("The roll-index file differs from the training source")
    names = {}
    for raw in _up_names(args.up_2023_csv, set(held_out)):
        name = _devanagari_name(raw, None)
        if name and len(name) <= 80:
            names.setdefault(tuple(tokens(name, "Deva")), name)
    rng = Random(SEED)
    targets = rng.sample(sorted(names.values()), min(args.names, len(names)))
    report = {
        "source": "synthetic images of held-out UP 2023 station names",
        "state": metadata["state"], "holdout_up_ac": held_out,
        "visual_model": reader.visual.weights.parent.name, "visual_sha256": _sha256(reader.visual.weights),
        "font_sha256": _sha256(args.font), "pack_sha256": _sha256(args.booth_model),
        "dataset_sha256": csv_sha, "sampling_seed": SEED,
        "clean": _measure(reader, targets, args.font, False),
        "degraded": _measure(reader, targets, args.font, True),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
