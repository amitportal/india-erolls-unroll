"""Measure booth transcription on checked PDF regions."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import time

import cv2
from rapidfuzz.distance import Levenshtein

from .booth_reader import BoothReader
from .document import open_pages
from .word_ranker import normalize


def benchmark(manifest_path, model_path):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_page = defaultdict(list)
    for row in data["annotations"]:
        by_page[row["page"]].append(row)
    if not by_page or min(by_page) < 1:
        raise ValueError("Use a manifest with one-based page annotations")
    reader = BoothReader(model_path)
    counts = Counter(crops=0, target_codepoints=0, needs_review=0, context_changes=0,
                     context_recovers_exact=0, context_loses_exact=0)
    edits = Counter()
    started = time.perf_counter()
    source = manifest_path.parent / data["pdf"]
    with open_pages([source]) as (checksum, _, pages):
        if checksum != data["source_sha256"]:
            raise ValueError("The PDF differs from the annotated source")
        for page in pages:
            number = page.index + 1
            if number > max(by_page):
                break
            for row in by_page.get(number, []):
                target = normalize(row["target"])
                role = row.get("role", "polling_station_address")
                result = reader.read(page.image, row["bbox"], role)
                values = {
                    mode: normalize(" ".join(line[key] or "" for line in result["lines"]))
                    for mode, key in (("greedy", "raw"), ("visual", "visual_value"), ("context", "value"))
                }
                counts["crops"] += 1
                counts["target_codepoints"] += len(target)
                counts["needs_review"] += result["status"] != "read"
                counts["context_changes"] += values["context"] != values["visual"]
                counts["context_recovers_exact"] += values["context"] == target and values["visual"] != target
                counts["context_loses_exact"] += values["context"] != target and values["visual"] == target
                for mode, value in values.items():
                    counts[f"{mode}_exact"] += value == target
                    edits[mode] += Levenshtein.distance(target, value)
    if counts["crops"] != len(data["annotations"]):
        raise ValueError("Some annotations are past the end of the PDF")
    with model_path.open("rb") as stream:
        pack_hash = file_digest(stream, "sha256").hexdigest()
    with reader.visual.weights.open("rb") as stream:
        visual_hash = file_digest(stream, "sha256").hexdigest()
    return {
        "source": data.get("url", source.name), "source_sha256": checksum, "pack_sha256": pack_hash,
        "visual_model": reader.visual.weights.parent.name, "visual_sha256": visual_hash,
        "script": reader.script, "state": reader.state, **counts, "codepoint_edits": edits,
        "seconds": round(time.perf_counter() - started, 3),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--labels", type=Path, required=True)
    cli.add_argument("--booth-model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a new output path")
    cv2.setNumThreads(1)
    report = benchmark(args.labels, args.booth_model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
