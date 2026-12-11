"""Compare small direct visual readers on aligned elector value crops."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import time
import unicodedata

import cv2
import onnxruntime as ort

from .document import open_pages
from .layout import detect_layout
from .visual import MODEL_ROOT, VisualReader, crop_value


def _normalize(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


def _roll_crops(pdf, aligned, max_boxes, *, refresh_layout=False):
    by_page = defaultdict(list)
    rows = [json.loads(line) for line in aligned.read_text(encoding="utf-8").splitlines()]
    if not rows or max_boxes < 1:
        raise ValueError(f"No usable sample requested for {pdf.name}")
    sample_count = min(len(rows), max_boxes)
    for i in range(sample_count):
        row = rows[i * len(rows) // sample_count]
        by_page[row["page_index"]].append(row)
    with open_pages([pdf]) as (digest, unit, pages):
        for page in pages:
            selected = by_page.get(page.index, [])
            if not selected:
                continue
            boxes = detect_layout(page, digest, unit)[1] if refresh_layout else None
            for row in selected:
                if row["source_sha256"] != digest:
                    raise ValueError(f"PDF differs from the aligned source: {pdf.name}")
                for field, target in row["fields"].items():
                    regions = target["regions"]
                    if boxes is not None:
                        index = row["box_index"]
                        current = boxes[index]["regions"].get(field) if index < len(boxes) else None
                        if not current or current[0] != regions[0]:
                            continue
                        regions = current
                    pieces = [crop_value(page.image, bbox) for bbox in regions]
                    if pieces and all(piece is not None for piece in pieces):
                        yield field, target["text"], pieces


def _measure(reader, samples):
    counts = defaultdict(Counter)
    images = [image for _, _, pieces in samples for image in pieces]
    start = time.perf_counter()
    predictions = iter(reader.read(images))
    elapsed = time.perf_counter() - start
    for field, label, pieces in samples:
        output = _normalize(" ".join(next(predictions)[0] for _ in pieces))
        expected = _normalize(label)
        counts[field]["examples"] += 1
        counts[field]["readings"] += bool(output)
        counts[field]["exact"] += output == expected
        counts[field]["casefold_exact"] += output.casefold() == expected.casefold()
    with reader.weights.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {
        "weights_bytes": reader.weights.stat().st_size,
        "weights_sha256": digest,
        "visual_seconds": elapsed,
        "line_crops": len(images),
        "fields": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--roll", action="append", required=True, help="exact PDF stem from the aligned corpus")
    parser.add_argument("--model", action="append", required=True, help="model directory name under models/")
    parser.add_argument("--max-boxes", type=int, default=200, help="evenly spaced aligned boxes per roll")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_boxes < 1 or args.out.exists():
        parser.error("Use a positive sample size and a new output path")
    if any(Path(name).name != name or name in (".", "..") for name in (*args.roll, *args.model)):
        parser.error("Specify exact roll stems and model directory names")
    cv2.setNumThreads(1)
    samples = []
    for stem in args.roll:
        pdf = args.corpus / "pdfs" / f"{stem}.pdf"
        aligned = args.corpus / "aligned" / stem / "examples.jsonl"
        samples.extend(_roll_crops(pdf, aligned, args.max_boxes))
    if not samples:
        parser.error("No valid crops found in the requested rolls")
    measurements = {}
    for model in args.model:
        measurements[model] = _measure(VisualReader(MODEL_ROOT / model), samples)
    report = {
        "rolls": args.roll,
        "max_boxes_per_roll": args.max_boxes,
        "label_source": "provisional_diu_csv",
        "sampling": "evenly spaced within each aligned roll",
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "models": measurements,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Compared {len(measurements)} models over {len(samples):,} field crops")


if __name__ == "__main__":
    main()
