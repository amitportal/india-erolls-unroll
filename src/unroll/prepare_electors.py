"""Align Delhi CSV labels to value crops using printed serial and EPIC."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2

from .document import open_pages
from .layout import detect_layout


PDF_NAME = re.compile(r"2025-EROLLGEN-U05-\d+-FinalRoll-Revision1-ENG-\d+-WI\.pdf")
CSV_FIELDS = {"ID", "Name", "Father_Name", "Husband_Name", "House_Number", "Age", "Gender", "EPIC_ID"}


def _serial(value):
    text = value.strip()
    return str(int(text)) if re.fullmatch("[0-9]+", text) else ""


def _epic(value):
    return "".join(value.split()).upper()


def _labels(path):
    matches = defaultdict(list)
    total = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != CSV_FIELDS:
            raise ValueError(f"Unexpected columns in {path.name}")
        for number, row in enumerate(reader, 1):
            total += 1
            if None in row or any(value is None for value in row.values()):
                continue
            key = _serial(row["ID"]), _epic(row["EPIC_ID"])
            if all(key):
                matches[key].append((number, row))
    return {key: rows[0] for key, rows in matches.items() if len(rows) == 1}, total


def _ocr_header(reader, api, image, bbox):
    from ._primitives import trim

    h, w = image.shape
    x0, y0, x1, y1 = (round(value * size) for value, size in zip(bbox, (w, h, w, h)))
    patch = image[y0:y1, x0:x1]
    if not patch.size:
        return ""
    patch = trim(patch, margin=2, dark=170)
    patch = cv2.resize(patch, None, fx=3, fy=3)
    padded = cv2.copyMakeBorder(patch, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    return reader.read(api, padded)


def _value_targets(box, row):
    columns = {"name": "Name", "house_no": "House_Number", "age": "Age", "gender": "Gender"}
    relation = box["labels"].get("relative_name", {}).get("literal_id")
    if relation in ("father", "husband"):
        columns["relative_name"] = "Father_Name" if relation == "father" else "Husband_Name"
    return {
        field: {"text": row[column].strip(), "regions": box["regions"][field]}
        for field, column in columns.items() if row[column].strip() and field in box["regions"]
    }


def prepare(pdf, csv_path, output):
    from .headers import HeaderOCR

    cv2.setNumThreads(1)
    if not PDF_NAME.fullmatch(pdf.name) or pdf.stem != csv_path.stem:
        raise ValueError("Use a Delhi 2025 English PDF and a CSV of the exact same part and edition")
    labels, label_count = _labels(csv_path)
    reader = HeaderOCR()
    serial_api = "part"
    epic_api = "assembly"
    counts = Counter()
    candidates = defaultdict(list)
    with open_pages([pdf]) as (source_id, unit, pages):
        for page in pages:
            counts["pages"] += 1
            _, boxes = detect_layout(page, source_id, unit)
            for box in boxes:
                counts["detected_boxes"] += 1
                if not {"serial_no", "epic"}.issubset(box["regions"]):
                    counts["missing_header_regions"] += 1
                    continue
                serial = _serial(_ocr_header(reader, serial_api, page.image, box["regions"]["serial_no"][0]))
                epic = _epic(_ocr_header(reader, epic_api, page.image, box["regions"]["epic"][0]))
                if (serial, epic) in labels:
                    candidates[serial, epic].append((page.index, box))
                else:
                    counts["no_exact_csv_key"] += 1

    records = []
    for key, uses in candidates.items():
        if len(uses) != 1:
            counts["ambiguous_printed_key"] += len(uses)
            continue
        index, box = uses[0]
        line, row = labels[key]
        records.append({
            "source_sha256": source_id,
            "page_index": index,
            "box_index": box["box_index"],
            "csv_row": line,
            "match_basis": "unique_exact_serial_and_epic",
            "label_source": "provisional_diu_csv",
            "fields": _value_targets(box, row),
        })
    records.sort(key=lambda row: (row["page_index"], row["box_index"]))
    with csv_path.open("rb") as stream:
        label_hash = file_digest(stream, "sha256").hexdigest()
    summary = {
        "pdf": pdf.name, "source_sha256": source_id, "csv_sha256": label_hash,
        "csv_rows": label_count, "unique_csv_keys": len(labels), **counts, "aligned_boxes": len(records),
        "field_targets": dict(Counter(field for row in records for field in row["fields"])),
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output) as staging:
        result = Path(staging) / pdf.stem
        result.mkdir()
        with (result / "examples.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        (result / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        result.rename(output / pdf.stem)
    return summary


def _prepare_task(task):
    return prepare(*task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdfs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    tasks = []
    for pdf in sorted(args.pdfs.glob("*.pdf")):
        label = args.labels / pdf.with_suffix(".csv").name
        if PDF_NAME.fullmatch(pdf.name) and label.is_file() and not (args.out / pdf.stem).exists():
            tasks.append((pdf, label, args.out))
    if not tasks:
        parser.exit(0, "No new local PDF and CSV pairs\n")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(_prepare_task, tasks[:args.limit]):
            print(f"{result['pdf']}: {result['aligned_boxes']}/{result.get('detected_boxes', 0)} aligned boxes",
                  flush=True)


if __name__ == "__main__":
    main()
