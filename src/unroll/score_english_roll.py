"""Score parsed English fields against the exact-edition provisional alignment."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .word_ranker import normalize


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def score(output, alignment):
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    prepared = json.loads((alignment / "summary.json").read_text(encoding="utf-8"))
    if summary["source_sha256"] != prepared["source_sha256"]:
        raise ValueError("Parsed output and alignment refer to different source PDFs")
    page_indices = {row["page_id"]: row["page_index"] for row in _rows(output / "pages.jsonl")}
    boxes = {(page_indices[row["page_id"]], row["box_index"]): row for row in _rows(output / "boxes.jsonl")}
    stats = defaultdict(Counter)
    aligned_boxes = 0
    for annotation in _rows(alignment / "examples.jsonl"):
        key = annotation["page_index"], annotation["box_index"]
        box = boxes.get(key, {})
        aligned_boxes += 1
        for role, target in annotation["fields"].items():
            expected = normalize(target["text"])
            observed = box.get("fields", {}).get(role, {})
            text = normalize(observed.get("raw") or "")
            count = stats[role]
            multiline = len(observed.get("regions", ())) > 1
            count["examples"] += 1
            count["exact"] += text == expected
            count["multiline_examples"] += multiline
            count["multiline_exact"] += multiline and text == expected
            count["space_insensitive_exact"] += text.replace(" ", "") == expected.replace(" ", "")
            count["codepoint_edits"] += Levenshtein.distance(text, expected)
            count["target_codepoints"] += len(expected)
            count["blank"] += not text
            count["read_status"] += observed.get("status") == "read"
    totals = Counter()
    for counts in stats.values():
        totals.update(counts)
    return {
        "source_sha256": summary["source_sha256"], "label_source": "provisional_diu_csv",
        "source_pdf": prepared["pdf"], "label_sha256": prepared["csv_sha256"],
        "pages": len(page_indices), "detected_boxes": len(boxes),
        "aligned_boxes": aligned_boxes, "csv_rows": prepared["csv_rows"],
        "visual_readers": summary["visual_readers"],
        "fields": stats, "totals": totals,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = score(args.parsed, args.alignment)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(report["totals"])))


if __name__ == "__main__":
    main()
