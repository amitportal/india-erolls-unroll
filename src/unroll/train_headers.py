"""Build the English heading model from checked source-image transcriptions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2

from .document import open_pages
from .headers import HeaderGlyphs, SIZE, THRESHOLDS, clean_header, glyphs
from .layout import detect_layout
from .visual import crop_value


def _examples(manifest, root):
    for part in manifest:
        annotations = part["pages"]
        path = root / part["pdf"]
        with open_pages([path]) as (source, unit, pages):
            for page in pages:
                wanted = annotations.get(str(page.index + 1))
                if wanted is None:
                    continue
                layout, _ = detect_layout(page, source, unit)
                regions = dict(layout["headers"])
                regions.update((heading["literal_id"], heading) for heading in layout["headings"])
                for role, actual in wanted.items():
                    bbox = regions.get(role, {}).get("value_bbox")
                    if bbox is None:
                        raise ValueError(f"Missing {role} on page {page.index + 1} of {path.name}")
                    image = clean_header(crop_value(page.image, bbox))
                    yield role, actual, image


def _extract(examples):
    templates = defaultdict(set)
    used = 0
    for _, text, image in examples:
        chars = text.replace(" ", "")
        count = 0
        for threshold in THRESHOLDS:
            vectors, spans = glyphs(image, threshold)
            if len(chars) != len(vectors):
                continue
            # A different count means adjacent glyphs touched or an artifact split a glyph.
            for char, vector in zip(chars, vectors, strict=True):
                sizes = tuple(int(value) for value in vector[:3])
                ink = (vector[3:] * 255).round().astype("uint8").tobytes().hex()
                templates[char].add((*sizes, ink))
            count += 1
        used += bool(count)
    return {key: sorted(values) for key, values in sorted(templates.items())}, used


def _check(examples, reader):
    report = defaultdict(lambda: {"examples": 0, "returned": 0, "exact": 0, "space_insensitive_exact": 0})
    for role, target, image in examples:
        result = reader.read(image, role)
        row = report[role]
        row["examples"] += 1
        if result:
            row["returned"] += 1
            row["exact"] += result[0] == target
            row["space_insensitive_exact"] += result[0].replace(" ", "") == target.replace(" ", "")
    return dict(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = json.loads(args.labels.read_text(encoding="utf-8"))
    train = list(_examples(data["train"], args.root))
    templates, used = _extract(train)
    model = {"version": 1, "size": list(SIZE), "templates": templates}
    result = HeaderGlyphs(model)
    model["evaluation"] = {
        "training_lines": len(train), "lines_aligned": used,
        "glyph_classes": len(templates), "test": _check(_examples(data["test"], args.root), result),
    }
    print(json.dumps(model["evaluation"], indent=2))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(model, stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
