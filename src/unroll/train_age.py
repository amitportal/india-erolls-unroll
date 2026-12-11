"""Train a small age reader from the first aligned Delhi elector crops."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .document import open_pages


def digit_features(image):
    """Return one feature vector per distinct printed digit."""
    if image.size == 0:
        return []
    ink = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    _, _, regions, _ = cv2.connectedComponentsWithStats(ink)
    strokes = sorted(
        (x, y, w, h) for x, y, w, h, area in regions[1:]
        if w >= 2 and h >= max(4, image.shape[0] * .42) and area >= 5
    )
    if len(strokes) not in (2, 3):
        return []
    if any(left[0] + left[2] > right[0] for left, right in zip(strokes, strokes[1:])):
        return []
    vectors = []
    for x, y, w, h in strokes:
        glyph = cv2.resize(ink[y:y + h, x:x + w], (12, 18), interpolation=cv2.INTER_AREA)
        vectors.append(glyph.ravel().astype(np.float32) / 255.0)
    return vectors


def _read_digits(model, vectors):
    if not vectors:
        return None
    _, guess = model.predict(np.stack(vectors))
    reading = "".join(str(int(digit)) for digit in guess.ravel())
    return reading if not reading.startswith("0") and 18 <= int(reading) <= 120 else None


def read_age(model, image):
    """Read a value-only crop or return None when it cannot be segmented."""
    return _read_digits(model, digit_features(image))


def _examples(pdf, aligned):
    records = {}
    with aligned.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            field = row["fields"].get("age")
            if field and len(field["regions"]) == 1 and field["text"].isascii() and field["text"].isdigit():
                age = field["text"]
                if 18 <= int(age) <= 120:
                    records.setdefault(row["page_index"], []).append((row["source_sha256"], age, field["regions"][0]))
    with open_pages([pdf]) as (digest, _, pages):
        for page in pages:
            height, width = page.image.shape
            for expected, age, bbox in records.get(page.index, []):
                if digest != expected:
                    raise ValueError(f"PDF checksum differs from alignment: {pdf.name}")
                x0, y0, x1, y1 = (round(x * s) for x, s in zip(bbox, (width, height, width, height)))
                yield age, digit_features(page.image[y0:y1, x0:x1])


def train(pdfs, aligned, holdout_parts, holdout_ac, output, max_training_rolls, train_ac=None):
    train_x, train_y, test = [], [], []
    test_rolls, train_rolls = [], []
    for part_dir in sorted(aligned.iterdir()):
        source = part_dir / "examples.jsonl"
        pdf = pdfs / f"{part_dir.name}.pdf"
        if not source.is_file() or not pdf.is_file():
            continue
        tokens = pdf.stem.split("-")
        ac, part = int(tokens[3]), int(tokens[-2])
        if ac == holdout_ac or part in holdout_parts:
            test.extend(_examples(pdf, source))
            test_rolls.append(pdf.name)
        elif (train_ac is None or ac == train_ac) and len(train_rolls) < max_training_rolls:
            for age, vectors in _examples(pdf, source):
                if len(vectors) == len(age):
                    train_x.extend(vectors)
                    train_y.extend(int(digit) for digit in age)
            train_rolls.append(pdf.name)
    if not test or set(train_y) != set(range(10)):
        raise ValueError("Need held-out age crops and training examples for all ten digits")
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(1.0)
    svm.train(np.stack(train_x), cv2.ml.ROW_SAMPLE, np.array(train_y, dtype=np.int32))
    returned = correct = 0
    for age, vectors in test:
        reading = _read_digits(svm, vectors)
        if reading is not None:
            returned += 1
            correct += reading == age
    result = {
        "training_rolls": train_rolls, "evaluation_rolls": test_rolls, "training_digits": len(train_y),
        "evaluation_crops": len(test), "readings": returned, "exact_csv_agreement": correct,
        "evaluation_label_source": "provisional_diu_csv",
        "opencv": cv2.__version__,
    }
    output.mkdir(parents=True, exist_ok=False)
    svm.save(str(output / "age_svm.xml"))
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdfs", type=Path, required=True)
    parser.add_argument("--aligned", type=Path, required=True)
    holdout = parser.add_mutually_exclusive_group(required=True)
    holdout.add_argument("--holdout-part", action="append", type=int)
    holdout.add_argument("--holdout-ac", type=int)
    parser.add_argument("--train-ac", type=int)
    parser.add_argument("--training-rolls", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.training_rolls < 1 or (args.train_ac is not None and args.train_ac == args.holdout_ac):
        parser.error("Provide a positive training limit and disjoint training and holdout constituencies")
    cv2.setNumThreads(1)
    result = train(args.pdfs, args.aligned, set(args.holdout_part or []), args.holdout_ac,
                   args.out, args.training_rolls, train_ac=args.train_ac)
    print(f"{result['training_digits']} training digits. Exact provisional ages "
          f"{result['exact_csv_agreement']}/{result['readings']} reads, "
          f"{result['evaluation_crops']} evaluation crops.")


if __name__ == "__main__":
    main()
