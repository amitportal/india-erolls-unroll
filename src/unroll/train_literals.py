"""Prepare English box label features and train a local visual classifier."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .document import open_pages
from .layout import RELATIVE_LITERALS, detect_layout, load_profile


CLASSES = ("background", "name", *RELATIVE_LITERALS, "house", "age", "gender")
SIZE = (64, 16)


def features(image):
    """Keep the ink distribution and original aspect ratio of the crop."""
    h, w = image.shape
    image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    ink = (255.0 - image.astype(np.float32)) / 255.0
    shape = np.array([0.5 * np.log1p(w / h)], dtype=np.float32)
    return np.concatenate((ink.ravel(), shape))


def _crop(image, bbox):
    h, w = image.shape
    x0, y0, x1, y1 = (round(value * size) for value, size in zip(bbox, (w, h, w, h)))
    return image[y0:y1, x0:x1], (x0, y0, x1, y1)


def _page_samples(page, boxes, source_id):
    for box in boxes:
        for hit in box["labels"].values():
            label = hit["literal_id"]
            if label not in CLASSES or hit["score"] < 0.85:
                continue
            image, (x0, y0, x1, y1) = _crop(page.image, hit["bbox"])
            sample = {
                "source_sha256": source_id,
                "page_index": page.index,
                "box_index": box["box_index"],
                "bbox": hit["bbox"],
                "label": label,
                "label_source": "template_match",
                "template_score": hit["score"],
            }
            yield features(image), sample
            # Sample a displaced window in the same card. The target class
            # describes this window and makes no claim about other print.
            if label == "house":
                width, height = x1 - x0, y1 - y0
                card_width = round(box["bbox"][2] * page.image.shape[1])
                x = x1 + max(3, width // 8)
                if x + width < card_width:
                    displaced = page.image[y0:y1, x:x + width]
                    bounds = [x / page.image.shape[1], y0 / page.image.shape[0],
                              (x + width) / page.image.shape[1], (y0 + height) / page.image.shape[0]]
                    yield features(displaced), {
                        **sample, "bbox": bounds, "label": "background",
                        "label_source": "displaced_house_window", "template_score": None,
                    }


def _expand(paths):
    return [source for path in paths for source in (sorted(path.glob("*.pdf")) if path.is_dir() else [path])]


def _collect(paths):
    vectors, samples, sources = [], [], {}
    for path in _expand(paths):
        with open_pages([path]) as (source_id, unit, pages):
            if source_id in sources:
                raise ValueError(f"Duplicate input bytes: {path.name}")
            sources[source_id] = path.name
            for page in pages:
                _, boxes = detect_layout(page, source_id, unit)
                for vector, sample in _page_samples(page, boxes, source_id):
                    vectors.append(vector)
                    samples.append(sample)
    if not vectors:
        raise ValueError("No labelled box crops found")
    labels = np.array([CLASSES.index(sample["label"]) for sample in samples], dtype=np.int32)
    return np.stack(vectors), labels, samples, sources


def _seed_samples():
    """Add controlled variations of the original fixed phrases."""
    rng = np.random.default_rng(23)
    result, labels = [], []
    for label, literal in load_profile()["box_literals"].items():
        base = literal.variants[0]
        height, width = base.shape
        for _ in range(64):
            image = cv2.copyMakeBorder(base, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
            angle = rng.uniform(-2.5, 2.5)
            transform = cv2.getRotationMatrix2D(((width + 6) / 2, (height + 6) / 2), angle, rng.uniform(.85, 1.12))
            image = cv2.warpAffine(image, transform, (width + 6, height + 6), borderValue=255)
            image = np.clip(image.astype(np.float32) + rng.normal(0, 8, image.shape), 0, 255).astype(np.uint8)
            result.append(features(image))
            labels.append(CLASSES.index(label))
    return np.stack(result), np.array(labels, dtype=np.int32)


def _summary(actual, predicted):
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (actual, predicted), 1)
    return {
        "examples": len(actual),
        "agreement": float(np.mean(actual == predicted)),
        "confusion_rows_actual": confusion.tolist(),
        "per_class": {
            label: {
                "examples": int(confusion[i].sum()),
                "correct": int(confusion[i, i]),
            }
            for i, label in enumerate(CLASSES)
        },
    }


def train(train_paths, eval_paths, output):
    """Write features, provenance, trained weights, and weak-label metrics."""
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    tx, ty, train_samples, train_sources = _collect(train_paths)
    ex, ey, eval_samples, eval_sources = _collect(eval_paths)
    if train_sources.keys() & eval_sources.keys():
        raise ValueError("Training and evaluation share source bytes")
    seed_x, seed_y = _seed_samples()
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(0.5)
    fit_x = np.concatenate((tx, seed_x))
    fit_y = np.concatenate((ty, seed_y))
    model.train(fit_x, cv2.ml.ROW_SAMPLE, fit_y)
    _, guesses = model.predict(ex)
    metrics = {
        "profile": load_profile()["id"],
        "profile_version": load_profile()["version"],
        "opencv": cv2.__version__,
        "classes": CLASSES,
        "training_examples": dict(sorted(Counter(x["label"] for x in train_samples).items())),
        "synthetic_seed_examples": len(seed_y),
        "training_sources": train_sources,
        "evaluation_sources": eval_sources,
        "evaluation_label_type": "weak_template_and_displaced_window_labels",
        "evaluation": _summary(ey, guesses.ravel().astype(int)),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".training-", dir=output.parent) as staging:
        work = Path(staging) / "artifacts"
        work.mkdir()
        model_file = work / "literal_svm.xml"
        model.save(str(model_file))
        metrics["model_bytes"] = model_file.stat().st_size
        metrics["model_sha256"] = sha256(model_file.read_bytes()).hexdigest()
        np.savez_compressed(work / "features.npz", train_x=tx, train_y=ty, seed_x=seed_x, seed_y=seed_y,
                            eval_x=ex, eval_y=ey)
        with (work / "examples.jsonl").open("w", encoding="utf-8") as stream:
            for split, samples in (("train", train_samples), ("eval", eval_samples)):
                for sample in samples:
                    stream.write(json.dumps({"split": split, **sample}) + "\n")
        (work / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        work.rename(output)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path, required=True, help="training PDFs or PDF directories")
    parser.add_argument("--eval", nargs="+", type=Path, required=True, help="separate evaluation PDFs or directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        counts = train(args.train, args.eval, args.out)["evaluation"]
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"unroll training: {error}\n")
    print(f"Weak-label agreement {counts['agreement']:.2%} over {counts['examples']:,} crops")


if __name__ == "__main__":
    main()
