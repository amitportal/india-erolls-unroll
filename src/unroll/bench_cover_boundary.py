"""Fit and score PIN crop boundaries on seeded synthetic Gujarati covers."""

from argparse import ArgumentParser
import json
from types import SimpleNamespace

import cv2
import numpy as np

from .cover import _geography_value_x, _profile


ROLES = ("main_town_village", "police_station", "subdistrict", "district", "pin_code")
NOMINAL = 152
OFFSETS = np.arange(-6, 7)


def _example(rng, literals, degraded):
    image = np.full((len(ROLES) * 27, 280), 255, np.uint8)
    hits = {}
    edge = NOMINAL + int(rng.integers(-4, 5))
    spaces = rng.integers(2, 8, len(ROLES))
    for index, role in enumerate(ROLES):
        label = literals[role].variants[0]
        top = index * 27 + 5
        height, width = label.shape
        image[top:top + height, 2:2 + width] = label
        hits[role] = SimpleNamespace(bbox=(2, top, 2 + width, top + height))
        for y in (top + 3, top + 8):
            image[y:y + 2, edge - 2:edge] = 0
        value_left = edge + int(spaces[index])
        if role == "pin_code":
            cv2.putText(image, str(rng.integers(100000, 999999)), (value_left, top + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, 0, 1, cv2.LINE_8)
        else:
            value = literals["polling_station_name"].variants[0][:, :48]
            image[top:top + value.shape[0], value_left:value_left + value.shape[1]] = value
        if degraded and rng.random() < 0.24:
            image[top + 3:top + 5, edge - 2:edge] = 255
        if degraded and rng.random() < 0.24:
            x = edge + int(rng.choice((-5, -4, 2, 3)))
            image[top + 6:top + 8, x:x + 1] = 0
    if degraded:
        image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.45, 0.90)))
    return image, hits, edge, edge + int(spaces[-1])


def _features(image, hits, x):
    strips = np.stack([image[hit.bbox[1]:hit.bbox[1] + 13, x - 5:x + 8] for hit in hits.values()])
    ink = (255 - strips) / 255.0
    columns = ink.sum(axis=1)
    pairs = (ink[:, 2:6] * ink[:, 7:11]).sum(axis=1)
    return np.concatenate((columns.mean(axis=0), pairs.mean(axis=0), columns[-1], [(x - NOMINAL) / 6]))


def _dataset(count, seed, degraded):
    rng = np.random.default_rng(seed)
    _, literals = _profile("gu")
    rows, targets, baselines = [], [], []
    candidates = NOMINAL + OFFSETS
    for _ in range(count):
        image, hits, edge, first_digit = _example(rng, literals, degraded)
        rows.append([_features(image, hits, x) for x in candidates])
        targets.append((candidates >= edge) & (candidates <= first_digit))
        boundary = _geography_value_x(image, NOMINAL, hits)
        baselines.append((edge <= NOMINAL <= first_digit, edge <= boundary <= first_digit))
    return np.asarray(rows), np.asarray(targets), np.mean(baselines, axis=0).tolist()


def _fit(features, targets, mine=False):
    """Fit a linear scorer with uniform or model-selected difficult examples."""
    flat = features.reshape(-1, features.shape[-1])
    labels = targets.flatten().astype(float)
    coefficients = np.zeros(flat.shape[1])
    for step in range(100):
        error = 1 / (1 + np.exp(-np.clip(flat @ coefficients, -20, 20))) - labels
        if mine and step >= 25:
            difficult = np.abs(error.reshape(targets.shape))
            cutoff = np.partition(difficult, -3, axis=1)[:, -3, None]
            error *= 1 + 2 * (difficult >= cutoff).flatten()
        coefficients -= 0.10 * (flat.T @ error / len(error) + 0.003 * coefficients)
    return coefficients


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=350)
    parser.add_argument("--test", type=int, default=200)
    args = parser.parse_args()
    if min(args.train, args.test) < 1:
        parser.error("Training and test counts must be positive")
    cv2.setNumThreads(1)
    examples, targets, _ = _dataset(args.train, 2024, degraded=True)
    models = {
        "ordinary_augmentation": _fit(examples, targets),
        "model_selected_hard_examples": _fit(examples, targets, mine=True),
    }
    result = {"training_examples": len(examples), "test_examples_per_group": args.test, "source": "synthetic"}
    for index, group in enumerate(("clean", "degraded")):
        features, acceptable, (fixed, geometric) = _dataset(args.test, 918 + index, degraded=bool(index))
        rates = {"fixed_boundary": fixed, "repeated_separator": geometric}
        for name, model in models.items():
            choices = np.argmax(features @ model, axis=1)
            rates[name] = float(acceptable[np.arange(args.test), choices].mean())
        result[group] = rates
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
