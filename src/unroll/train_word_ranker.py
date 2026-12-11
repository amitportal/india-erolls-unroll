"""Fit and evaluate the English elector word ranker by constituency."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np

from .bench_visual import _roll_crops
from .visual import MODEL_ROOT, VisualReader
from .word_ranker import (
    PACK_VERSION, RANKED_ROLES, READERS, asset_hashes, candidate, choose, features, normalize,
)


def _rolls(corpus, constituency, count):
    pattern = re.compile(rf"^2025-EROLLGEN-U05-{constituency}-FinalRoll-Revision1-ENG-(\d+)-WI$")
    available = []
    for aligned in (corpus / "aligned").iterdir():
        match = pattern.fullmatch(aligned.name)
        if match and (aligned / "examples.jsonl").is_file():
            pdf = corpus / "pdfs" / f"{aligned.name}.pdf"
            if pdf.is_file():
                available.append((int(match[1]), pdf, aligned / "examples.jsonl"))
    available.sort()
    if len(available) < count:
        raise ValueError(f"Need {count} aligned rolls in constituency {constituency}")
    return [available[index * len(available) // count][1:] for index in range(count)]


def _cohort(readers, rolls, max_boxes):
    fields = defaultdict(list)
    for pdf, aligned in rolls:
        samples = list(_roll_crops(pdf, aligned, max_boxes))
        crops = [crop for role, _, pieces in samples if role in RANKED_ROLES for crop in pieces]
        results = [iter(reader.read(crops)) for reader in readers]
        for role, expected, pieces in samples:
            if role in RANKED_ROLES:
                readings = [candidate([next(lines) for _ in pieces]) for lines in results]
                fields[role].append((normalize(expected), *readings))
    return fields


def _fit(rows):
    one_correct = [(features(first, second), second[0] == target)
                   for target, first, second in rows if (first[0] == target) != (second[0] == target)]
    n_features = len(features(("", 0), ("", 0)))
    weights = np.zeros(n_features)
    if len(one_correct) < 20:
        return weights.tolist(), len(one_correct)
    inputs, outcomes = zip(*one_correct, strict=True)
    x, y = np.asarray(inputs), np.asarray(outcomes, dtype=float)
    penalty = np.full(n_features, 0.02 * len(y))
    penalty[0] = 0.001 * len(y)
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(x @ weights, -30, 30)))
        gradient = x.T @ (p - y) + penalty * weights
        curvature = (x.T * (p * (1 - p))) @ x + np.diag(penalty)
        weights -= np.linalg.solve(curvature, gradient)
    return weights.tolist(), len(one_correct)


def _evaluate(rows, route):
    counts = Counter(examples=len(rows), primary_exact=0, alternate_exact=0, selected_exact=0,
                     either_exact=0, selected_alternate=0, primary_space_insensitive=0,
                     selected_space_insensitive=0)
    for target, first, second in rows:
        choice = choose(first, second, route)
        selected = (first, second)[choice][0]
        counts["primary_exact"] += first[0] == target
        counts["alternate_exact"] += second[0] == target
        counts["selected_exact"] += selected == target
        counts["either_exact"] += target in (first[0], second[0])
        counts["selected_alternate"] += choice
        counts["primary_space_insensitive"] += first[0].replace(" ", "") == target.replace(" ", "")
        counts["selected_space_insensitive"] += selected.replace(" ", "") == target.replace(" ", "")
    return dict(counts)


def _tune(train, tune):
    weights, fitting_rows = _fit(train)
    route = {"mode": "primary", "weights": weights, "threshold": 0}
    if not tune:
        return route, fitting_rows
    baseline = _evaluate(tune, route)["selected_exact"]
    best = baseline
    trials = [("alternate", 0)]
    if fitting_rows >= 20:
        trials.extend(("rank", threshold) for threshold in (-2, -1, -0.5, 0, 0.5, 1, 2))
    for mode, threshold in trials:
        candidate_route = {**route, "mode": mode, "threshold": threshold}
        exact = _evaluate(tune, candidate_route)["selected_exact"]
        if exact >= baseline + max(3, round(0.003 * len(tune))) and exact > best:
            route, best = candidate_route, exact
    return route, fitting_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--train-ac", type=int, required=True)
    parser.add_argument("--tune-ac", type=int, required=True)
    parser.add_argument("--test-ac", type=int, nargs="+", required=True)
    parser.add_argument("--rolls-per-ac", type=int, default=10)
    parser.add_argument("--boxes-per-roll", type=int, default=160)
    parser.add_argument("--replay", type=Path, help="reuse the constituency and roll sample assignments in a prior pack")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    constituencies = (args.train_ac, args.tune_ac, *args.test_ac)
    if len(set(constituencies)) != len(constituencies):
        parser.error("Use disjoint constituencies for training, tuning, and testing")
    if min(args.rolls_per_ac, args.boxes_per_roll) < 1 or args.out.exists():
        parser.error("Use positive sample sizes and a new output path")
    cv2.setNumThreads(1)
    readers = [VisualReader(name) for name in READERS]
    previous = json.loads(args.replay.read_text(encoding="utf-8"))["evaluation"] if args.replay else None
    if previous and (previous["train_ac"], previous["tune_ac"], *previous["test_ac"]) != constituencies:
        parser.error("The replay constituencies differ from the requested split")
    if previous and previous["boxes_per_roll"] != args.boxes_per_roll:
        parser.error("The replay sample size differs from the requested sample size")
    reader_hashes = asset_hashes()
    reports = {}
    cohorts = {}
    started = time.perf_counter()
    for ac in constituencies:
        if previous:
            stems = previous["cohorts"][str(ac)]["rolls"]
            rolls = [(args.corpus / "pdfs" / f"{stem}.pdf",
                      args.corpus / "aligned" / stem / "examples.jsonl") for stem in stems]
        else:
            rolls = _rolls(args.corpus, ac, args.rolls_per_ac)
        cohorts[ac] = _cohort(readers, rolls, args.boxes_per_roll)
        fingerprints = {}
        for pdf, aligned in rolls:
            summary = json.loads(aligned.with_name("summary.json").read_text(encoding="utf-8"))
            fingerprints[pdf.stem] = {key: summary[key] for key in ("source_sha256", "csv_sha256")}
        if previous:
            expected = previous["cohorts"][str(ac)].get("input_sha256")
            if expected and expected != fingerprints:
                raise ValueError(f"Input checksums changed for constituency {ac}")
        reports[ac] = {"rolls": [pdf.stem for pdf, _ in rolls], "input_sha256": fingerprints}
        print(f"AC {ac}: {sum(map(len, cohorts[ac].values())):,} field examples", flush=True)
    roles = {}
    fitting = {}
    for role in RANKED_ROLES:
        roles[role], fitting[role] = _tune(cohorts[args.train_ac][role], cohorts[args.tune_ac][role])
        for ac, report in reports.items():
            report.setdefault("fields", {})[role] = _evaluate(cohorts[ac][role], roles[role])
    pack = {
        "version": PACK_VERSION, "assets": reader_hashes, "roles": roles,
        "evaluation": {
            "label_source": "provisional_diu_csv",
            "train_ac": args.train_ac, "tune_ac": args.tune_ac, "test_ac": args.test_ac,
            "boxes_per_roll": args.boxes_per_roll, "fitting_examples": fitting, "cohorts": reports,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(pack, stream, indent=2)
        stream.write("\n")
    print(f"Wrote the word ranker in {time.perf_counter() - started:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
