"""Fit and score a compact BIO model on official Naamapadam splits."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import pyarrow.parquet as pq

from .entity_ner import EntityNER, TAGS, fit, spans


def dataset(root, language, split, cap=None):
    paths = sorted(root.glob(f"naamapadam-{language}-{split}-*.parquet"))
    if not paths:
        raise ValueError(f"No {language} {split} shards in {root}")
    shards = [pq.ParquetFile(path) for path in paths]
    total = sum(shard.metadata.num_rows for shard in shards)
    desired = min(cap, total) if cap else total
    sources = {}
    for path in paths:
        with path.open("rb") as stream:
            sources[path.name] = file_digest(stream, "sha256").hexdigest()

    def rows():
        index = 0
        for shard in shards:
            tags = json.loads(shard.schema_arrow.metadata[b"huggingface"])
            names = tags["info"]["features"]["ner_tags"]["feature"]["names"]
            remap = [TAGS.index(name) for name in names]
            for batch in shard.iter_batches(columns=["tokens", "ner_tags"]):
                for tokens, labels in zip(*(column.to_pylist() for column in batch.columns), strict=True):
                    index += 1
                    if index * desired // total > (index - 1) * desired // total:
                        yield tokens, [remap[label] for label in labels]

    return rows(), {"sentences": desired, "sources": sources}


def evaluate(model, rows):
    predicted, expected, correct = Counter(), Counter(), Counter()
    for tokens, labels in rows:
        found = set(spans(model.predict(tokens)))
        truth = set(spans(labels))
        for counts, occurrences in ((predicted, found), (expected, truth), (correct, found & truth)):
            counts.update(kind for _, _, kind in occurrences)
    return {
        kind: {
            "expected": expected[kind], "predicted": predicted[kind], "correct": correct[kind],
            "f1": round(2 * correct[kind] / max(1, expected[kind] + predicted[kind]), 4),
        } for kind in ("PER", "LOC", "ORG")
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--sources", required=True, type=Path)
    cli.add_argument("--language", choices=("hi", "gu"), required=True)
    cli.add_argument("--limit", type=int, default=100_000)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    report = args.out.with_suffix(".metrics.json")
    if args.limit < 1 or args.out.exists() or report.exists():
        cli.error("Use a positive training limit and a new output path")
    train, metadata = dataset(args.sources, args.language, "train", args.limit)
    pack = fit(train)
    pack["metadata"] = {"dataset": "ai4bharat/naamapadam", "language": args.language, **metadata}
    test, evaluation = dataset(args.sources, args.language, "test")
    evaluation["spans"] = evaluate(EntityNER(pack), test)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "xt", encoding="utf-8") as stream:
        json.dump(pack, stream, ensure_ascii=False, separators=(",", ":"))
    with report.open("x", encoding="utf-8") as stream:
        json.dump({"training": pack["metadata"], "test": evaluation}, stream, indent=2)
        stream.write("\n")
    print(json.dumps(evaluation["spans"]))


if __name__ == "__main__":
    main()
