"""Recognize named spans in tokenized Indian-language text."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from math import log
from pathlib import Path
import unicodedata


TAGS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")
WEIGHTS = {"word": 1.0, "prefix": 0.22, "suffix": 0.22, "left": 0.40, "right": 0.40}


def features(tokens):
    words = [unicodedata.normalize("NFC", word).casefold() for word in tokens]
    padded = ["<start>", *words, "<end>"]
    for index, word in enumerate(words):
        yield [("word", word), ("prefix", word[:3]), ("suffix", word[-3:]),
               ("left", padded[index]), ("right", padded[index + 2])]


def spans(tags):
    """Return (start, exclusive end, entity type) triples from BIO tags."""
    result = []
    start, entity = 0, None
    for index, tag in enumerate([*tags, 0]):
        prefix, _, kind = TAGS[tag].partition("-")
        if prefix == "I" and kind == entity:
            continue
        if entity:
            result.append((start, index, entity))
        start, entity = index, kind or None
    return result


class EntityNER:
    def __init__(self, pack):
        if pack["version"] != 1:
            raise ValueError("Unsupported entity model")
        self.metadata = pack["metadata"]
        self.tables = pack["features"]
        self.prior = self._probabilities(pack["tags"])
        self.transitions = [
            [log(p) if not TAGS[target].startswith("I-") or
             (source < len(TAGS) and TAGS[source][2:] == TAGS[target][2:])
             else float("-inf")
             for target, p in enumerate(self._probabilities(row))]
            for source, row in enumerate(pack["transitions"])
        ]

    @staticmethod
    def _probabilities(counts):
        total = sum(counts) + len(TAGS)
        return [(count + 1) / total for count in counts]

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return cls(json.load(file))

    def predict(self, tokens):
        """Decode the best BIO sequence with learned transition scores."""
        if not tokens:
            return []
        scores = self.transitions[-1]
        choices = []
        for position, terms in enumerate(features(tokens)):
            emissions = [0.0] * len(TAGS)
            for role, term in terms:
                counts = self.tables[role].get(term)
                if not counts:
                    continue
                denominator = sum(counts) + 5
                for tag, prior in enumerate(self.prior):
                    ratio = (counts[tag] / prior + 5) / denominator
                    emissions[tag] += WEIGHTS[role] * log(ratio)
            if position == 0:
                scores = [a + b for a, b in zip(scores, emissions, strict=True)]
                continue
            current, previous = [], []
            for tag, emission in enumerate(emissions):
                best, source = max(
                    (score + self.transitions[source][tag], source)
                    for source, score in enumerate(scores)
                )
                current.append(best + emission)
                previous.append(source)
            choices.append(previous)
            scores = current
        tag = max(range(len(TAGS)), key=scores.__getitem__)
        tags = [tag]
        for previous in reversed(choices):
            tag = previous[tag]
            tags.append(tag)
        return tags[::-1]

    def entities(self, tokens):
        return [
            {"start_token": start, "end_token": end, "type": kind, "text": " ".join(tokens[start:end])}
            for start, end, kind in spans(self.predict(tokens))
        ]


def fit(rows):
    counts = [0] * len(TAGS)
    transitions = [[0] * len(TAGS) for _ in range(len(TAGS) + 1)]
    tables = {role: defaultdict(lambda: [0] * len(TAGS)) for role in WEIGHTS}
    for tokens, tags in rows:
        previous = len(TAGS)
        for terms, tag in zip(features(tokens), tags, strict=True):
            counts[tag] += 1
            transitions[previous][tag] += 1
            previous = tag
            for role, term in terms:
                tables[role][term][tag] += 1
    return {
        "version": 1, "tags": counts, "transitions": transitions,
        "features": {role: {term: counts for term, counts in table.items() if sum(counts) >= 5}
                     for role, table in tables.items()},
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("tokens", nargs="+")
    args = cli.parse_args()
    print(json.dumps(EntityNER.load(args.model).entities(args.tokens), ensure_ascii=False))


if __name__ == "__main__":
    main()
