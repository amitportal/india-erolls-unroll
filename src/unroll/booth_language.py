"""Open-vocabulary language evidence for polling-station fields."""

from collections import Counter
from functools import lru_cache
import gzip
import json
from math import log
import re
import unicodedata


ROLE = "polling_station_text"
MODEL_VERSION = 1
_TOKENS = {
    "Latn": re.compile(r"[a-z]+|[0-9]+|[-,./()]"),
    "Deva": re.compile(r"[a-z]+|[\u0900-\u0963\u0971-\u097f]+|\d+|[-,./()।॥]"),
}
_OTHER = "<word>"


def tokens(text, script="Latn"):
    text = unicodedata.normalize("NFC", text).casefold()
    if script == "Deva":
        text = text.replace("\u200c", "").replace("\u200d", "")
    return ["0" if token[0].isdecimal() else token for token in _TOKENS[script].findall(text)]


def _is_word(token):
    return token[0].isalpha()


def _character_events(word):
    padded = "^" + word + "$"
    for end in range(2, len(padded) + 1):
        yield padded[max(0, end - 3):end]


def train_patterns(names, script="Latn"):
    """Fit character segments and token transitions from unique token sequences."""
    unique = set(tuple(tokens(name, script)) for name in names)
    unique.discard(())
    word_counts = Counter(token for seq in unique for token in seq if _is_word(token))
    frequent = (word for word, count in word_counts.items() if count >= 15)
    vocabulary = sorted(sorted(frequent, key=lambda word: (-word_counts[word], word))[:400])
    known = set(vocabulary)
    transitions = Counter()
    for seq in unique:
        seq = ["^", *[token if token in known or not _is_word(token) else _OTHER for token in seq], "$"]
        transitions.update(zip(seq, seq[1:]))
    character_counts = [Counter(), Counter(), Counter()]
    for word, count in word_counts.items():
        for event in _character_events(word):
            for n in range(1, len(event) + 1):
                character_counts[n - 1][event[-n:]] += count
    return {
        "vocabulary": vocabulary,
        "characters": {segment: count for order in character_counts for segment, count in order.items() if count >= 3},
        "tokens": [[previous, current, count]
                   for (previous, current), count in sorted(transitions.items()) if count >= 3],
        "distinct_patterns": len(unique),
    }


class BoothLanguage:
    """Score new spellings and combinations without a full-name table."""

    def __init__(self, pack):
        if pack.get("version") != MODEL_VERSION or pack.get("role") != ROLE:
            raise ValueError("Unsupported polling-station language model")
        self.metadata = pack["metadata"]
        self.script = self.metadata.get("script", "Latn")
        if self.script not in _TOKENS:
            raise ValueError(f"Unsupported script for booth language model: {self.script}")
        self.words = set(pack["vocabulary"])
        self.chars = pack["characters"]
        self.pairs = {(a, b): count for a, b, count in pack["tokens"]}
        self.history = Counter()
        self.unigrams = Counter()
        for (a, b), count in self.pairs.items():
            self.history[a] += count
            self.unigrams[b] += count
        self.token_total = self.unigrams.total()
        self.char_history = Counter()
        for key, count in self.chars.items():
            self.char_history[key[:-1]] += count
        self.character_alphabet_size = 28 if self.script == "Latn" else 1 + sum(len(key) == 1 for key in self.chars)
        self.word_score = lru_cache(maxsize=2048)(self._word_score)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return cls(json.load(stream))

    def _word_score(self, word):
        result = 0.0
        for event in _character_events(word):
            probability = (self.chars.get(event[-1], 0) + 1) / (
                self.char_history[""] + self.character_alphabet_size
            )
            for n in range(2, len(event) + 1):
                event_n = event[-n:]
                probability = (self.chars.get(event_n, 0) + 5 * probability) / (self.char_history[event_n[:-1]] + 5)
            result += log(probability)
        return result, len(word) + 1

    def score(self, text, reference_length, reference_tokens):
        seq = tokens(text, self.script)
        words = [self.word_score(word) for word in seq if _is_word(word)]
        if not words:
            return -30.0
        char_mean = sum(value for value, _ in words) / sum(length for _, length in words)
        seq = ["^", *[token if token in self.words or not _is_word(token) else _OTHER for token in seq], "$"]
        grammar = 0.0
        for previous, current in zip(seq, seq[1:]):
            chance = (self.unigrams[current] + 1) / (self.token_total + len(self.unigrams) + 1)
            conditional = (self.pairs.get((previous, current), 0) + 8 * chance) / (self.history[previous] + 8)
            grammar += log(conditional)
        return 0.6 * char_mean * reference_length + 0.4 * grammar / (len(seq) - 1) * reference_tokens
