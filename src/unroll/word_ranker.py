"""Field-specific choice between visible word sequences."""

from hashlib import file_digest, sha256
import json
import math
import re
import unicodedata

from .model_hub import resolve_visual_model
from .visual import ENGLISH_ALTERNATE, ENGLISH_READER
from rapidfuzz.distance import Levenshtein


RANKED_ROLES = ("name", "relative_name", "house_no", "age", "gender")
READERS = (ENGLISH_READER, ENGLISH_ALTERNATE)
PACK_VERSION = 1


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def candidate(lines):
    """Combine the line readings for one field, including any continuation."""
    return normalize(" ".join(line[0] for line in lines)), min((line[1] for line in lines), default=0.0)


def asset_hashes():
    assets = {}
    for name in READERS:
        directory = resolve_visual_model(name)
        digest = sha256()
        for filename in ("arch.json", "charset.json", "crnn.onnx", "notrim"):
            path = directory / filename
            if path.is_file():
                with path.open("rb") as stream:
                    digest.update(filename.encode("ascii"))
                    digest.update(file_digest(stream, "sha256").digest())
        assets[name] = digest.hexdigest()
    return assets


def _shape(reading):
    text, confidence = reading
    length = len(text) or 1
    return (
        confidence,
        min(1, len(text) / 50),
        min(1, len(text.split()) / 8),
        sum(char.isdigit() for char in text) / length,
        sum(char.isalpha() for char in text) / length,
        sum(char.isupper() for char in text) / length,
        bool(text),
        bool(re.fullmatch(r"[0-9]{2,3}", text)),
        bool(re.fullmatch(r"(?i)(male|female|third gender|m|f|t)", text)),
    )


def features(primary, alternate):
    return (1, *_shape(primary), *_shape(alternate),
            Levenshtein.normalized_distance(primary[0], alternate[0]))


def preference(primary, alternate, weights):
    return sum(value * weight for value, weight in zip(features(primary, alternate), weights, strict=True))


def load_pack(path):
    with path.open(encoding="utf-8") as stream:
        pack = json.load(stream)
    if pack.get("version") != PACK_VERSION or pack.get("assets") != asset_hashes():
        raise ValueError("The word ranker does not match the installed visual readers")
    roles = pack["roles"]
    if set(roles) != set(RANKED_ROLES):
        raise ValueError("The word ranker has an invalid field list")
    n_features = len(features(("", 0), ("", 0)))
    for route in roles.values():
        if route["mode"] not in {"primary", "alternate", "rank"} or len(route["weights"]) != n_features:
            raise ValueError("The word ranker has an invalid field route")
        if not all(math.isfinite(number) for number in [*route["weights"], route["threshold"]]):
            raise ValueError("The word ranker has an invalid weight or threshold")
    return roles


def choose(primary, alternate, route):
    if route["mode"] == "primary" or not alternate[0]:
        return 0
    if route["mode"] == "alternate" or not primary[0]:
        return 1
    if primary[0] == alternate[0]:
        return 0
    return int(preference(primary, alternate, route["weights"]) >= route["threshold"])
