"""Use scoped constituency and polling-station references as reading evidence."""

from contextlib import closing
from dataclasses import dataclass
import json
import sqlite3
import unicodedata

import numpy as np
from rapidfuzz.distance import Levenshtein

from ._primitives import ctc_loglik


ASSEMBLY_NAMESPACE = "esri:assembly:state_cons_code"


def _key(text):
    return "".join(char for char in unicodedata.normalize("NFC", text.casefold()) if char.isalnum())


def _read_db(path):
    if not path.is_file():
        raise ValueError(f"Reference database does not exist: {path}")
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


@dataclass(frozen=True)
class Assembly:
    source_id: str
    number: int
    name: str
    aliases: tuple[str, ...]

    def evidence(self):
        return {"source_id": self.source_id, "number": self.number, "name": self.name}


def _score_candidates(visual, alternatives):
    """Compare candidate print with the open visual reading on the same crop."""
    raw, _, (probabilities, charset) = visual
    if not raw or not len(probabilities):
        return {}
    index = {char: number for number, char in enumerate(charset, start=1)}
    labels = [raw, *dict.fromkeys(alternatives)]
    labels = [text for text in labels if all(char in index for char in text)]
    if not labels or labels[0] != raw:
        return {}
    codes = [[index[char] for char in text] for text in labels]
    scores = ctc_loglik(np.log(np.maximum(probabilities, 1e-12)), codes)
    return {text: float(score - scores[0]) for text, score in zip(labels, scores, strict=True)}


class AssemblyReference:
    """Read a single state from the political geography index."""

    def __init__(self, path, state):
        with _read_db(path) as db:
            metadata = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM metadata")}
            if metadata.get("kind") != "assembly":
                raise ValueError("Use an assembly index for the constituency reference")
            rows = db.execute(
                """SELECT i.value, e.name, e.aliases
                   FROM entity e JOIN identifier i ON i.entity_id = e.id
                   WHERE i.namespace = ? AND e.state_name = ? COLLATE NOCASE
                   ORDER BY i.value, e.name""",
                (ASSEMBLY_NAMESPACE, state),
            ).fetchall()
        self.state = state
        self.metadata = {
            "index": path.name, "state": state, "namespace": ASSEMBLY_NAMESPACE,
            "source_sha256": metadata.get("source_sha256"), "edition_verified": False,
        }
        self.entries = [
            Assembly(source_id, int(source_id.rsplit(":", 1)[1]), name, tuple(json.loads(aliases or "[]")))
            for source_id, name, aliases in rows
        ]
        if not self.entries:
            raise ValueError(f"No assembly constituencies in the reference for {state}")
        self.names = [
            (entry, name, _key(name), f"{entry.number}{_key(name)}")
            for entry in self.entries for name in dict.fromkeys((entry.name, *entry.aliases))
        ]
        self.metadata["constituency_count"] = len({entry.source_id for entry in self.entries})

    def compare(self, reading, visual):
        value = reading["value"]
        if value:
            number, name = value["number"], _key(value["name"])
            exact = {entry for entry, _, key, _ in self.names if number == entry.number and name == key}
            if len(exact) == 1:
                return {"status": "agreement", "candidate": next(iter(exact)).evidence()}
            if exact:
                return {"status": "ambiguous"}
        if not reading["raw"]:
            return {"status": "no_visual_reading"}

        observed = _key(reading["raw"])
        limit = 1 if len(observed) < 9 else 2
        nearby = [
            (entry, name) for entry, name, _, joined in self.names
            if Levenshtein.distance(observed, joined, score_cutoff=limit) <= limit
        ]
        if not nearby:
            return {"status": "no_match"}
        if visual is None or len(nearby) > 12:
            return {"status": "ambiguous"}

        # The print normally uses capitals and a hyphen in this profile.
        variants = [(f"{entry.number}-{name.upper()}", entry) for entry, name in nearby]
        scores = _score_candidates(visual(), (text for text, _ in variants))
        by_entry = {}
        for text, entry in variants:
            if text in scores:
                by_entry[entry] = max(by_entry.get(entry, -np.inf), scores[text])
        ranked = sorted(by_entry, key=by_entry.get, reverse=True)
        if not ranked or by_entry[ranked[0]] < -4.0:
            return {"status": "unsupported_by_visual_reader"}
        if len(ranked) > 1 and by_entry[ranked[0]] - by_entry[ranked[1]] < 2.0:
            return {"status": "ambiguous"}
        best = ranked[0]
        return {
            "status": "visual_candidate", "candidate": best.evidence(),
            "ctc_log_likelihood_delta": round(by_entry[best], 4),
        }


class PollingReference:
    """Check part IDs in the ECI lookup roster."""

    def __init__(self, path, state, publication):
        self.path = path
        self.publication = publication
        self.state = _key(state)
        self.cache = {}
        with _read_db(path) as db:
            # The index uses normalized state names with spaces.
            states = db.execute(
                "SELECT DISTINCT state_key FROM station WHERE source = 'eci' AND publication_id = ?",
                (publication,),
            ).fetchall()
        self.states = tuple(row[0] for row in states if _key(row[0]) == self.state)
        self.metadata = {
            "index": path.name, "source": "eci", "state": state, "publication_id": publication,
            "publication_available": bool(self.states), "usage": "part_lookup_only",
        }

    def lookup(self, assembly, part):
        if not self.states:
            return {"status": "publication_unavailable"}
        if assembly is None or assembly["status"] != "agreement" or part["status"] != "read":
            return {"status": "header_unresolved"}
        number = assembly["candidate"]["number"]
        key = (number, part["value"])
        if key not in self.cache:
            self.cache[key] = self._lookup(*key)
        return self.cache[key]

    def _lookup(self, number, part):
        with _read_db(self.path) as db:
            rows = db.execute(
                """SELECT source_ref, state_key, booth_id
                   FROM station
                   WHERE source = 'eci' AND publication_id = ? AND ac_no = ?
                   AND booth_id = ?
                   ORDER BY source_ref""",
                (self.publication, number, str(part)),
            ).fetchall()
        matches = [
            {"source_ref": source_ref, "part_no": booth_id}
            for source_ref, state, booth_id in rows if state in self.states
        ]
        if not matches:
            return {"status": "no_match"}
        return {"status": "lookup_only", "lookup_records": matches}
