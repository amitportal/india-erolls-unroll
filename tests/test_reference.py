"""Exercise reference evidence without changing the printed readings."""

import json
from pathlib import Path
import sqlite3

import numpy as np

from unroll.roll_reference import AssemblyReference, PollingReference


def _build_assembly(path: Path):
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE metadata(key TEXT, value TEXT);
            CREATE TABLE entity(id INTEGER, name TEXT, aliases TEXT, state_name TEXT);
            CREATE TABLE identifier(namespace TEXT, value TEXT, entity_id INTEGER);
        """)
        db.execute("INSERT INTO metadata VALUES ('kind', ?)", (json.dumps("assembly"),))
        for i, state, number, name in [
            (1, "Maharashtra", 185, "Malabar Hill"),
            (2, "Gujarat", 185, "Malabar Hill"),
            (3, "Maharashtra", 186, "Mumbadevi"),
        ]:
            db.execute("INSERT INTO entity VALUES (?,?,?,?)", (i, name, "[]", state))
            db.execute(
                "INSERT INTO identifier VALUES ('esri:assembly:state_cons_code', ?, ?)",
                (f"{state.lower()}:{number}", i),
            )
    return path


def _printed(number, name):
    return {"value": {"number": number, "name": name}, "raw": f"{number}-{name}", "status": "read"}


def _vision(raw, ambiguous):
    charset = sorted(set(raw) | {"8"})
    n = len(charset) + 1
    probs = np.full((2 * len(raw), n), 1e-8)
    probs[1::2, 0] = 1
    for i, char in enumerate(raw):
        probs[2 * i, charset.index(char) + 1] = 1
    if ambiguous:
        probs[2, charset.index(raw[1]) + 1] = 0.52
        probs[2, charset.index("8") + 1] = 0.48
    probs /= probs.sum(axis=1, keepdims=True)
    return raw, 0.52, (probs, charset)


def test_assembly_reference_scopes_exact_and_pixel_supported_matches(tmp_path):
    matches = AssemblyReference(_build_assembly(tmp_path / "assembly.sqlite"), "Maharashtra")
    assert matches.metadata["constituency_count"] == 2
    exact = _printed(185, "MALABAR HILL")
    assert matches.compare(exact, None)["candidate"]["source_id"] == "maharashtra:185"

    raw = _printed(135, "MALABAR HILL")
    inferred = matches.compare(raw, lambda: _vision(raw["raw"], True))
    assert inferred["status"] == "visual_candidate"
    assert inferred["candidate"]["number"] == 185
    assert raw["value"]["number"] == 135

    rejected = matches.compare(raw, lambda: _vision(raw["raw"], False))
    assert rejected["status"] == "unsupported_by_visual_reader"
    assert "candidate" not in rejected


def test_station_reference_requires_same_publication_and_a_read_part(tmp_path):
    path = tmp_path / "polling-places.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE station(source TEXT, source_ref TEXT, state_key TEXT, publication_id TEXT,
                ac_no INTEGER, booth_id TEXT, raw_name TEXT, alternate_name TEXT, boundary_vintage TEXT, year INTEGER);
            INSERT INTO station VALUES
                ('eci','exact','gujarat','S06-2024-GEN-FIR',1,'10','School A, room 2',NULL,'post-2008',2024),
                ('eci','different','gujarat','S06-2026-FIR',1,'10','School B',NULL,'post-2008',2026),
                ('eci','other-state','elsewhere','S06-2024-GEN-FIR',1,'10','School C',NULL,'unknown',2024),
                ('sage','secondary','gujarat',NULL,1,'10','School D',NULL,'post-2008',2019);
        """)
    ref = PollingReference(path, "Gujarat", "S06-2024-GEN-FIR")
    assembly = {"status": "agreement", "candidate": {"number": 1}}
    part = {"status": "read", "value": 10}
    assert ref.lookup(assembly, part) == {
        "status": "lookup_only",
        "lookup_records": [{"source_ref": "exact", "part_no": "10"}],
    }
    assert ref.lookup(dict(assembly, status="visual_candidate"), part)["status"] == "header_unresolved"
    assert ref.lookup(assembly, dict(part, status="low_visual_score"))["status"] == "header_unresolved"
    assert ref.lookup(assembly, dict(part, value=11))["status"] == "no_match"
    unavailable = PollingReference(path, "Gujarat", "S06-2025-FIR")
    assert unavailable.lookup(assembly, part)["status"] == "publication_unavailable"
