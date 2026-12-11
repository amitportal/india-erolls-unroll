"""Fit a state-level booth language pack from existing station observations."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from .booth_language import MODEL_VERSION, ROLE, tokens, train_patterns
from .booth_tables import website_names
from .roll_reference import _read_db


def _normalized_name(raw_name, prefix):
    if prefix:
        raw_name = re.sub(rf"^\s*{re.escape(prefix)}\s*[-.:)]\s*", "", raw_name, count=1)
    return " ".join(unicodedata.normalize("NFC", raw_name).split())


def _latin_name(raw_name, prefix):
    name = _normalized_name(raw_name, prefix)
    letters = [char for char in name if char.isalpha()]
    if len(letters) < 3 or sum(char.isascii() for char in letters) < 0.98 * len(letters):
        return None
    return name


def historical_2017_names(path, state):
    """Read the state and station-name columns in the 2017 ECI extract."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"State", "PSName"} <= set(rows.fieldnames or []):
            raise ValueError(f"Expected State and PSName columns in {path}")
        for row in rows:
            source_state = " ".join((row["State"] or "").casefold().split())
            if source_state == "nct of delhi":
                source_state = "delhi"
            if source_state == state:
                yield row["PSName"] or ""


def _devanagari_name(raw_name, prefix):
    name = _normalized_name(raw_name, prefix)
    if sum("\u0900" <= char <= "\u097f" and char.isalpha() for char in name) >= 3:
        return name
    return None


def _up_names(path, constituencies=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"Polling_Station_Name", "AC_Number"} if constituencies else {"Polling_Station_Name"}
        if not required <= set(rows.fieldnames or []):
            raise ValueError(f"Expected {', '.join(sorted(required))} in {path}")
        for row in rows:
            if not constituencies or int(row["AC_Number"]) in constituencies:
                yield row["Polling_Station_Name"] or ""


def build(path, state, sources, website_manifest=None, historical_2017_csv=None,
          *, script="Latn", up_2023_csv=None, holdout_up_ac=()):
    if "eci" in sources:
        raise ValueError("The ECI part lookup roster has no verified historical booth names")
    if up_2023_csv and (state != "uttar pradesh" or script != "Deva"):
        raise ValueError("Use the UP 2023 roll index with Uttar Pradesh and Deva")
    if holdout_up_ac and not up_2023_csv:
        raise ValueError("Use --up-2023-csv with held-out UP constituencies")
    accept_name = {"Latn": _latin_name, "Deva": _devanagari_name}[script]
    observations = Counter()
    accepted = Counter()
    names = set()

    def add(raw, prefix, key):
        observations[key] += 1
        name = accept_name(raw, prefix)
        if name:
            names.add(name.lower())
            accepted[key] += 1

    with _read_db(path) as db:
        for source in sources:
            rows = db.execute(
                """SELECT raw_name, name_prefix, year FROM station
                   WHERE source = ? AND state_key = ? AND raw_name IS NOT NULL""",
                (source, state),
            )
            for raw_name, prefix, year in rows:
                key = f"{source}:{year if year is not None else 'undated'}"
                add(raw_name, prefix, key)
    local_sources = []
    for csv_path, label, source, year, read_names in (
        (historical_2017_csv, "historical_eci_extract:2017", "IndianPollingStations", 2017,
         lambda file: historical_2017_names(file, state)),
        (up_2023_csv, "up_roll_index:2023", "Uttar Pradesh roll index", 2023, _up_names),
    ):
        if csv_path is None:
            continue
        for raw in read_names(csv_path):
            add(raw, None, label)
        with csv_path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        local_sources.append({
            "file": csv_path.name, "source": source, "year": year,
            "sha256": digest, "observations": observations[label],
        })
    pages = []
    if website_manifest is not None:
        for provenance, rows in website_names(website_manifest, state):
            pages.append(provenance)
            provider = urlsplit(provenance["url"]).hostname
            key = f"{provider}:{provenance['year'] or 'undated'}"
            for raw in rows:
                add(raw, None, key)
    split = {}
    if holdout_up_ac:
        held_out = {tuple(tokens(name, script)) for raw in _up_names(up_2023_csv, set(holdout_up_ac))
                    if (name := _devanagari_name(raw, None))}
        if not held_out:
            raise ValueError("No Devanagari station names found in the held-out UP constituencies")
        names = {name for name in names if tuple(tokens(name, script)) not in held_out}
        split = {"holdout_up_ac": sorted(set(holdout_up_ac)), "holdout_patterns": len(held_out)}
    model = train_patterns(names, script)
    if model["distinct_patterns"] < 100:
        raise ValueError(f"Fewer than 100 station patterns in {script} for {state}")
    return {
        "version": MODEL_VERSION, "role": ROLE,
        "metadata": {
            "state": state, "script": script, "source_index": path.name,
            "observations": observations, ("latin_observations" if script == "Latn" else "script_observations"): accepted,
            "distinct_patterns": model.pop("distinct_patterns"), "website_pages": pages, "local_sources": local_sources,
            **split,
        },
        **model,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station-index", type=Path, required=True)
    parser.add_argument("--state", required=True, help="state key in the polling-place index")
    parser.add_argument("--source", action="append", choices=("sage", "metadata", "form20"))
    parser.add_argument("--website-manifest", type=Path, help="saved constituency HTML and PDF tables with state and URL")
    parser.add_argument("--historical-2017-csv", type=Path, help="IndianPollingStations 2017 out.csv")
    parser.add_argument("--script", choices=("Latn", "Deva"), default="Latn")
    parser.add_argument("--up-2023-csv", type=Path, help="UP 2023 roll index for the Devanagari pack")
    parser.add_argument("--holdout-up-ac", type=int, nargs="+", default=(), help="exclude name patterns from these UP constituencies")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pack = build(args.station_index, args.state.casefold().strip(),
                 args.source or ["sage", "metadata"], args.website_manifest, args.historical_2017_csv,
                 script=args.script, up_2023_csv=args.up_2023_csv, holdout_up_ac=args.holdout_up_ac)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream, gzip.GzipFile(fileobj=stream, filename="", mtime=0, mode="wb") as compressed:
        compressed.write(json.dumps(pack, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    print(json.dumps(pack["metadata"]))


if __name__ == "__main__":
    main()
