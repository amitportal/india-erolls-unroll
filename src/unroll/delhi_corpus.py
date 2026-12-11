"""Inventory and fetch the exact English Delhi rolls represented by DIU CSVs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
from tempfile import NamedTemporaryFile

import pymupdf


ROLL = {"id": "U05-2025-FIR", "year": 2025, "gen": "EROLLGEN", "ref": "FinalRoll", "rev": 1}
NAME = re.compile(r"2025-EROLLGEN-U05-(\d+)-FinalRoll-Revision1-ENG-(\d+)-WI\.csv")
BATCH_SIZE = 24


def targets(paths_file):
    entries = {}
    for line in paths_file.read_text(encoding="utf-8-sig").splitlines():
        path = PureWindowsPath(line.strip())
        if not line.strip():
            continue
        match = NAME.fullmatch(path.name)
        if not match or path.is_absolute() or path.drive or ".." in path.parts:
            raise ValueError(f"Unexpected Delhi label path: {path.name}")
        ac, part = map(int, match.groups())
        if (ac, part) in entries:
            raise ValueError(f"Duplicate CSV for AC {ac}, part {part}")
        entries[ac, part] = {
            "ac": ac, "part": part, "label": path.as_posix(), "pdf": path.with_suffix(".pdf").name,
        }
    if not entries:
        raise ValueError("No Delhi CSV paths found")
    return [entries[key] for key in sorted(entries)]


def _atomic_write(path, data):
    with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _source_path(path):
    return path.with_suffix(".pdf.source.json")


def _inspect(data):
    if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
        raise ValueError("PDF header or trailer is invalid")
    with pymupdf.open(stream=data) as document:
        if not len(document) or document.is_repaired or document.needs_pass:
            raise ValueError("PDF is empty, repaired, or locked")
        pages = len(document)
    return {"sha256": sha256(data).hexdigest(), "bytes": len(data), "pages": pages}


def _inventory(entries, output):
    pdf_root = output / "pdfs"
    rows = []
    by_ac = defaultdict(Counter)
    for target in entries:
        path = pdf_root / target["pdf"]
        row = {**target, "roll_id": ROLL["id"], "status": "missing"}
        if path.is_file():
            try:
                source = _source_path(path)
                metadata = json.loads(source.read_text()) if source.is_file() else {}
                if metadata.get("bytes") != path.stat().st_size or "pages" not in metadata:
                    metadata = {**metadata, **_inspect(path.read_bytes())}
                row.update(status="pdf_present", **{
                    key: metadata[key] for key in ("sha256", "pages", "bytes")
                })
            except (OSError, ValueError, KeyError, RuntimeError):
                row["status"] = "invalid_pdf"
        by_ac[row["ac"]][row["status"]] += 1
        rows.append(row)
    summary = {
        "roll_id": ROLL["id"],
        "labels": len(rows),
        "constituencies": len(by_ac),
        "status": dict(Counter(row["status"] for row in rows)),
        "by_constituency": by_ac,
    }
    _atomic_write(output / "manifest.jsonl", "".join(json.dumps(row) + "\n" for row in rows).encode())
    _atomic_write(output / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    return rows, summary


def _fetch(output, rows, input_fn=input):
    import base64
    import requests

    from . import eci_api as eci

    pdf_root = output / "pdfs"
    pdf_root.mkdir(exist_ok=True)
    by_ac = defaultdict(list)
    for row in rows:
        by_ac[row["ac"]].append(row)
    with requests.Session() as session:
        session.headers.update(eci.HEADERS)
        for ac, entries in by_ac.items():
            url, body = eci.part_list_request(ROLL, ac, state="U05")
            resp = session.post(url, json=body, timeout=30)
            resp.raise_for_status()
            catalog = resp.json().get("payload") or []
            districts = {row.get("districtCd") for row in catalog if row.get("districtCd")}
            if len(districts) != 1:
                print(f"AC {ac}: district could not be verified", flush=True)
                continue
            district = districts.pop()
            for first in range(0, len(entries), BATCH_SIZE):
                batch = entries[first:first + BATCH_SIZE]
                expected = {row["pdf"] for row in batch}
                challenge = session.get(eci.captcha_url(), headers={"appName": "VSP"}, timeout=30)
                challenge.raise_for_status()
                cid, jpg_bytes = eci.captcha_decode(challenge.json()["data"])
                captcha_path = output / f"eci_captcha_ac{ac}_{cid[:8]}.jpg"
                captcha_path.write_bytes(jpg_bytes)
                answer = input_fn(f"AC {ac}: open {captcha_path} and enter CAPTCHA text: ").strip()
                if not answer:
                    print(f"AC {ac}: empty CAPTCHA input; skipping batch", flush=True)
                    continue
                gen_url, gen_body = eci.roll_generate_request(
                    ROLL["id"], "U05", ac, district, [row["part"] for row in batch], answer, cid, lang="ENG"
                )
                gen = session.post(gen_url, json=gen_body, timeout=120)
                gen.raise_for_status()
                ids = gen.json().get("payload") or []
                saved = 0
                for file_id in ids:
                    fresp = session.get(eci.file_url(file_id), headers={"CurrentRole": "citizen"}, timeout=(15, 90))
                    if fresp.status_code != 200:
                        print(f"AC {ac}: file retrieval failed (HTTP {fresp.status_code})", flush=True)
                        continue
                    payload = fresp.json()
                    name = payload.get("fileName") or payload.get("name") or ""
                    raw = base64.b64decode(payload.get("payload") or payload.get("file") or "")
                    if not raw or name not in expected:
                        print(f"AC {ac}: response rejected (unexpected filename or empty payload)", flush=True)
                        continue
                    path = pdf_root / name
                    try:
                        meta = _inspect(raw)
                    except (ValueError, RuntimeError):
                        print(f"AC {ac}: invalid PDF for {name}", flush=True)
                        continue
                    if path.exists() and sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                        print(f"AC {ac}: SHA-256 conflict for {name}", flush=True)
                        continue
                    if not path.exists():
                        _atomic_write(path, raw)
                    meta.update(roll_id=ROLL["id"], filename=name, retrieved_at=datetime.now(timezone.utc).isoformat())
                    _atomic_write(_source_path(path), (json.dumps(meta, indent=2) + "\n").encode())
                    expected.remove(name)
                    saved += 1
                print(f"AC {ac}: verified {saved}/{len(batch)} requested PDFs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_paths", type=Path, help="one DIU CSV path per line, relative to the collection root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ac", type=int, action="append", help="limit fetching to these ACs")
    fetch = parser.add_mutually_exclusive_group()
    fetch.add_argument("--fetch", type=int, default=0, metavar="N", help="fetch up to N missing PDFs")
    fetch.add_argument("--all", action="store_true", help="fetch every missing PDF in the selected scope")
    args = parser.parse_args()
    if args.fetch < 0:
        parser.error("--fetch must be non-negative")
    try:
        entries = targets(args.csv_paths)
        args.out.mkdir(parents=True, exist_ok=True)
        rows, summary = _inventory(entries, args.out)
        print(f"Inventory {summary['labels']} labels across {summary['constituencies']} ACs. "
              f"PDFs present {summary['status'].get('pdf_present', 0)}.", flush=True)
        if args.all or args.fetch:
            missing = [row for row in rows if row["status"] == "missing" and (not args.ac or row["ac"] in args.ac)]
            try:
                _fetch(args.out, missing if args.all else missing[:args.fetch])
            finally:
                _, summary = _inventory(entries, args.out)
                print(f"PDFs present {summary['status'].get('pdf_present', 0)} of {summary['labels']}.", flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"unroll Delhi corpus: {error}\n")


if __name__ == "__main__":
    main()
