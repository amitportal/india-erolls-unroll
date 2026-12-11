"""Policy-compliant ECI electoral roll downloader and Harvard Dataverse restorer.

Supports:
- `list-parts`: Query the ECI public part-list API (encrypted JSON envelope, no CAPTCHA).
- `direct`: Download public EROLLGEN PDFs directly from fixed ECI portal paths (no CAPTCHA).
- `interactive`: Human-in-the-loop download for CAPTCHA-gated historical rolls (saves the
  challenge image locally and prompts the human operator to enter the code; no automated
  CAPTCHA solving or bypass is included).
- `restore-dataverse`: Download and SHA-256 verify archived electoral roll datasets from
  Harvard Dataverse by persistent DOI.
"""

from argparse import ArgumentParser
import base64
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urljoin, urlsplit

import requests

from . import eci_api as eci

DATAVERSE_SERVER = "https://dataverse.harvard.edu"

STATE_DEFAULT_LANG = {
    "S01": "TEL",
    "S03": "ASM",
    "S04": "HIN",
    "S06": "GUJ",
    "S07": "HIN",
    "S08": "HIN",
    "S10": "KAN",
    "S11": "MAL",
    "S12": "HIN",
    "S13": "MAR",
    "S18": "ORI",
    "S19": "PAN",
    "S20": "HIN",
    "S22": "TAM",
    "S24": "HIN",
    "S25": "BEN",
    "S26": "HIN",
    "S27": "HIN",
    "S28": "HIN",
    "S29": "TEL",
    "U05": "HIN",
}


def default_lang_for_state(state):
    """Return the typical ECI roll language code for a state code."""
    return STATE_DEFAULT_LANG.get(str(state).upper(), "ENG")


def parse_part_spec(spec):
    """Parse a comma/range part specification such as '1-5,8,10-12' into sorted ints."""
    parts = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            start, end = int(lo), int(hi)
            if start < 1 or end < start:
                raise ValueError(f"Invalid part range: {chunk}")
            parts.extend(range(start, end + 1))
        else:
            val = int(chunk)
            if val < 1:
                raise ValueError(f"Invalid part number: {chunk}")
            parts.append(val)
    if not parts:
        raise ValueError("Supply at least one part number")
    return sorted(set(parts))


def _session():
    session = requests.Session()
    session.headers.update(eci.HEADERS)
    return session


def cmd_list_parts(args):
    url, body = eci.part_list_request(args.roll, args.ac, state=args.state)
    with _session() as session:
        resp = session.post(url, json=body, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_direct(args):
    parts = parse_part_spec(args.parts)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    with _session() as session:
        for part in parts:
            name = eci.roll_pdf_name(args.roll, args.state, args.ac, part, lang=args.lang)
            dest = args.out / name
            if dest.is_file() and not args.overwrite:
                digest = file_digest(dest.open("rb"), "sha256").hexdigest()
                results.append({"part": part, "file": name, "status": "skipped_existing", "sha256": digest})
                continue
            url = eci.roll_pdf_url(args.roll, args.state, args.ac, part, lang=args.lang)
            resp = session.get(url, timeout=(15, 90))
            if resp.status_code != 200:
                results.append({"part": part, "file": name, "status": f"http_{resp.status_code}"})
            elif not eci.is_pdf(resp.content):
                results.append({"part": part, "file": name, "status": "invalid_pdf"})
            else:
                dest.write_bytes(resp.content)
                digest = sha256(resp.content).hexdigest()
                results.append({"part": part, "file": name, "status": "downloaded", "bytes": len(resp.content), "sha256": digest})
            if args.delay > 0:
                time.sleep(args.delay)
    print(json.dumps({"roll": args.roll, "state": args.state, "ac": args.ac, "results": results}, indent=2))


def cmd_interactive(args, input_fn=input):
    """Download CAPTCHA-gated historical rolls with explicit human CAPTCHA entry."""
    default_pub = f"{args.state}-2024-GEN-FIR"
    publication = args.publication
    if not publication:
        entered = input_fn(f"Enter ECI publication ID [{default_pub}]: ").strip()
        publication = entered or default_pub

    parts_spec = args.parts
    if not parts_spec:
        entered = input_fn("Enter part numbers/ranges (e.g. 1-5) [1]: ").strip()
        parts_spec = entered or "1"

    parts = parse_part_spec(parts_spec)
    lang = args.lang or default_lang_for_state(args.state)
    args.out.mkdir(parents=True, exist_ok=True)
    with _session() as session:
        challenge = session.get(eci.captcha_url(), headers={"appName": "VSP"}, timeout=30)
        challenge.raise_for_status()
        cid, jpg_bytes = eci.captcha_decode(challenge.json()["data"])
        captcha_path = args.out / f"eci_captcha_{cid[:8]}.jpg"
        captcha_path.write_bytes(jpg_bytes)
        answer = input_fn(f"Open {captcha_path.resolve()} and enter the CAPTCHA text shown: ").strip()
        if not answer:
            raise ValueError("Empty CAPTCHA input; aborting.")
        url, body = eci.roll_generate_request(
            publication, args.state, args.ac, args.district, parts, answer, cid, lang=lang
        )
        gen = session.post(url, json=body, timeout=120)
        gen.raise_for_status()
        gen_payload = gen.json()
        file_ids = gen_payload.get("payload") or []
        if not file_ids:
            detail = gen_payload.get("message") or gen_payload.get("statusDesc") or "no files returned"
            raise RuntimeError(f"ECI generate request returned no files ({detail}). Check CAPTCHA, publication, or district.")
        saved = []
        for fid in file_ids:
            resp = session.get(eci.file_url(fid), headers={"CurrentRole": "citizen"}, timeout=(15, 90))
            resp.raise_for_status()
            data = resp.json()
            raw_pdf = base64.b64decode(data.get("payload") or data.get("file") or "")
            if not eci.is_pdf(raw_pdf):
                continue
            ref = data.get("refId") or f"{fid}.pdf"
            name = ref if ref.endswith(".pdf") else f"{ref}.pdf"
            dest = args.out / Path(name).name
            dest.write_bytes(raw_pdf)
            saved.append({"file": dest.name, "bytes": len(raw_pdf), "sha256": sha256(raw_pdf).hexdigest()})
            if args.delay > 0:
                time.sleep(args.delay)
    print(json.dumps({"publication": publication, "lang": lang, "out": str(args.out), "saved": saved}, indent=2))


def cmd_restore_dataverse(args):
    """Download files (and optionally extract verified TARs) from a public Harvard Dataverse DOI."""
    args.out.mkdir(parents=True, exist_ok=True)
    headers = {"X-Dataverse-key": args.api_token} if args.api_token else {}
    with requests.Session() as session:
        meta = session.get(
            f"{DATAVERSE_SERVER}/api/datasets/:persistentId/",
            params={"persistentId": args.doi},
            headers=headers,
            timeout=30,
        )
        meta.raise_for_status()
        files = meta.json()["data"]["latestVersion"]["files"]
        restored = []
        for item in files:
            df = item["dataFile"]
            fid = df["id"]
            fname = Path(df["filename"]).name
            dest = args.out / fname
            expected_sha = None
            ck = df.get("checksum") or {}
            if ck.get("type", "").upper() == "SHA-256":
                expected_sha = ck.get("value", "").lower()
            if not dest.is_file() or (expected_sha and file_digest(dest.open("rb"), "sha256").hexdigest() != expected_sha):
                dl = session.get(
                    f"{DATAVERSE_SERVER}/api/access/datafile/{fid}",
                    headers=headers,
                    stream=True,
                    allow_redirects=False,
                    timeout=(30, 300),
                )
                if dl.is_redirect:
                    loc = urljoin(DATAVERSE_SERVER, dl.headers["Location"])
                    dl.close()
                    if urlsplit(loc).scheme != "https":
                        raise ValueError("Refusing insecure redirect from Dataverse")
                    dl = requests.get(loc, stream=True, timeout=(30, 300))
                dl.raise_for_status()
                hasher = sha256()
                with NamedTemporaryFile(dir=args.out, suffix=".part", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                    try:
                        for block in dl.iter_content(4 * 1024 * 1024):
                            tmp.write(block)
                            hasher.update(block)
                        if expected_sha and hasher.hexdigest() != expected_sha:
                            raise ValueError(f"Checksum mismatch for {fname}")
                        tmp_path.replace(dest)
                    finally:
                        tmp_path.unlink(missing_ok=True)
            extracted = 0
            if args.extract_tar and dest.suffix == ".tar":
                with tarfile.open(dest, "r") as tar:
                    for member in tar.getmembers():
                        if not member.isfile():
                            continue
                        safe_name = Path(member.name).name
                        if safe_name.endswith(".pdf"):
                            target = args.out / safe_name
                            if not target.exists():
                                target.write_bytes(tar.extractfile(member).read())
                                extracted += 1
            restored.append({"file": fname, "file_id": fid, "extracted_pdfs": extracted})
    print(json.dumps({"doi": args.doi, "out": str(args.out), "files": restored}, indent=2))


def build_parser(prog="unroll fetch-rolls"):
    parser = ArgumentParser(prog=prog, description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    lp = sub.add_parser("list-parts", help="Query ECI part list for an AC (no CAPTCHA)")
    lp.add_argument("--state", required=True, help="ECI state code, e.g. S24, S06, U05")
    lp.add_argument("--ac", type=int, required=True, help="Assembly Constituency number")
    lp.add_argument("--roll", choices=sorted(eci.EROLL.keys()), default="2026-sir-draft")

    dr = sub.add_parser("direct", help="Download public non-CAPTCHA ECI roll PDFs")
    dr.add_argument("--state", required=True, help="ECI state code, e.g. S24")
    dr.add_argument("--ac", type=int, required=True)
    dr.add_argument("--roll", choices=sorted(eci.EROLL.keys()), default="2026-sir-draft")
    dr.add_argument("--lang", default="HIN", help="ECI language code, e.g. HIN, ENG, GUJ")
    dr.add_argument("--parts", required=True, help="Part numbers/ranges, e.g. 1-5,10")
    dr.add_argument("--out", type=Path, default=Path("./rolls"), help="Output directory (default: ./rolls)")
    dr.add_argument("--delay", type=float, default=0.5, help="Polite delay between requests (seconds)")
    dr.add_argument("--overwrite", action="store_true")

    ia = sub.add_parser("interactive", help="Human-in-the-loop download for CAPTCHA-gated historical rolls")
    ia.add_argument("--state", required=True, help="ECI state code, e.g. S06")
    ia.add_argument("--ac", type=int, required=True, help="Assembly Constituency number")
    ia.add_argument("--district", required=True, help="ECI districtCd string, e.g. S0602")
    ia.add_argument("--publication", default=None, help="ECI publishedRollId (prompted if omitted, e.g. S06-2024-GEN-FIR)")
    ia.add_argument("--lang", default=None, help="ECI language code (auto-selected from --state if omitted, e.g. GUJ)")
    ia.add_argument("--parts", default=None, help="Part numbers/ranges (prompted if omitted, e.g. 1-5)")
    ia.add_argument("--out", type=Path, default=Path("./rolls"), help="Output directory (default: ./rolls)")
    ia.add_argument("--delay", type=float, default=0.5)

    dv = sub.add_parser("restore-dataverse", help="Restore verified electoral rolls from Harvard Dataverse")
    dv.add_argument("--doi", required=True, help="Dataverse persistentId, e.g. doi:10.7910/DVN/R8MRHB")
    dv.add_argument("--out", type=Path, default=Path("./rolls"), help="Output directory (default: ./rolls)")
    dv.add_argument("--api-token", default=None, help="Optional Dataverse API token for unpublished datasets")
    dv.add_argument("--extract-tar", action="store_true", help="Extract PDFs from downloaded TAR archives")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.action == "list-parts":
            cmd_list_parts(args)
        elif args.action == "direct":
            cmd_direct(args)
        elif args.action == "interactive":
            cmd_interactive(args)
        elif args.action == "restore-dataverse":
            cmd_restore_dataverse(args)
    except (OSError, ValueError, RuntimeError, requests.RequestException) as error:
        parser.exit(1, f"unroll fetch-rolls: {error}\n")


if __name__ == "__main__":
    main()
