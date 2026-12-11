"""Stage public entity, spelling, and place references for the roll reader."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


HF = "https://huggingface.co"
AKSHARANTAR = f"{HF}/datasets/ai4bharat/Aksharantar/resolve/e418c1fc928d9f5393af33268472cf20c1891be8"
BODHAN = f"{HF}/api/models/bodhan-ai/indic-ocr"
COBUILD = {
    "indim": f"{HF}/CobuildX-AI/InDIM-small/resolve/2f5e5fa5d32694a359bbb1199a877a35c23c5bbf",
    "pii": f"{HF}/CobuildX-AI/cbx-indim-pii-extractor-32M/resolve/b7b6ec7826613ec21f8eb760d830ea3bfae771ec",
}


def catalog():
    ner = f"{HF}/api/datasets/ai4bharat/naamapadam/parquet"
    return {
        "datasets": {
            **{f"naamapadam-{lang}-{split}-{shard}.parquet": f"{ner}/{lang}/{split}/{shard}.parquet"
               for lang in ("hi", "gu")
               for split in ("train", "validation", "test")
               for shard in range(2 if lang == "hi" and split == "train" else 1)},
            "aksharantar-guj.zip": f"{AKSHARANTAR}/guj.zip",
            "aksharantar-hin.zip": f"{AKSHARANTAR}/hin.zip",
            "bhasha-abhijnaanam.zip": f"{HF}/datasets/ai4bharat/Bhasha-Abhijnaanam/resolve/main/bhasha-abhijnaanam.zip",
            "geonames-IN.zip": "https://download.geonames.org/export/dump/IN.zip",
            "geonames-admin1.txt": "https://download.geonames.org/export/dump/admin1CodesASCII.txt",
        },
        "benchmarks": {
            **{f"indim-{local}": f"{COBUILD['indim']}/{remote}" for local, remote in {
                "model_int8.onnx": "onnx/model_int8.onnx", "tokenizer.json": "tokenizer.json", "README.md": "README.md",
            }.items()},
            **{f"pii-{local}": f"{COBUILD['pii']}/{remote}" for local, remote in {
                "model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json",
                "config.json": "config.json", "pii_config.json": "pii_config.json", "README.md": "README.md",
            }.items()},
            "indicner-metadata.json": f"{HF}/api/models/ai4bharat/IndicNER",
            "bodhan-metadata.json": BODHAN,
        },
    }


def _check(path, name):
    """Reject interrupted downloads and HTML responses saved as datasets."""
    if path.stat().st_size == 0:
        raise ValueError("empty source")
    with path.open("rb") as stream:
        magic = stream.read(4)
        if name.endswith(".zip") and magic != b"PK\x03\x04":
            raise ValueError("source is not a ZIP archive")
        if name.endswith(".parquet"):
            stream.seek(-4, 2)
            if magic != b"PAR1" or stream.read(4) != b"PAR1":
                raise ValueError("source is not a complete Parquet file")
        if name.endswith(".json"):
            stream.seek(0)
            json.load(stream)


def _fetch(output, item):
    name, url = item
    path = output / name
    etag = None
    try:
        if not path.exists():
            with NamedTemporaryFile(dir=output, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    request = Request(url, headers={"User-Agent": "unroll-dataset-preparation/1.0"})
                    with urlopen(request, timeout=75) as response:
                        etag = response.headers.get("ETag")
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                    stream.close()
                    _check(temp, name)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
        _check(path, name)
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        print(f"{name}: {path.stat().st_size:,} bytes", flush=True)
        return name, {"url": url, "bytes": path.stat().st_size, "sha256": digest, "etag": etag}
    except (OSError, ValueError) as error:
        print(f"{name}: {error}", flush=True)
        return name, {"url": url, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=catalog(), default="datasets")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        local = dict(pool.map(lambda item: _fetch(args.out, item), catalog()[args.group].items()))
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "sources": local}
    (args.out / f"{args.group}-manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any("error" in row for row in local.values()):
        parser.exit(1, "Some sources need a retry or another route\n")


if __name__ == "__main__":
    main()
