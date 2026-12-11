"""Resolve, download, and SHA-256 verify `unroll` model packs from HuggingFace."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

DEFAULT_HF_REPO = "amitportal/india-erolls-unroll"
HF_BASE_URL = "https://huggingface.co/{repo}/resolve/main/{path}"
MANIFEST_PATH = Path(__file__).with_name("models_manifest.json")

GROUPS = {
    "covers": ("visual/unroll_eng_cover_v1", "visual/unroll_hin_cover_v1", "visual/unroll_guj_cover_v1"),
    "electors": ("visual/unroll_eng_ctc_v1", "visual/unroll_eng_base_v1", "visual/unroll_eng_cover_v1"),
    "indic_extra": (
        "visual/unroll_tam_v1",
        "visual/unroll_mal_v1",
        "visual/unroll_tel_v1",
        "visual/unroll_pan_v1",
        "visual/unroll_ben_v1",
        "visual/unroll_ori_v1",
    ),
    "booth": ("booth_language",),
    "ner": ("entity_ner",),
    "assignment": ("cover_assignment",),
}


def load_manifest(path=None):
    source = Path(path) if path else MANIFEST_PATH
    if not source.is_file():
        return {"repo": DEFAULT_HF_REPO, "files": []}
    return json.loads(source.read_text(encoding="utf-8"))


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def default_cache_dir():
    override = os.environ.get("UNROLL_MODEL_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "unroll" / "models"


def _local_candidates(model_name):
    """Search explicit override, local checkout, and user cache before downloading."""
    env_dir = os.environ.get("UNROLL_MODEL_DIR")
    roots = []
    if env_dir:
        p = Path(env_dir).expanduser()
        roots.extend([p, p / "visual"])
    pkg_repo_models = Path(__file__).resolve().parents[2] / "models"
    roots.extend([pkg_repo_models, pkg_repo_models / "visual"])
    cache = default_cache_dir()
    roots.extend([cache, cache / "visual"])
    seen = set()
    for root in roots:
        cand = root / model_name
        if cand not in seen:
            seen.add(cand)
            yield cand


def _download_file(repo, remote_path, dest_path, expected_sha256=None):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and (not expected_sha256 or sha256_file(dest_path) == expected_sha256):
        return dest_path
    url = HF_BASE_URL.format(repo=repo, path=remote_path)
    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    req = Request(url, headers={"User-Agent": "india-erolls-unroll/0.2.0"})
    try:
        with urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        if expected_sha256:
            actual = sha256_file(tmp)
            if actual != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {remote_path}: expected {expected_sha256}, got {actual}"
                )
        tmp.replace(dest_path)
    finally:
        tmp.unlink(missing_ok=True)
    return dest_path


def download_group(group="all", out_dir=None, repo=None, verify=True):
    """Download a named model group (or 'all') from HuggingFace with SHA-256 checks."""
    manifest = load_manifest()
    hf_repo = repo or manifest.get("repo") or DEFAULT_HF_REPO
    target = Path(out_dir).expanduser() if out_dir else default_cache_dir()
    prefixes = None if group == "all" else GROUPS.get(group)
    if group != "all" and not prefixes:
        raise ValueError(f"Unknown model group: {group}. Choose from: all, {', '.join(GROUPS)}")
    downloaded = []
    for entry in manifest.get("files", []):
        rel = entry["path"]
        if prefixes and not any(rel == pref or rel.startswith(pref + "/") for pref in prefixes):
            continue
        dest = target / rel
        expected = entry.get("sha256") if verify else None
        _download_file(hf_repo, rel, dest, expected_sha256=expected)
        downloaded.append(str(dest))
    return downloaded


def resolve_visual_model(model_name, auto_download=True):
    """Locate a visual ONNX model directory locally, or auto-fetch it from HuggingFace."""
    direct = Path(model_name)
    if direct.is_dir() and (direct / "crnn.onnx").is_file():
        return direct
    for cand in _local_candidates(str(model_name)):
        if cand.is_dir() and (cand / "crnn.onnx").is_file():
            return cand
    if not auto_download or os.environ.get("UNROLL_OFFLINE") == "1":
        raise FileNotFoundError(
            f"Visual model '{model_name}' not found locally. Run `unroll download-models` or set UNROLL_MODEL_DIR."
        )
    manifest = load_manifest()
    hf_repo = manifest.get("repo") or DEFAULT_HF_REPO
    prefix = f"visual/{model_name}/"
    entries = [e for e in manifest.get("files", []) if e["path"].startswith(prefix)]
    if not entries:
        raise FileNotFoundError(
            f"Visual model '{model_name}' is not listed in models_manifest.json and was not found locally."
        )
    target = default_cache_dir()
    for entry in entries:
        _download_file(hf_repo, entry["path"], target / entry["path"], expected_sha256=entry.get("sha256"))
    return target / "visual" / str(model_name)


def resolve_pack_file(rel_or_path, auto_download=True):
    """Locate a booth language pack or entity NER .json.gz file, auto-fetching if listed in manifest."""
    direct = Path(rel_or_path)
    if direct.is_file():
        return direct
    cache = default_cache_dir()
    for candidate in (cache / rel_or_path, cache / "booth_language" / rel_or_path, cache / "entity_ner" / rel_or_path):
        if candidate.is_file():
            return candidate
    if not auto_download or os.environ.get("UNROLL_OFFLINE") == "1":
        raise FileNotFoundError(f"Model pack not found: {rel_or_path}")
    manifest = load_manifest()
    hf_repo = manifest.get("repo") or DEFAULT_HF_REPO
    for entry in manifest.get("files", []):
        if entry["path"] == str(rel_or_path) or Path(entry["path"]).name == str(rel_or_path):
            return _download_file(hf_repo, entry["path"], cache / entry["path"], expected_sha256=entry.get("sha256"))
    raise FileNotFoundError(f"Model pack '{rel_or_path}' not found locally or in manifest.")


def main(argv=None):
    parser = ArgumentParser(prog="unroll download-models", description=__doc__)
    parser.add_argument(
        "--group",
        choices=["all", *GROUPS.keys()],
        default="covers",
        help="Model group to download (default: covers)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Destination model root (default: ~/.cache/unroll/models)")
    parser.add_argument("--repo", default=None, help=f"HuggingFace repo override (default: {DEFAULT_HF_REPO})")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args(argv)
    paths = download_group(group=args.group, out_dir=args.out, repo=args.repo, verify=not args.no_verify)
    print(json.dumps({"group": args.group, "files_ready": len(paths), "destination": str(args.out or default_cache_dir())}, indent=2))


if __name__ == "__main__":
    main()
