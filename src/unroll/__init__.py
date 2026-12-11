"""unroll — Native-structure elastic lattice parser for Indian ECI Electoral Rolls."""

from pathlib import Path

from .cover import CoverReader, check_identity, cover_grid, locate_cover
from .document import open_pages
from .model_hub import DEFAULT_HF_REPO, download_group, resolve_pack_file, resolve_visual_model

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "DEFAULT_HF_REPO",
    "CoverReader",
    "check_identity",
    "cover_grid",
    "download_group",
    "locate_cover",
    "open_pages",
    "parse_cover",
    "resolve_pack_file",
    "resolve_visual_model",
]


def parse_cover(
    path,
    *,
    language="auto",
    metadata=None,
    booth_model=None,
    entity_model=None,
    profile_dir=None,
    layout_only=False,
):
    """Parse Page 1 (cover) of an ECI electoral roll PDF or standalone cover image.

    Args:
        path: Path to a PDF or image file (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.webp`, `.bmp`).
        language: `"auto"`, `"en"`, `"hi"`, or `"gu"` (or custom language code under `profile_dir`).
        metadata: Optional dict with expected keys such as `ac`, `pc`, `part`, `state`, `publication`.
        booth_model: Optional path or HuggingFace pack name for state polling-station language reranking.
        entity_model: Optional path or HuggingFace pack name for native BIO entity tagging.
        profile_dir: Optional custom profile directory containing `<lang>/profile.json` and literal PNGs.
        layout_only: If True, stop after elastic grid & fixed-label anchor localization (no CRNN OCR).

    Returns:
        Schema-compliant cover result dict (`schemas/cover.schema.json`).
    """
    source_path = Path(path)
    reader = CoverReader(
        language,
        booth_model=booth_model,
        entity_model=entity_model,
        profile_dir=profile_dir,
    )
    with open_pages([source_path]) as (digest, _, pages):
        page = next(pages, None)
        if page is None:
            raise ValueError(f"No first page in {source_path}")
        result = reader.read(page.image, layout_only=layout_only)
    record = {
        "schema_version": 1,
        "source": source_path.name,
        "source_sha256": digest,
        "page_index": 0,
        **result,
    }
    if metadata:
        record["input_metadata"] = dict(metadata)
        identity = check_identity(
            record,
            ac=metadata.get("ac"),
            pc=metadata.get("pc"),
            part=metadata.get("part"),
        )
        if identity is not None:
            record["identity_check"] = identity
    return record
