"""Validate all published fixed-literal profiles (covers EN/HI/GU + full-roll EN/HI/GU)."""

import json
from pathlib import Path

import cv2
try:
    import jsonschema
except ImportError:
    jsonschema = None

from unroll.cover import PROFILE_DIR as COVER_PROFILE_DIR, _profile

PROFILES_ROOT = COVER_PROFILE_DIR.parent
SCHEMAS_DIR = PROFILES_ROOT.parent / "schemas"


def test_cover_profiles_conform_to_schema_and_load_cleanly():
    schema = json.loads((SCHEMAS_DIR / "cover_profile.schema.json").read_text(encoding="utf-8"))
    for lang in ("en", "hi", "gu"):
        pfile = COVER_PROFILE_DIR / lang / "profile.json"
        assert pfile.is_file(), f"Missing cover profile for {lang}"
        spec = json.loads(pfile.read_text(encoding="utf-8"))
        if jsonschema is not None:
            jsonschema.validate(instance=spec, schema=schema)
        else:
            assert {"version", "revision_x", "geography_x", "sources", "literals"}.issubset(spec)
        loaded_spec, literals = _profile(lang)
        assert len(literals) == len(loaded_spec["literals"]) >= 17
        for key, lit in literals.items():
            assert len(lit.variants) == 3
            assert lit.variants[0].std() > 5, f"Low-contrast prototype {lang}/{key}"


def test_full_roll_profiles_have_complete_non_empty_png_assets():
    for profile_name, expected_sections in (
        ("eci_ge_2024_eng", ("page_literals", "heading_literals", "cover_literals", "box_literals")),
        ("eci_ge_2024_hin", ("page_literals", "heading_literals", "cover_literals", "box_literals")),
        ("eci_ge_2024_guj", ("page_literals", "heading_literals", "cover_literals", "box_literals")),
    ):
        pdir = PROFILES_ROOT / profile_name
        spec = json.loads((pdir / "profile.json").read_text(encoding="utf-8"))
        assert spec["id"] == profile_name
        for sec in expected_sections:
            assert sec in spec and len(spec[sec]) >= 2, f"Missing {sec} in {profile_name}"
            for key in spec[sec]:
                img = cv2.imread(str(pdir / f"{key}.png"), cv2.IMREAD_GRAYSCALE)
                assert img is not None and img.std() > 5, f"Bad PNG {profile_name}/{key}.png"


def test_profile_registry_lists_all_published_and_extensible_languages():
    reg = json.loads((PROFILES_ROOT / "registry.json").read_text(encoding="utf-8"))
    assert set(reg["cover_profiles"]) == {"en", "hi", "gu"}
    assert set(reg["full_roll_profiles"]) == {"eci_ge_2024_eng", "eci_ge_2024_hin", "eci_ge_2024_guj"}
    assert len(reg["additional_indic_models"]) >= 6
