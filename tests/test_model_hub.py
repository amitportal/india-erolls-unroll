"""Validate model hub manifest integrity, SHA-256 verification, and offline guards."""

import pytest

from unroll.model_hub import DEFAULT_HF_REPO, GROUPS, load_manifest, resolve_visual_model, sha256_file


def test_models_manifest_is_valid_and_complete():
    manifest = load_manifest()
    assert manifest["repo"] == DEFAULT_HF_REPO
    assert manifest["license"] == "AGPL-3.0-or-later"
    assert manifest["total_files"] == len(manifest["files"]) >= 50
    assert manifest["total_bytes"] > 30_000_000
    paths = {entry["path"] for entry in manifest["files"]}
    for required in (
        "visual/unroll_eng_ctc_v1/crnn.onnx",
        "visual/unroll_eng_base_v1/crnn.onnx",
        "visual/unroll_eng_cover_v1/crnn.onnx",
        "visual/unroll_hin_cover_v1/crnn.onnx",
        "visual/unroll_guj_cover_v1/crnn.onnx",
        "visual/unroll_tam_v1/crnn.onnx",
        "visual/unroll_ben_v1/crnn.onnx",
        "booth_language/bihar-deva.json.gz",
        "entity_ner/hi-ner-v1.json.gz",
        "entity_ner/gu-ner-v1.json.gz",
        "cover_assignment/joint_adversarial.pt",
    ):
        assert required in paths, f"Missing required model path in manifest: {required}"
    for entry in manifest["files"]:
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] > 0
        assert entry["provenance"].startswith("AGPL-3.0"), f"Unexpected provenance: {entry['provenance']}"


def test_offline_resolution_fails_cleanly_for_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("UNROLL_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("UNROLL_OFFLINE", "1")
    with pytest.raises(FileNotFoundError):
        resolve_visual_model("nonexistent_model_xyz")


def test_sha256_file_helper(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"unroll")
    assert len(sha256_file(sample)) == 64
    assert set(GROUPS) == {"covers", "electors", "indic_extra", "booth", "ner", "assignment"}
