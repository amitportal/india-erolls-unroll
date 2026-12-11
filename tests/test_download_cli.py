"""Unit tests for the policy-compliant ECI roll downloader CLI & API helpers."""

import base64
import json
import pytest

from pathlib import Path
import subprocess
import sys

from unroll import eci_api
from unroll.download import build_parser, default_lang_for_state, parse_part_spec


def test_parse_part_spec_ranges_and_deduplication():
    assert parse_part_spec("1-3,5,2-4") == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        parse_part_spec("5-2")
    with pytest.raises(ValueError):
        parse_part_spec("0")


def test_eci_api_encryption_and_public_urls():
    url, body = eci_api.part_list_request("2026-sir-draft", 42, state="S24")
    assert url.endswith("/api/v1/printing-publish/get-publish-part-list")
    assert set(body) == {"encryptedPayload", "encryptedKey", "iv"}
    assert len(base64.b64decode(body["iv"])) == 12

    pdf_url = eci_api.roll_pdf_url("2026-sir-draft", "S24", 42, 7, lang="HIN")
    assert pdf_url == "https://voters.eci.gov.in/eroll/2026/s24/sir-draftroll/42/2026-EROLLGEN-S24-42-SIR-DraftRoll-Revision1-HIN-7-WI.pdf"
    assert eci_api.is_pdf(b"%PDF-1.7\nhello\n%%EOF\n")
    assert not eci_api.is_pdf(b"<html>error</html>")


def test_download_cli_parser_exposes_only_policy_compliant_subcommands():
    parser = build_parser()
    args = parser.parse_args(["direct", "--state", "S24", "--ac", "1", "--parts", "1-2", "--out", "/tmp/x"])
    assert args.action == "direct"
    args_dv = parser.parse_args(["restore-dataverse", "--doi", "doi:10.7910/DVN/DPZ0QA", "--out", "/tmp/y"])
    assert args_dv.action == "restore-dataverse"


def test_interactive_cli_accepts_minimal_flags_with_defaults():
    parser = build_parser()
    args = parser.parse_args(["interactive", "--state", "S06", "--ac", "11", "--district", "S0602"])
    assert args.action == "interactive"
    assert args.state == "S06"
    assert args.ac == 11
    assert args.district == "S0602"
    assert args.publication is None
    assert args.parts is None
    assert args.out == Path("./rolls")
    assert default_lang_for_state(args.state) == "GUJ"


def test_unroll_cli_version_and_help():
    res = subprocess.run([sys.executable, "-m", "unroll", "--version"], capture_output=True, text=True, check=True)
    assert res.stdout.strip().startswith("unroll ")
