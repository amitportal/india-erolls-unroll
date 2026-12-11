"""Check typed readings and the English elector entry point."""

from pathlib import Path

import cv2
import pytest

from unroll.document import open_pages
from unroll.electors import EnglishElectorParser
from unroll.fields import apply_value, box_value, heading_value


def test_typed_reading_preserves_print_and_flags_ambiguous_values():
    assert heading_value("section", "12 - Road 2-B, Ward No. 4") == {
        "number": 12, "name": "Road 2-B, Ward No. 4",
    }
    assert heading_value("section", "I2-Road 2-B") is None
    assert box_value("epic", "KL/12/087/0000014") == "KL/12/087/0000014"
    assert box_value("epic", "ABC123456T") is None
    assert box_value("house_no", "001-A") == "001-A"
    assert box_value("name", "K.V. Parameswaran") == "K.V. Parameswaran"
    assert box_value("age", "7") is None
    assert box_value("gender", "Third Gender") == "Third Gender"

    reading = apply_value(
        "age", [("7", 0.96)], "test", [[0.1, 0.1, 0.2, 0.2]], interpret=box_value,
    )
    assert (reading["raw"], reading["value"], reading["status"]) == ("7", None, "format_review")
    fallback = apply_value(
        "section", [("12-Road 2-B", None)], "fallback", [[0.1, 0.1, 0.2, 0.2]],
        interpret=heading_value,
    )
    assert fallback["status"] == "heading_fallback_review"
    assert fallback["visual_score"] is None


def test_blank_continuation_marks_multiline_value_for_review():
    regions = [[0.1, 0.1, 0.2, 0.2], [0.1, 0.2, 0.2, 0.3]]
    missing_wrap = apply_value(
        "name", [("Ananya", 0.96), ("", 1.0)], "test", regions, interpret=box_value,
    )
    assert missing_wrap["status"] == "unreadable"
    assert missing_wrap["raw"] == "Ananya\n"
    assert missing_wrap["lines"][1]["bbox"] == regions[1]


def test_english_parser_reads_held_out_delhi_header_and_links_boxes():
    root = Path(__file__).resolve().parents[1]
    source = root / "unroll/.local/delhi-2025-eng/pdfs/2025-EROLLGEN-U05-55-FinalRoll-Revision1-ENG-6-WI.pdf"
    if not source.is_file():
        pytest.skip("Local Delhi roll fixture is unavailable")

    cv2.setNumThreads(1)
    reader = EnglishElectorParser()
    with open_pages([source]) as (checksum, unit, pages):
        page = next(page for page in pages if page.index == 2)
        layout, sections, boxes = reader.parse(page, checksum, unit)

    assert layout["elector_parse"]["assembly"]["value"] == {"number": 55, "name": "TRILOKPURI"}
    assert layout["elector_parse"]["part"]["value"] == 6
    assert len(sections) == 1
    assert sections[0]["section_no"] == 1
    assert sections[0]["section_name"] == "BLOCK-2,TRILOKPURI"
    assert len(boxes) == 30
    assert all(box["section_id"] == sections[0]["section_id"] for box in boxes)
    assert all(box["page_id"] == layout["page_id"] for box in boxes)
    assert all(box["fields"]["name"]["regions"] == box["regions"]["name"] for box in boxes)
