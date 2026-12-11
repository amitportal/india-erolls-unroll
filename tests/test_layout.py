"""Exercise the layout reader with fixed labels and invented form values."""

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from unroll.document import Page, open_pages
from unroll.layout import detect_layout, load_profile


def _page(map_page=False):
    image = np.full((1359, 960), 255, dtype=np.uint8)
    profile = load_profile()

    def print_literal(scope, key, x, y):
        literal = profile[f"{scope}_literals"][key].variants[0]
        h, w = literal.shape
        image[y:y + h, x:x + w] = literal

    print_literal("page", "assembly", 24, 9)
    print_literal("page", "part", 859, 9)
    cv2.rectangle(image, (25, 42), (330, 168), 0, 1)
    if map_page:
        print_literal("page", "map", 641, 56)
    else:
        print_literal("heading", "section", 25, 25)
        cv2.rectangle(image, (27, 45), (122, 65), 0, 1)
        cv2.rectangle(image, (249, 65), (328, 164), 0, 1)
        for key, x, y in (
            ("name", 29, 71), ("father", 29, 83), ("house", 29, 97),
            ("age", 29, 110), ("gender", 71, 110),
        ):
            print_literal("box", key, x, y)
    return image


def test_layout_locates_fields_and_assigns_heading_from_pixels():
    page, boxes = detect_layout(Page(2, _page(), (960, 1359)), "a" * 64, "px")
    assert page["page_type"] == "electors"
    assert set(page["headers"]) == {"assembly", "part"}
    assert page["headings"][0]["literal_id"] == "section"
    assert len(boxes) == 1
    box = boxes[0]
    assert box["heading_index"] == 0
    assert box["labels"]["relative_name"]["literal_id"] == "father"
    assert "house_no" in box["regions"]
    assert box["regions"]["age"][0][2] <= box["labels"]["gender"]["bbox"][0]
    assert box["photo_bbox"] is not None
    for bbox in box["regions"].values():
        for x0, y0, x1, y1 in bbox:
            assert 0 <= x0 < x1 <= 1
            assert 0 <= y0 < y1 <= 1


def test_section_heading_keeps_more_than_one_continuation_line(tmp_path):
    image = _page()
    card = image[42:171].copy()
    image[42:171] = 255
    image[84:213] = card
    cv2.putText(image, "1 - Long address", (178, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
    cv2.putText(image, "Street line", (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
    cv2.putText(image, "Locality line", (25, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
    page, boxes = detect_layout(Page(2, image, (960, 1359)), "a" * 64, "px")
    regions = page["headings"][0]["value_regions"]
    assert len(regions) == 3
    assert all(left[3] <= right[1] for left, right in zip(regions, regions[1:]))
    assert boxes[0]["heading_index"] == 0
    source, destination = tmp_path / "multiline.png", tmp_path / "parsed"
    assert cv2.imwrite(str(source), image)
    from unroll.model_hub import resolve_visual_model
    try:
        model = resolve_visual_model("unroll_eng_ctc_v1", auto_download=False)
    except FileNotFoundError:
        return
    subprocess.run([
        sys.executable, "-m", "unroll", "parse", str(source), "--visual-model", str(model),
        "--out", str(destination),
    ], check=True, capture_output=True)
    reading = json.loads((destination / "sections.jsonl").read_text())["reading"]
    assert len(reading["lines"]) == 3
    assert reading["raw"].count("\n") == 2
    assert [line["bbox"] for line in reading["lines"]] == regions
    summary = json.loads((destination / "summary.json").read_text())
    assert summary["visual_role_selection"]["house_no"] == "adapted"


@pytest.mark.parametrize("relation", ["mother", "other"])
def test_wrapped_card_values_stop_at_the_next_literal(relation):
    image = _page()
    image[66:196, :332] = 255
    cv2.rectangle(image, (25, 42), (330, 194), 0, 1)
    cv2.rectangle(image, (249, 65), (328, 190), 0, 1)
    literals = load_profile()["box_literals"]
    for key, x, y in (
        ("name", 29, 71), (relation, 29, 101), ("house", 29, 127),
        ("age", 29, 153), ("gender", 71, 153),
    ):
        glyphs = literals[key].variants[0]
        height, width = glyphs.shape
        image[y:y + height, x:x + width] = glyphs
    for text, x, y in (
        ("Ananya", 70, 80), ("Rao", 30, 96),
        ("Leela", 112, 110), ("Devi", 30, 122),
        ("22 Market Lane", 115, 136), ("Garden Colony", 30, 147), ("42", 59, 162),
    ):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, 0, 1)
    _, [box] = detect_layout(Page(2, image, (960, 1359)), "a" * 64, "px")
    assert box["labels"]["relative_name"]["literal_id"] == relation
    for role, next_label in (
        ("name", "relative_name"), ("relative_name", "house"), ("house_no", "age")
    ):
        first, wrap = box["regions"][role]
        assert first[3] <= wrap[1] < wrap[3] <= box["labels"][next_label]["bbox"][1]
    assert len(box["regions"]["age"]) == 1


def test_map_anchor_rejects_card_shaped_rectangle():
    page, boxes = detect_layout(Page(0, _page(map_page=True), (960, 1359)), "a" * 64, "px")
    assert page["page_type"] == "map"
    assert set(page["headers"]) == {"assembly", "part"}
    assert boxes == []


def test_additions_heading_starts_a_new_row_context():
    image = _page()
    image[230:358, :331] = image[42:170, :331]
    literal = load_profile()["heading_literals"]["additions"].variants[0]
    height, width = literal.shape
    image[206:206 + height, 25:25 + width] = literal

    page, boxes = detect_layout(Page(2, image, (960, 1359)), "a" * 64, "px")
    assert [heading["literal_id"] for heading in page["headings"]] == ["section", "additions"]
    assert [box["heading_index"] for box in boxes] == [0, 1]


def test_cli_preserves_input_order_and_refuses_to_replace_output(tmp_path):
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    assert cv2.imwrite(str(first), _page(map_page=True))
    assert cv2.imwrite(str(second), _page())
    destination = tmp_path / "layout"
    destination.mkdir()
    command = [
        sys.executable, "-m", "unroll", "layout", str(first), str(second), "--out", str(destination),
    ]
    subprocess.run(command, check=True, capture_output=True)
    pages = [json.loads(line) for line in (destination / "pages.jsonl").read_text().splitlines()]
    box = json.loads((destination / "boxes.jsonl").read_text())
    assert [page["page_type"] for page in pages] == ["map", "electors"]
    assert [page["page_index"] for page in pages] == [0, 1]
    assert box["page_id"] == pages[1]["page_id"]
    again = subprocess.run(command, capture_output=True)
    assert again.returncode == 1
    assert json.loads((destination / "boxes.jsonl").read_text()) == box


def test_malabar_hill_regression_when_samples_are_available():
    sample = Path(__file__).resolve().parents[1] / "unroll/.sample/eroll_samples"
    source = next(sample.glob("*S13-185*.pdf"), None)
    if source is None:
        pytest.skip("Local Malabar Hill roll fixture is unavailable")
    expected = {
        3: ("map", 0), 4: ("electors", 30), 55: ("electors", 1),
        56: ("electors", 8), 58: ("summary", 0), 59: ("modifications", 0),
        60: ("section_directory", 0),
    }
    with open_pages([source]) as (source_id, unit, pages):
        for page in pages:
            number = page.index + 1
            if number not in expected:
                continue
            record, boxes = detect_layout(page, source_id, unit)
            assert (record["page_type"], len(boxes)) == expected[number]
            if boxes:
                heading = "additions" if number == 56 else "section"
                assert all(record["headings"][box["heading_index"]]["literal_id"] == heading for box in boxes)
            if number == 4:
                section = record["headings"][0]["value_bbox"]
                assert section[0] < 0.19 and section[2] > 0.79
