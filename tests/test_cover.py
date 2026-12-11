import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from unroll.cover import CoverReader, _geography_value_x, _heading_name_box, _included_sections, _pin_separator_x, _profile, _typed, locate_cover
from unroll.document import open_pages


def _invented_cover(stretch, *, counts, eleven_rules=False, geo_shift=0):
    image = np.full((1359, 960), 255, dtype=np.uint8)
    rules = [108, 150, 197, 239, 414, 457, *[y+stretch for y in (753, 794, 959, 1002)]]
    if eleven_rules:
        rules.append(1078+stretch)
    elif counts:
        rules.extend([1078+stretch, 1122+stretch])
    for y in rules:
        cv2.line(image, (20, y), (940, y), 0, 2)
    split_x = 402 + geo_shift
    for x, first, last in [(20, 0, -1), (940, 0, -1), (768, 0, 1), (split_x, 3, 4),
                           (split_x, 7, 8), (768, 7, 8)]:
        cv2.line(image, (x, rules[first]), (x, rules[last]), 0, 2)
    if counts and not eleven_rules:
        for x in (128, 234, split_x, 584, 768):
            cv2.line(image, (x, rules[-2]), (x, rules[-1]), 0, 2)
    cv2.line(image, (split_x + 5, 502), (911, 502), 0, 2)
    cv2.line(image, (split_x, 847+stretch), (940, 847+stretch), 0, 2)
    spec, literals = _profile("en")
    for key, label in spec["literals"].items():
        if label.get("source"):
            continue
        left, top, right, bottom = label["bbox"]
        if label["area"] == "station":
            top, bottom = top+stretch, bottom+stretch
        if label["area"] == "geography":
            left, right = left + geo_shift, right + geo_shift
        image[top:bottom, left:right] = literals[key].variants[0]
    return image


def test_elastic_cover_accepts_eleven_rules_when_counts_data_wraps():
    located = locate_cover(_invented_cover(141, counts=False, eleven_rules=True))
    assert located is not None
    assert located["language"] == "en"
    assert located["counts_status"] == "not_on_page"
    assert "total" not in located["fields"]
    assert "polling_station_address" in located["fields"]


def test_elastic_cover_tracks_shifted_geography_column():
    located = locate_cover(_invented_cover(0, counts=True, geo_shift=24))
    assert located is not None
    assert located["language"] == "en"
    for role in ("main_town_village", "police_station", "subdistrict", "district", "pin_code"):
        assert role in located["labels"], f"Missing shifted geography label {role}"
        assert role in located["fields"], f"Missing shifted geography field {role}"
    assert located["fields"]["pin_code"][0][0] > 0.71


def test_elastic_cover_moves_station_and_keeps_optional_count_grid():
    original = locate_cover(_invented_cover(0, counts=False))
    stretched = locate_cover(_invented_cover(141, counts=True))
    role = "polling_station_address"
    assert original["language"] == stretched["language"] == "en"
    assert stretched["rules"]["columns"] == original["rules"]["columns"]
    assert stretched["fields"][role][0][1] - original["fields"][role][0][1] == pytest.approx(141/1359, abs=1e-6)
    assert "total" in stretched["fields"] and "total" not in original["fields"]
    assert locate_cover(np.full((1359, 960), 255, dtype=np.uint8)) is None


def test_cover_cli_reads_geometry_only(tmp_path):
    cover = tmp_path / "cover.png"
    assert cv2.imwrite(str(cover), _invented_cover(65, counts=False))
    stdout = subprocess.check_output(
        [sys.executable, "-m", "unroll", "cover", str(cover), "--layout-only"], text=True,
    )
    result = json.loads(stdout)
    assert result["status"] == "located"
    assert result["source"] == "cover.png"
    assert result["page_index"] == 0
    assert "read" not in result["timings_ms"]


def test_cover_keeps_wrapped_sections_and_normalizes_native_digits():
    assert _typed("part_number", "१२") == 12
    assert _typed("pin_code", "૩૮૫૦૦૧") == "385001"
    assert _typed("qualifying_date", "०१-०४-२०२४") == "2024-04-01"
    assert _typed("qualifying_date", "31-02-2024") is None
    assert _typed("included_sections", "1 - Garden Lane\nNorth extension\n2 - Market Road") == {
        "entries": [{"number": 1, "lines": ["Garden Lane", "North extension"]},
                    {"number": 2, "lines": ["Market Road"]}],
        "unassigned_lines": [],
    }


def test_cover_recovers_missing_section_separator_using_line_space():
    image = np.full((60, 200), 255, dtype=np.uint8)
    lines = [
        {"text": text, "bbox": [0, index / 3, 1, (index + 1) / 3]}
        for index, text in enumerate(("1-પહેલી શેરી", "2-બીજી શેરી", "૩ત્રીજી શેરી"))
    ]
    image[4:15, 2:155] = 0
    image[24:35, 2:59] = 0
    image[44:55, 2:96] = 0
    result = _included_sections(lines, image)
    assert result["inferred_boundaries"] == [{"line_index": 2, "number": 3}]
    assert result["entries"][-1] == {"number": 3, "lines": ["ત્રીજી શેરી"]}

    image[24:35, 2:195] = 0
    wrapped = _included_sections(lines, image)
    assert len(wrapped["entries"]) == 2
    assert wrapped["entries"][-1]["lines"][-1] == "૩ત્રીજી શેરી"


def test_geography_value_starts_after_repeated_colon():
    image = np.full((50, 100), 255, dtype=np.uint8)
    hits = {}
    for index, role in enumerate(("district", "pin_code")):
        row = index * 20 + 4
        hits[role] = SimpleNamespace(bbox=(15, row, 27, row + 11))
        image[row + 2:row + 4, 38:41] = 0
        image[row + 7:row + 9, 38:41] = 0
        image[row:row + 11, 44:48] = 0
    assert _geography_value_x(image, 40, hits) == 41
    assert _geography_value_x(image, 40, {"pin_code": hits["pin_code"]}) == 40


def test_pin_retry_requires_displaced_colon_and_following_gap():
    image = np.full((40, 100), 255, dtype=np.uint8)
    label = [0.2, 0.25, 0.3, 0.55]
    value = [0.6, 0.25, 0.9, 0.7]
    image[17:19, 65:67] = 0
    image[21:23, 65:67] = 0
    image[14:25, 70:74] = 0
    assert _pin_separator_x(image, label, value) == 67
    image[21:23, 65:67] = 255
    assert _pin_separator_x(image, label, value) is None


def test_heading_dash_has_opening_digits_and_space_on_both_sides():
    image = np.full((16, 120), 255, dtype=np.uint8)
    image[2:13, 2:8] = 0
    image[2:13, 10:17] = 0
    image[7, 23:27] = 0
    image[2:14, 33:43] = 0
    line = {"bbox": [0, 0, 1, 1]}
    assert _heading_name_box(image, line, 2) == (27, 0, 120, 16)
    assert _heading_name_box(image, line, 1) is None
    image[7, 27:33] = 0
    assert _heading_name_box(image, line, 2) is None


def test_maharashtra_roll_cover_preserves_wrapped_constituency_and_sections():
    root = Path(__file__).resolve().parents[1]
    sample = root / "unroll/.sample/eroll_samples/2024-FC-EROLLGEN-S13-185-FinalRoll-Revision2-ENG-4-WI.pdf"
    if not sample.is_file():
        pytest.skip("Local Maharashtra sample is unavailable")
    cv2.setNumThreads(1)
    with open_pages([sample]) as (_, _, pages):
        result = CoverReader().read(next(pages).image)
    fields = result["fields"]
    assert fields["assembly"]["value"]["number"] == 185
    assert fields["part_number"]["value"] == 4
    assert fields["publication_heading"]["value"]["state_code"] == "S13"
    assert fields["parliamentary"]["value"]["name"] == "MUMBAI SOUTH"
    assert len(fields["included_sections"]["value"]["entries"]) == 15
    assert "total" not in fields
