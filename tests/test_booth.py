"""Check that booth language evidence can help read an unfamiliar field."""

import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from unroll.booth_language import MODEL_VERSION, ROLE, BoothLanguage, tokens, train_patterns
from unroll.booth_reader import _line_regions, decode_line
from unroll.booth_tables import website_names
from unroll.document import open_pages
from unroll.electors import EnglishElectorParser
from unroll.layout import locate_station_fields
from unroll.train_booth_language import historical_2017_names


def _model():
    patterns = train_patterns(f"{place} PRIMARY SCHOOL ROOM {number} NORTH SIDE"
                              for number, place in enumerate(("Rana", "Kirana", "Shiv", "Modi", "Vishal") * 3))
    return {"version": MODEL_VERSION, "role": ROLE, "metadata": {"state": "delhi"}, **patterns}


def _reading(raw, at, alternative):
    charset = sorted(set(raw) | {alternative})
    probs = np.full((2 * len(raw), len(charset) + 1), 1e-9)
    probs[1::2, 0] = 1
    for i, char in enumerate(raw):
        probs[2 * i, charset.index(char) + 1] = 1
    probs[2 * at, charset.index(raw[at]) + 1] = 0.51
    probs[2 * at, charset.index(alternative) + 1] = 0.49
    probs /= probs.sum(axis=1, keepdims=True)
    return raw, 0.51, (probs, charset)


def test_prior_helps_ambiguous_word_in_a_new_name():
    raw = "QZAVIK PRIMARY SCHXOL ROOM 27 NORTH SIDE"
    result = decode_line(_reading(raw, raw.index("X", 8), "O"), BoothLanguage(_model()))
    assert result["raw"] == raw
    assert result["value"] == "QZAVIK PRIMARY SCHOOL ROOM 27 NORTH SIDE"
    assert result["status"] == "context_review"


def test_language_bonus_keeps_standalone_printed_numbers():
    class FavorsAnotherNumber:
        script = "Latn"

        def score(self, text, *_):
            return 100 if text.endswith("21") else 0

    raw = "NEW SCHOOL ROOM 27"
    result = decode_line(_reading(raw, raw.index("7"), "1"), FavorsAnotherNumber())
    assert result["value"] == raw


def test_devanagari_model_keeps_word_marks_and_normalizes_numbers_for_scoring():
    assert tokens("प्राथमिक विद्यालय कक्ष २७", "Deva") == ["प्राथमिक", "विद्यालय", "कक्ष", "0"]
    samples = [f"{place} प्राथमिक विद्यालय कक्ष २७" for place in ("भिटौली", "रानीपुर", "गोपालगंज")]
    model = BoothLanguage({
        "version": MODEL_VERSION, "role": ROLE, "metadata": {"state": "bihar", "script": "Deva"},
        **train_patterns(samples, "Deva"),
    })
    raw = "प्राथमिक विद्यालप कक्ष २७"
    result = decode_line(_reading(raw, raw.index("प", 8), "य"), model)
    assert result["value"] == "प्राथमिक विद्यालय कक्ष २७"


def test_devanagari_headlines_split_a_field_when_ink_bridges_the_gap():
    crop = np.full((35, 90), 255, dtype=np.uint8)
    for row in (5, 20):
        crop[row, 8:77] = 0
        crop[row+1:row+11, 8:77:4] = 0
    crop[16:20, 9] = 0
    assert len(_line_regions(crop)) == 1
    spans = _line_regions(crop, "Deva")
    assert len(spans) == 2
    assert spans[0][1] == spans[1][0]
    assert spans[0][0] <= 5 < spans[0][1] <= 20 < spans[1][1]


def test_hindi_cover_profile_finds_both_printed_fields():
    root = Path(__file__).resolve().parents[1]
    source = next((root / "unroll/.sample/eroll_samples").glob("*HIN/*-WI-1.pdf"), None)
    if source is None:
        pytest.skip("Local Bihar roll fixture is unavailable")
    with open_pages([source]) as (_, _, pages):
        cover = next(pages)
        regions = locate_station_fields(cover.image, "Deva")
    assert set(regions) == {"polling_station_name", "polling_station_address"}
    assert regions["polling_station_name"][3] < regions["polling_station_address"][1]


def test_historical_tables_keep_the_address_column_and_provenance(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(
        "<table><tr><th>P.S No.</th><th>Locality</th><th>Polling Area</th>"
        "<th>Address of Polling Station</th></tr>"
        "<tr><td>6</td><td>Old Colony</td><td>Area Name</td><td>New School<br>Room 3</td></tr></table>"
    )
    manifest = tmp_path / "tables.json"
    manifest.write_text(json.dumps([{
        "url": "https://www.elections.in/delhi/polling-stations/example.html",
        "year": 2020, "state": "delhi", "html": "page.html",
    }]))
    (provenance, names), = website_names(manifest, "delhi")
    assert names == ["New School Room 3"]
    assert provenance["observations"] == 1 and provenance["year"] == 2020
    assert len(provenance["sha256"]) == 64
    assert list(website_names(manifest, "bihar")) == []


def test_2017_csv_uses_the_requested_state_and_accepts_the_delhi_alias(tmp_path):
    path = tmp_path / "out.csv"
    path.write_text(
        "State,PSName,PSNumber\n"
        "NCT OF Delhi,Example School Room 2,19\n"
        "Gujarat,Another School,19\n", encoding="utf-8",
    )
    assert list(historical_2017_names(path, "delhi")) == ["Example School Room 2"]
    assert list(historical_2017_names(path, "gujarat")) == ["Another School"]


def test_cover_reads_station_fields_when_a_model_is_given(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = next((root / "unroll/.local/delhi-2025-eng/pdfs").glob("*U05-55-*ENG-6-WI.pdf"), None)
    if not source:
        pytest.skip("Local Delhi roll fixture is unavailable")
    model_path = tmp_path / "delhi.json.gz"
    with gzip.open(model_path, "wt", encoding="utf-8") as stream:
        json.dump(_model(), stream)
    cv2.setNumThreads(1)
    reader = EnglishElectorParser(booth_model=model_path)
    with open_pages([source]) as (checksum, unit, pages):
        page, _, _ = reader.parse(next(pages), checksum, unit)
    fields = page["polling_station"]["fields"]
    assert fields["polling_station_name"]["value"] == "6 - TRILOKPURI"
    assert len(fields["polling_station_address"]["lines"]) == 2
