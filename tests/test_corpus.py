import csv

import pytest

from unroll.delhi_corpus import targets
from unroll.prepare_electors import CSV_FIELDS, _labels, _value_targets


def test_inventory_joins_exact_edition_and_windows_relative_path(tmp_path):
    inventory = tmp_path / "csv-paths.txt"
    name = "2025-EROLLGEN-U05-55-FinalRoll-Revision1-ENG-6-WI"
    inventory.write_text(f"EAST\\55_TRILOKPURI\\{name}.csv\n")
    assert targets(inventory) == [{
        "ac": 55, "part": 6, "label": f"EAST/55_TRILOKPURI/{name}.csv", "pdf": f"{name}.pdf",
    }]
    inventory.write_text(f"{name}.csv\nOther\\{name}.csv\n")
    with pytest.raises(ValueError, match="Duplicate CSV"):
        targets(inventory)
    inventory.write_text(f"{name.replace('FinalRoll', 'DraftRoll')}.csv\n")
    with pytest.raises(ValueError, match="Unexpected Delhi label"):
        targets(inventory)


def test_unique_alignment_keys_preserve_legacy_epic_punctuation(tmp_path):
    path = tmp_path / "labels.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(CSV_FIELDS))
        writer.writeheader()
        writer.writerows([
            {"ID": "007", "EPIC_ID": " DL/01/02 ", "Name": "Example A"},
            {"ID": "8", "EPIC_ID": "ABC1234567", "Name": "Example B"},
            {"ID": "8", "EPIC_ID": "ABC1234567", "Name": "Example C"},
            {"ID": "9", "EPIC_ID": "", "Name": "Example D"},
        ])
    labels, count = _labels(path)
    assert count == 4
    assert list(labels) == [("7", "DL/01/02")]
    assert labels["7", "DL/01/02"][0] == 1


def test_relationship_target_follows_the_located_label():
    row = dict.fromkeys(CSV_FIELDS, "")
    row.update(Father_Name="Example A", Husband_Name="Example B", House_Number="2-A")
    regions = [[.1, .1, .2, .2]]
    box = {"labels": {"relative_name": {"literal_id": "husband"}},
           "regions": {"relative_name": regions, "house_no": regions}}
    assert _value_targets(box, row) == {
        "relative_name": {"text": "Example B", "regions": regions},
        "house_no": {"text": "2-A", "regions": regions},
    }
