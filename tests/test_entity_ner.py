from unroll.entity_ner import EntityNER, fit


def test_entity_model_preserves_multiword_person_and_location_spans():
    tokens = ["अनन्या", "राव", "नई", "दिल्ली", "गई"]
    pack = fit([(tokens, [1, 2, 5, 6, 0])] * 20)
    model = EntityNER({**pack, "metadata": {"language": "hi"}})
    assert model.entities(tokens) == [
        {"start_token": 0, "end_token": 2, "type": "PER", "text": "अनन्या राव"},
        {"start_token": 2, "end_token": 4, "type": "LOC", "text": "नई दिल्ली"},
    ]
    assert model.entities([]) == []
