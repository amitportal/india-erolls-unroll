"""Interpret English electoral roll values according to their printed roles."""

import re

from .word_ranker import normalize


BOX_ROLES = ("serial_no", "epic", "name", "relative_name", "house_no", "age", "gender")
_NUMBER_NAME = re.compile(r"([0-9]{1,5})\s*[-–—]\s*(.+)")
_EPIC = re.compile(r"(?:[A-Z]{3}[0-9]{7}|[A-Z]{2}/[0-9]{1,3}/[0-9]{1,4}/[0-9]{1,10})")
_GENDERS = {
    "m": "Male", "male": "Male",
    "f": "Female", "female": "Female",
    "t": "Third Gender", "third gender": "Third Gender",
    "thirdgender": "Third Gender", "transgender": "Third Gender",
}


def _integer(text, max_digits):
    if len(text) <= max_digits and re.fullmatch(r"[0-9]+", text):
        return int(text)
    return None


def heading_value(role, text):
    """Interpret a header or a heading without changing its source text."""
    if role == "part":
        return _integer(text, 5)
    if role == "additions":
        return text or None
    match = _NUMBER_NAME.fullmatch(text)
    if match and any(char.isalpha() for char in match[2]):
        return {"number": int(match[1]), "name": match[2]}
    return None


def box_value(role, text):
    """Return a typed value when the transcription fits the field."""
    if role in ("serial_no", "extra_header_cell"):
        return _integer(text, 5)
    if role == "age":
        age = _integer(text, 3)
        return age if age is not None and 18 <= age <= 120 else None
    if role == "epic":
        epic = "".join(text.split()).upper()
        return epic if _EPIC.fullmatch(epic) else None
    if role == "gender":
        return _GENDERS.get(text.casefold())
    if role in ("name", "relative_name") and not any(char.isalpha() for char in text):
        return None
    return text or None


def apply_value(role, lines, reader, bboxes, *, interpret, alternatives=None, optional=False):
    """Keep the visual evidence with a proposed structured value."""
    raw = "\n".join(read[0] for read in lines)
    text = normalize(raw)
    confidence = min((read[1] for read in lines if read[1] is not None), default=None)
    value = interpret(role, text)
    if not bboxes:
        status = "region_missing"
    elif not text:
        status = "no_value" if optional else "unreadable"
    elif value is None:
        status = "format_review"
    elif len(lines) != len(bboxes) or any(not read[0].strip() for read in lines[1:]):
        status = "unreadable"
    elif confidence is None:
        status = "heading_fallback_review"
    elif confidence < 0.70:
        status = "low_visual_score"
    else:
        status = "read"
    output = {
        "raw": raw or None,
        "value": value,
        "status": status,
        "regions": bboxes,
        "reader": reader if lines else None,
        "visual_score": round(confidence, 5) if text and confidence is not None else None,
        "lines": [{"text": text, "visual_score": round(score, 5) if score is not None else None}
                  for text, score, *_ in lines],
    }
    if len(output["lines"]) == len(bboxes):
        for line, bbox in zip(output["lines"], bboxes, strict=True):
            line["bbox"] = bbox
    if alternatives:
        output["alternative"] = alternatives
    return output
