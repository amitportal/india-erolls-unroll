"""Connect the English page layout, section parser, and elector box reader."""

from dataclasses import dataclass
import json
from pathlib import Path

from .fields import BOX_ROLES, apply_value, box_value, heading_value
from .headers import HeaderGlyphs, HeaderOCR, clean_header
from .layout import detect_layout
from .visual import ENGLISH_ALTERNATE, ENGLISH_READER, VisualReader, crop_value
from .word_ranker import candidate, choose, load_pack, normalize


ENGLISH_PROFILE = Path(__file__).with_name("profiles") / "eci_ge_2024_eng"
DEFAULT_PACK = ENGLISH_PROFILE / "word_ranker.json"
HEADING_MODEL = "english_heading_glyphs_v1"
READ_STATUSES = {"read", "no_value"}


@dataclass
class FieldRequest:
    role: str
    regions: list


class EnglishElectorParser:
    """Read only the fields located by the English elector page profile."""

    def __init__(self, pack_path=None, *, primary_only=False, header_ocr=False,
                 assembly_reference=None, polling_reference=None, booth_model=None, visual_model=None):
        self.routes = {} if primary_only or visual_model else load_pack(pack_path or DEFAULT_PACK)
        self.header = HeaderGlyphs.load(ENGLISH_PROFILE / "header_glyphs.json")
        self.header_ocr = HeaderOCR() if header_ocr else None
        self.assembly_reference = assembly_reference
        self.polling_reference = polling_reference
        self.booth_reader = None
        self.primary = VisualReader(visual_model or ENGLISH_READER)
        self.alternate = (
            VisualReader(ENGLISH_ALTERNATE)
            if any(route["mode"] != "primary" for route in self.routes.values()) else None
        )
        if booth_model:
            from .booth_reader import BoothReader

            self.booth_reader = BoothReader(booth_model, visual=self.alternate or self.primary)
            if self.booth_reader.script != "Latn":
                raise ValueError("Use read-booth with a Devanagari pack for Hindi covers")
            if assembly_reference and self.booth_reader.state != assembly_reference.state.casefold().strip():
                raise ValueError("The assembly reference and booth model must use the same state")

    @property
    def models(self):
        metadata = {
            "heading_reader": HEADING_MODEL,
            "heading_ocr_fallback": bool(self.header_ocr),
            "visual_readers": [self.primary.name, self.alternate.name] if self.alternate else [self.primary.name],
            "word_routes": {role: route["mode"] for role, route in self.routes.items()},
        }
        references = {role: reference.metadata for role, reference in (
            ("assembly", self.assembly_reference), ("polling_station", self.polling_reference),
        ) if reference is not None}
        if references:
            metadata["references"] = references
        if self.primary.role_ids:
            metadata["visual_role_ids"] = self.primary.role_ids
            card = self.primary.weights.with_name("model.json")
            if card.is_file():
                selected_roles = json.loads(card.read_text(encoding="utf-8")).get("role_selection")
                if selected_roles:
                    metadata["visual_role_selection"] = selected_roles
        if self.booth_reader:
            metadata["booth_model"] = self.booth_reader.language.metadata
        return metadata

    def _compare_assembly(self, image, reading):
        def visual():
            crop = clean_header(crop_value(image, reading["regions"][0]))
            return self.primary.read([crop], keep_probabilities=True)[0]

        return self.assembly_reference.compare(reading, visual if reading["regions"] else None)

    def _read_heading(self, image, role, regions):
        lines = []
        readers = set()
        for index, bbox in enumerate(regions):
            crop = crop_value(image, bbox)
            if crop is None:
                continue
            crop = clean_header(crop)
            line_role = "additions" if index else role
            result = self.header.read(crop, line_role)
            if result:
                readings, reader = [result], HEADING_MODEL
            else:
                readings, reader = self._retry_heading(crop, line_role)
            lines.extend(readings)
            readers.add(reader)
        reader = next(iter(readers)) if len(readers) == 1 else "mixed_header_readers" if readers else None
        reading = apply_value(role, lines, reader, regions, interpret=heading_value, optional=role == "additions")
        if reading["status"] == "read" and reader != HEADING_MODEL:
            reading["status"] = "heading_fallback_review"
        return reading

    def _retry_heading(self, crop, role):
        if self.header_ocr:
            text = self.header_ocr.read(crop, role)
            if heading_value(role, normalize(text)) is not None:
                return [(text, None)], "tesseract_header_fallback"
        lines = self.primary.read([crop])
        if self.alternate and role != "part":
            retry = self.alternate.read([crop])
            if heading_value(role, candidate(retry)[0]) is not None:
                return retry, self.alternate.name
        return lines, self.primary.name

    def _read_boxes(self, image, fields):
        crops = []
        crop_roles = []
        ranges = []
        modes = []
        for field in fields:
            start = len(crops)
            inset = int(field.role in {"serial_no", "extra_header_cell"})
            for bbox in field.regions:
                crop = crop_value(image, bbox, inset=inset)
                if crop is not None:
                    crops.append(crop)
                    crop_roles.append(field.role)
            ranges.append(range(start, len(crops)))
            modes.append(self.routes.get(field.role, {}).get("mode", "primary"))

        def read_indices(reader, indices):
            if not indices:
                return {}
            lines = reader.read([crops[index] for index in indices], roles=[crop_roles[index] for index in indices])
            return dict(zip(indices, lines, strict=True))

        alternate = read_indices(
            self.alternate, [index for mode, indices in zip(modes, ranges, strict=True)
                             if mode != "primary" for index in indices],
        )
        primary = read_indices(
            self.primary, [index for mode, indices in zip(modes, ranges, strict=True)
                           if mode != "alternate" or not any(alternate[i][0] for i in indices)
                           for index in indices],
        )
        outputs = []
        for field, indices in zip(fields, ranges, strict=True):
            picks = [primary[index] for index in indices if index in primary]
            reader = self.primary.name
            other = None
            if indices and indices.start in alternate:
                secondary = [alternate[index] for index in indices]
                first, second = candidate(picks), candidate(secondary)
                use_alternate = choose(first, second, self.routes[field.role])
                if use_alternate:
                    picks, reader = secondary, self.alternate.name
                if first[0] != second[0] and primary.get(indices.start) is not None:
                    rejected, model = (first, self.primary.name) if use_alternate else (second, self.alternate.name)
                    other = {"text": rejected[0], "visual_score": round(rejected[1], 5), "reader": model}
            outputs.append(apply_value(
                field.role, picks, reader, field.regions,
                interpret=box_value, alternatives=other,
            ))
        return iter(outputs)

    def parse(self, page, source_id, unit):
        """Return page, section occurrence, and box records from one page."""
        layout, boxes = detect_layout(page, source_id, unit)
        if layout["page_type"] != "electors":
            layout["elector_parse"] = {"status": "out_of_scope", "assembly": None, "part": None}
            if layout["page_type"] == "cover" and self.booth_reader:
                layout["polling_station"] = self.booth_reader.read_cover(page.image)
            if layout["page_type"] == "unknown":
                layout["elector_parse"].update(status="needs_review", issues=["page_type"])
            return layout, [], []

        headers = {}
        for role in ("assembly", "part"):
            header = layout["headers"].get(role, {})
            bbox = header.get("value_bbox")
            headers[role] = self._read_heading(page.image, role, header.get("value_regions", [bbox] if bbox else []))
        assembly, part = headers["assembly"], headers["part"]
        sections = []
        for index, heading in enumerate(layout["headings"]):
            kind = heading["literal_id"]
            reading = self._read_heading(page.image, kind, heading["value_regions"])
            key = reading["value"] if kind == "section" else None
            sections.append({
                "schema_version": 1, "page_id": layout["page_id"],
                "section_id": f'{layout["page_id"]}:heading:{index}', "heading_index": index,
                "kind": kind, "section_no": key["number"] if key else None,
                "section_name": key["name"] if key else None,
                "heading": heading, "reading": reading,
            })
        fields = []
        for box in boxes:
            regions = box["regions"]
            fields.extend(FieldRequest(role, regions.get(role, [])) for role in BOX_ROLES)
            if "extra_header_cell" in regions:
                fields.append(FieldRequest("extra_header_cell", regions["extra_header_cell"]))
        readings = self._read_boxes(page.image, fields)
        for box in boxes:
            values = {role: next(readings) for role in BOX_ROLES}
            if "extra_header_cell" in box["regions"]:
                values["extra_header_cell"] = next(readings)
            index = box["heading_index"]
            box["section_id"] = sections[index]["section_id"] if index is not None else None
            box["relation_type"] = box["labels"].get("relative_name", {}).get("literal_id")
            box["fields"] = values
            issues = [role for role, reading in values.items() if reading["status"] not in READ_STATUSES]
            if box["status"] != "located":
                issues.append("box_layout")
            if index is None:
                issues.append("section_link")
            box["parse_issues"] = issues
            box["parse_status"] = "needs_review" if issues else "read"

        issues = [role for role, reading in (("assembly", assembly), ("part", part))
                  if reading["status"] not in READ_STATUSES]
        references = {}
        if self.assembly_reference:
            references["assembly"] = self._compare_assembly(page.image, assembly)
            if references["assembly"]["status"] != "agreement":
                issues.append("assembly_reference")
        if self.polling_reference:
            agreement = references.get("assembly") if assembly["status"] == "read" else None
            references["polling_station"] = self.polling_reference.lookup(agreement, part)
        if not sections or any(section["reading"]["status"] not in READ_STATUSES for section in sections):
            issues.append("section")
        if any(box["parse_status"] == "needs_review" for box in boxes):
            issues.append("box")
        layout["elector_parse"] = {
            "status": "needs_review" if issues else "read",
            "issues": issues, "assembly": assembly, "part": part,
        }
        if references:
            layout["elector_parse"]["references"] = references
        return layout, sections, boxes
