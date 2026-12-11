"""Command-line interface for unroll — ECI Electoral Roll Cover & Elector Parser."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory

from . import __version__

ECI_FILENAME = re.compile(
    r"(\d{4})-[A-Z-]+-([SU]\d{2})-(\d+)-[^-]+-Revision\d+-([A-Z]+)-(\d+)-WI\.pdf$",
    re.IGNORECASE,
)


def _expand_inputs(paths):
    """Expand files and directories into an ordered list of PDFs and images."""
    from .document import IMAGE_SUFFIXES

    supported = {".pdf", *IMAGE_SUFFIXES}
    expanded = []
    for path in paths:
        if path.is_dir():
            expanded.extend(
                sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in supported)
            )
        else:
            expanded.append(path)
    if not expanded:
        raise ValueError("No supported PDF or image files found in the supplied inputs")
    return expanded


def _flatten_cover_row(record):
    """Flatten a cover JSON record into a single CSV-ready dictionary."""
    fields = record.get("fields", {})

    def val(role):
        entry = fields.get(role)
        if not isinstance(entry, dict):
            return ""
        v = entry.get("value")
        if isinstance(v, dict):
            if "number" in v and "name" in v:
                return f"{v['number']} - {v['name']}"
            if "entries" in v:
                return " | ".join(
                    f"{e['number']}-{' '.join(e['lines'])}" for e in v["entries"]
                )
            return json.dumps(v, ensure_ascii=False)
        return "" if v is None else str(v)

    assembly = fields.get("assembly", {}).get("value") if isinstance(fields.get("assembly"), dict) else None
    parliament = fields.get("parliamentary", {}).get("value") if isinstance(fields.get("parliamentary"), dict) else None
    station = fields.get("polling_station_name", {}).get("value") if isinstance(fields.get("polling_station_name"), dict) else None
    return {
        "source": record.get("source", ""),
        "source_sha256": record.get("source_sha256", ""),
        "status": record.get("status", ""),
        "language": record.get("language", ""),
        "script": record.get("script", ""),
        "counts_status": record.get("counts_status", ""),
        "ac_number": assembly.get("number", "") if isinstance(assembly, dict) else "",
        "ac_name": assembly.get("name", "") if isinstance(assembly, dict) else "",
        "pc_number": parliament.get("number", "") if isinstance(parliament, dict) else "",
        "pc_name": parliament.get("name", "") if isinstance(parliament, dict) else "",
        "part_number": val("part_number"),
        "revision_year": val("revision_year"),
        "qualifying_date": val("qualifying_date"),
        "revision_date": val("revision_date"),
        "station_number": station.get("number", "") if isinstance(station, dict) else "",
        "station_name": station.get("name", "") if isinstance(station, dict) else val("polling_station_name"),
        "station_address": val("polling_station_address"),
        "main_town_village": val("main_town_village"),
        "ward": val("ward"),
        "post_office": val("post_office"),
        "police_station": val("police_station"),
        "subdistrict": val("subdistrict"),
        "district": val("district"),
        "pin_code": val("pin_code"),
        "included_sections": val("included_sections"),
        "starting_serial": val("starting_serial"),
        "ending_serial": val("ending_serial"),
        "male": val("male"),
        "female": val("female"),
        "third_gender": val("third_gender"),
        "total": val("total"),
        "elector_total_ok": record.get("checks", {}).get("elector_total", ""),
        "identity_check": (record.get("identity_check") or {}).get("status", ""),
        "layout_ms": (record.get("timings_ms") or {}).get("layout", ""),
        "read_ms": (record.get("timings_ms") or {}).get("read", ""),
    }


def _write_records(inputs, destination, elector_parser=None):
    from .document import open_pages
    from .layout import detect_layout

    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".unroll-", dir=destination.parent) as staging:
        output = Path(staging) / "output"
        output.mkdir()
        names = ("pages", "boxes", "sections") if elector_parser else ("pages", "boxes")
        with ExitStack() as stack:
            source_id, unit, pages = stack.enter_context(open_pages(inputs))
            streams = {
                name: stack.enter_context((output / f"{name}.jsonl").open("w", encoding="utf-8"))
                for name in names
            }
            page_types = Counter()
            page_statuses = Counter()
            box_statuses = Counter()
            section_types = Counter()
            section_statuses = Counter()
            reference_statuses = {}
            station_statuses = Counter()
            for page in pages:
                if elector_parser:
                    record, sections, boxes = elector_parser.parse(page, source_id, unit)
                    parsed = record["elector_parse"]
                    page_statuses[parsed["status"]] += 1
                    for role, reference in parsed.get("references", {}).items():
                        reference_statuses.setdefault(role, Counter())[reference["status"]] += 1
                    if station := record.get("polling_station"):
                        station_statuses[station["status"]] += 1
                    section_types.update(section["kind"] for section in sections)
                    section_statuses.update(section["reading"]["status"] for section in sections)
                    box_statuses.update(box["parse_status"] for box in boxes)
                    for section in sections:
                        streams["sections"].write(json.dumps(section, ensure_ascii=False) + "\n")
                else:
                    record, boxes = detect_layout(page, source_id, unit)
                page_types[record["page_type"]] += 1
                streams["pages"].write(json.dumps(record, ensure_ascii=False) + "\n")
                for box in boxes:
                    streams["boxes"].write(json.dumps(box, ensure_ascii=False) + "\n")
            if elector_parser:
                manifest = {
                    "schema_version": 1, "source_sha256": source_id, "language": "en",
                    "page_types": page_types, "page_statuses": page_statuses, "box_statuses": box_statuses,
                    "section_types": section_types, "section_statuses": section_statuses,
                    **elector_parser.models,
                }
                if reference_statuses:
                    manifest["reference_statuses"] = reference_statuses
                if station_statuses:
                    manifest["polling_station_statuses"] = station_statuses
                (output / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(output, destination)


def main(argv=None):
    args_list = sys.argv[1:] if argv is None else list(argv)
    if args_list and args_list[0] == "download-models":
        from .model_hub import main as hub_main
        hub_main(args_list[1:])
        return
    if args_list and args_list[0] == "download-sources":
        from .entity_sources import main as src_main
        sys.argv = ["unroll download-sources", *args_list[1:]]
        src_main()
        return
    if args_list and args_list[0] == "fetch-rolls":
        from .download import main as dl_main
        dl_main(args_list[1:])
        return

    parser = argparse.ArgumentParser(prog="unroll", description="Indian ECI Electoral Roll Parser")
    parser.add_argument("--version", action="version", version=f"unroll {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("download-models", help="download ONNX/language/NER models from HuggingFace")
    subcommands.add_parser("download-sources", help="download public training datasets (Naamapadam, Aksharantar, GeoNames)")
    subcommands.add_parser("fetch-rolls", help="download public ECI rolls or restore Dataverse datasets")

    layout = subcommands.add_parser("layout", help="locate fields without reading variable text")
    electors = subcommands.add_parser("parse", help="read English elector pages, sections, and boxes")
    for command in (layout, electors):
        command.add_argument("input", type=Path, nargs="+", help="one PDF or an ordered list of images")
        command.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    mode = electors.add_mutually_exclusive_group()
    mode.add_argument("--word-ranker", type=Path, help="use a specific trained English word ranker")
    mode.add_argument("--primary-only", action="store_true", help="use the smallest visual reader for box values")
    mode.add_argument("--visual-model", type=Path, help="use a trained English visual model directory")
    electors.add_argument("--header-ocr", action="store_true", help="use Tesseract on unresolved heading crops")
    electors.add_argument("--assembly-reference", type=Path, help="path to an assembly.sqlite reference index")
    electors.add_argument("--reference-state", help="state name in the assembly index")
    electors.add_argument("--polling-reference", type=Path, help="check ECI part IDs in polling-places.sqlite")
    electors.add_argument("--roll-publication", help="exact ECI publication ID for the input roll")
    electors.add_argument("--booth-model", type=Path, help="read station name and address on supported English covers")

    cover = subcommands.add_parser("cover", help="read Page 1 (cover) of roll PDFs, cover images, or directories")
    cover.add_argument("input", type=Path, nargs="+", help="PDFs, images, or directories containing rolls/covers")
    cover.add_argument("--language", default="auto", help="cover language: auto, en, hi, gu, or custom profile key")
    cover.add_argument("--profile-dir", type=Path, default=None, help="custom cover profile directory")
    cover.add_argument("--layout-only", action="store_true", help="stop after checking geometry and fixed labels")
    cover.add_argument("--booth-model", type=str, default=None, help="state booth language pack path or HF filename")
    cover.add_argument("--entity-model", type=str, default=None, help="native NER pack path or HF filename")
    cover.add_argument("--state", type=str, default=None, help="optional expected state code/name metadata")
    cover.add_argument("--ac", type=int, default=None, help="optional expected Assembly Constituency number")
    cover.add_argument("--pc", type=int, default=None, help="optional expected Parliamentary Constituency number")
    cover.add_argument("--part", type=int, default=None, help="optional expected Part number")
    cover.add_argument("--publication", type=str, default=None, help="optional ECI publication ID metadata")
    cover.add_argument("--infer-filename-meta", action="store_true", help="extract AC/part/state from standard ECI PDF filenames")
    cover.add_argument("--out", type=Path, default=None, help="optional output file path (stdout if omitted)")
    cover.add_argument("--format", choices=["jsonl", "csv"], default="jsonl", help="output format (default: jsonl)")

    booth = subcommands.add_parser("read-booth", help="read a station-name or address crop")
    booth.add_argument("input", type=Path, help="cropped image or cover PDF")
    booth.add_argument("--booth-model", type=str, required=True, help="state language pack path or HF filename")
    booth.add_argument("--role", choices=["name", "address", "both"], required=True)
    booth.add_argument("--page", type=int, default=1, help="one-based source PDF page")
    booth.add_argument("--bbox", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                       help="normalized field bounds on the displayed page")

    arguments = parser.parse_args(args_list)
    import cv2

    cv2.setNumThreads(1)
    try:
        if arguments.command == "cover":
            from .cover import CoverReader, check_identity
            from .document import open_pages

            if arguments.layout_only and (arguments.booth_model or arguments.entity_model):
                parser.error("Context models require value reading")
            inputs = _expand_inputs(arguments.input)
            reader = CoverReader(
                arguments.language,
                booth_model=arguments.booth_model,
                entity_model=arguments.entity_model,
                profile_dir=arguments.profile_dir,
            )
            records = []
            for path in inputs:
                with open_pages([path]) as (digest, _, pages):
                    page = next(pages, None)
                    if page is None:
                        raise ValueError(f"No first page in {path}")
                    result = reader.read(page.image, layout_only=arguments.layout_only)
                record = {
                    "schema_version": 1,
                    "source": path.name,
                    "source_sha256": digest,
                    "page_index": 0,
                    **result,
                }
                meta = {}
                if arguments.infer_filename_meta:
                    m = ECI_FILENAME.search(path.name)
                    if m:
                        meta.update(year=int(m[1]), state=m[2], ac=int(m[3]), lang_code=m[4], part=int(m[5]))
                for key in ("state", "ac", "pc", "part", "publication"):
                    val = getattr(arguments, key)
                    if val is not None:
                        meta[key] = val
                if meta:
                    record["input_metadata"] = meta
                    identity = check_identity(
                        record, ac=meta.get("ac"), pc=meta.get("pc"), part=meta.get("part")
                    )
                    if identity is not None:
                        record["identity_check"] = identity
                records.append(record)

            if arguments.format == "csv":
                rows = [_flatten_cover_row(r) for r in records]
                fieldnames = list(rows[0].keys()) if rows else []
                if arguments.out:
                    arguments.out.parent.mkdir(parents=True, exist_ok=True)
                    with arguments.out.open("w", encoding="utf-8-sig", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                else:
                    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
            else:
                lines = [json.dumps(r, ensure_ascii=False) for r in records]
                if arguments.out:
                    arguments.out.parent.mkdir(parents=True, exist_ok=True)
                    arguments.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
                else:
                    for line in lines:
                        print(line)
            return

        if arguments.command == "read-booth":
            from .booth_reader import BoothReader, read_image
            from .document import open_pages
            from .layout import locate_station_fields

            is_pdf = arguments.input.suffix.casefold() == ".pdf"
            if arguments.role == "both" and (not is_pdf or arguments.bbox):
                parser.error("Use --role both on a PDF cover without --bbox")
            reader = BoothReader(arguments.booth_model)
            role = f"polling_station_{arguments.role}"
            bbox = arguments.bbox
            if is_pdf:
                if arguments.page < 1:
                    parser.error("Use a positive page number for a PDF")
                with open_pages([arguments.input]) as (_, _, pages):
                    page = next((page for page in pages if page.index + 1 == arguments.page), None)
                    if page is None:
                        parser.error("Page is past the end of the PDF")
                    image = page.image
                if arguments.role == "both":
                    print(json.dumps(reader.read_cover(image), ensure_ascii=False))
                    return
                if bbox is None:
                    bbox = locate_station_fields(image, reader.script).get(role)
                    if bbox is None:
                        raise ValueError("Could not locate this field on the page. Supply --bbox for the field")
            else:
                image = read_image(arguments.input)
                bbox = bbox or [0, 0, 1, 1]
            print(json.dumps(reader.read(image, bbox, role), ensure_ascii=False))
            return

        elector_parser = None
        if arguments.command == "parse":
            from .electors import EnglishElectorParser
            from .roll_reference import AssemblyReference, PollingReference

            if arguments.word_ranker and not arguments.word_ranker.is_file():
                raise ValueError(f"Cannot open word ranker: {arguments.word_ranker}")
            if bool(arguments.assembly_reference) != bool(arguments.reference_state):
                parser.error("Use --assembly-reference and --reference-state together")
            if bool(arguments.polling_reference) != bool(arguments.roll_publication):
                parser.error("Use --polling-reference and --roll-publication together")
            if arguments.polling_reference and not arguments.assembly_reference:
                parser.error("Use an assembly reference with the polling-station reference")
            assembly = polling = None
            if arguments.assembly_reference:
                assembly = AssemblyReference(arguments.assembly_reference, arguments.reference_state)
            if arguments.polling_reference:
                polling = PollingReference(
                    arguments.polling_reference, arguments.reference_state, arguments.roll_publication,
                )
            elector_parser = EnglishElectorParser(
                arguments.word_ranker, primary_only=arguments.primary_only, header_ocr=arguments.header_ocr,
                assembly_reference=assembly, polling_reference=polling,
                booth_model=arguments.booth_model,
                visual_model=arguments.visual_model,
            )
        _write_records(arguments.input, arguments.out, elector_parser)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"unroll: {error}\n")


if __name__ == "__main__":
    main()
