"""Read booth vocabulary from saved station tables."""

from hashlib import sha256
from html.parser import HTMLParser
import json
import re
from urllib.parse import urlsplit


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.table = None
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in ("th", "td") and self.row is not None:
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.tables.append(self.table)
            self.table = self.row = self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def _names(html):
    parser = _Tables()
    parser.feed(html)
    names = []
    for table in parser.tables:
        column = None
        for row in table:
            headings = [column.casefold() for column in row]
            if headings == ["polling station", "polling station location"]:
                column = "erms"
                continue
            if column == "erms":
                if len(row) == 2 and row[0]:
                    name = re.sub(r"^\d+\s*-\s*", "", row[0])
                    names.extend(value for value in (name, row[1]) if value)
                continue
            if "polling booth name and address" in headings:
                column = headings.index("polling booth name and address")
            elif "address of polling station" in headings:
                column = headings.index("address of polling station")
            elif "polling station" in headings and any(header.startswith("polling station no") for header in headings):
                column = headings.index("polling station")
            elif "polling booth area" in headings and "address" in headings:
                column = headings.index("address")
            elif column is not None and column < len(row) and row[column]:
                names.append(row[column])
    return names


def _pdf_names(raw):
    import pymupdf

    names = []
    with pymupdf.open(stream=raw, filetype="pdf") as document:
        for page in document:
            if not page.get_text().strip():
                continue
            for table in page.find_tables().tables:
                headers = [" ".join((header or "").casefold().split()) for header in table.header.names]
                column = next((i for i, header in enumerate(headers)
                               if header.startswith(("building in which", "address of polling station"))), None)
                if column is not None:
                    names.extend(row[column] for row in table.extract()[1:] if row[column])
    return names


def website_names(manifest, state):
    """Yield the provenance and name/address strings of each saved source page."""
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    for entry in entries:
        if entry["state"].casefold().strip() != state:
            continue
        url = urlsplit(entry["url"])
        if url.scheme != "https" or not url.hostname:
            raise ValueError("Use the HTTPS source URL of the saved table")
        kinds = {"html", "pdf"} & entry.keys()
        if len(kinds) != 1:
            raise ValueError("Provide one saved HTML or PDF path for a station table")
        kind = kinds.pop()
        path = manifest.parent / entry[kind]
        raw = path.read_bytes()
        names = _names(raw.decode("utf-8-sig")) if kind == "html" else _pdf_names(raw)
        if not names:
            raise ValueError(f"No station names or addresses in {path}; use a constituency table")
        yield {
            "url": entry["url"], "year": entry.get("year"), "format": kind,
            "sha256": sha256(raw).hexdigest(), "observations": len(names),
        }, names
