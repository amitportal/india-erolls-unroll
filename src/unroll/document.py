"""Load source pages into the coordinate system used by the layout reader."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import cv2
import numpy as np
import pymupdf


WIDTH = 960
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


@dataclass(frozen=True)
class Page:
    index: int
    image: np.ndarray
    source_size: tuple[float, float]
    rotation: int = 0
    source_to_display: tuple[float, ...] = (1, 0, 0, 1, 0, 0)


def _checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _pdf_pages(document):
    for page in document:
        scale = (WIDTH - 0.1) / page.rect.width
        raster = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY)
        image = np.frombuffer(raster.samples, np.uint8).reshape(raster.height, raster.width)
        yield Page(page.number, image, (page.cropbox.width, page.cropbox.height),
                   page.rotation, tuple(page.rotation_matrix))


def _image_pages(paths):
    for index, path in enumerate(paths):
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION) if data.size else None
        if image is None:
            raise ValueError(f"Cannot decode image {path}")
        height, width = image.shape
        interpolation = cv2.INTER_AREA if width > WIDTH else cv2.INTER_LINEAR
        resized = cv2.resize(image, (WIDTH, max(1, round(height * WIDTH / width))), interpolation=interpolation)
        yield Page(index, resized, (width, height))


@contextmanager
def open_pages(paths):
    """Yield a source checksum, source unit, and lazy page iterator."""
    if len(paths) == 1 and paths[0].suffix.lower() == ".pdf":
        with pymupdf.open(paths[0]) as document:
            yield _checksum(paths[0]), "pt", _pdf_pages(document)
        return
    if not paths or any(path.suffix.lower() not in IMAGE_SUFFIXES for path in paths):
        raise ValueError("Supply one PDF or an ordered list of images")
    digests = [_checksum(path) for path in paths]
    source = digests[0] if len(digests) == 1 else sha256("\n".join(digests).encode("ascii")).hexdigest()
    yield source, "px", _image_pages(paths)
