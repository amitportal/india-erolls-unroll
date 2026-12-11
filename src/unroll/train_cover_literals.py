"""Extract fixed-label prototypes from source-verified, annotated covers."""

from argparse import ArgumentParser
import json
from pathlib import Path

import cv2

from .document import open_pages


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--profile", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("pdf", type=Path, nargs="+")
    args = cli.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    sources = {}
    for path in args.pdf:
        with open_pages([path]) as (digest, _, pages):
            sources[digest] = next(pages).image
    images = {}
    for key, label in profile["literals"].items():
        source = profile["sources"][label.get("source", 0)]
        image = sources.get(source["sha256"])
        if image is None:
            cli.error(f"Supply the exact source PDF for {source['file']}")
        x0, y0, x1, y1 = label["bbox"]
        if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
            cli.error(f"Invalid crop coordinates for {key}")
        crop = image[y0:y1, x0:x1]
        if crop.std() < 5:
            cli.error(f"Empty prototype for {key}")
        images[key] = crop
    args.out.mkdir(parents=True, exist_ok=True)
    for key, image in images.items():
        if not cv2.imwrite(str(args.out / f"{key}.png"), image):
            raise OSError(f"Could not write prototype for {key}")


if __name__ == "__main__":
    main()
