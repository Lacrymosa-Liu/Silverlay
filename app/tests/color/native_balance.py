"""Meter the editor proxy, then check every full-resolution pixel before encoding."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[2]


def peak(rgb):
    # Keep one channel instead of two entire native RGB renders. Quantizing
    # max(R,G,B) is equivalent to taking the maximum after rounding.
    out = np.maximum(rgb[..., 0], rgb[..., 1])
    np.maximum(out, rgb[..., 2], out=out)
    return out


def endpoints(original, edited, depth):
    maximum = 2**depth - 1
    black = white = 0
    position = None
    for top in range(0, len(original), 256):
        band = slice(top, top + 256)
        before = np.rint(original[band] * maximum)
        after = np.rint(edited[band] * maximum)
        black += int(np.count_nonzero((before > 0) & (after == 0)))
        clipped = (before < maximum) & (after == maximum)
        white += int(np.count_nonzero(clipped))
        if white and position is None:
            y, x = divmod(int(clipped.argmax()), clipped.shape[1])
            position = [x, top + y]
    return dict(new_black=black, new_peak=white, first_peak_xy=position)


def measure(args, row):
    from qingying import analysis, engine

    path = args.sources / row["file"]
    preview = engine.load_proxy(path, 1800)
    if preview.source_hash != row["sha256"]:
        raise ValueError(f"Source digest mismatch on {row['id']}")
    patch = analysis.analyze_document(
        preview, intent="balance", strength=85, include_face=False, include_scene=False,
        include_hair=False, include_detail=args.detail)["patch"]
    original = engine.load_document(path)
    if original.source_hash != preview.source_hash:
        raise ValueError("Source changed while metering")
    before = peak(engine.render(original, {}))
    after = peak(engine.render(original, patch))
    return dict(id=row["id"], split=row["split"], sha256=original.source_hash,
                preview=[preview.width, preview.height], native=[original.width, original.height],
                original_peak_sha256=hashlib.sha256(before).hexdigest(),
                detail=args.detail, strength=85, patch=patch,
                endpoints={depth: endpoints(before, after, depth) for depth in (8, 16)})


def arguments(description, configure):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--app", type=Path, default=APP)
    configure(parser)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", nargs="+", help="One or more splits from sources.csv")
    group.add_argument("--ids", nargs="+", help="Specific IDs from sources.csv")
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in (APP.parent, args.app.parent)):
        parser.error("Keep test outputs outside Git")
    field = "split" if args.split else "id"
    requested = set(args.split or args.ids)
    with Path(__file__).with_name("sources.csv").open(encoding="utf8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r[field] in requested]
    if {r[field] for r in rows} != requested:
        parser.error("Unknown source or split")
    os.environ.update(QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu")
    sys.path.insert(0, str(args.app.resolve()))
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True)
    return args, rows


def main():
    def configure(parser):
        parser.add_argument("--detail", action="store_true", help="Include the independent detail pass")

    args, rows = arguments(__doc__, configure)
    for row in rows:
        report = measure(args, row)
        target = args.out / (row["id"] + ".json")
        target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(row["id"], report["endpoints"], flush=True)


if __name__ == "__main__":
    main()
