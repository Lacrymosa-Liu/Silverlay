"""Render the whole photo, keep a 1:1 window and check both quantization depths."""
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
from PIL import Image

from matrix import recipes
from native_balance import APP, endpoints, peak


def measure(rgb, window, flat, folder, name):
    from qingying import engine

    x, y, w, h = window
    crop = rgb[y:y + h, x:x + w]
    encoded = np.rint(crop * 255).astype(np.uint8)
    Image.fromarray(encoded).save(folder / (name + ".png"), icc_profile=engine.SRGB_ICC)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2Lab)
    light = lab[..., 0]
    smooth = cv2.GaussianBlur(lab, (0, 0), 1.05)
    if flat is None:
        # Keep identical locations in all versions. This residual includes
        # any fine texture. It is not a ground-truth noise estimate.
        curvature = cv2.Laplacian(smooth[..., 0], cv2.CV_32F)
        flat = (np.abs(curvature) < 1.5) & (light > 4) & (light < 89)
    residual = (lab - smooth)[flat]
    stats = dict(pixels_sha256=hashlib.sha256(encoded).hexdigest(),
                 mean_l=float(light.mean()), median_chroma=float(np.median(np.hypot(lab[..., 1], lab[..., 2]))))
    if len(residual):
        stats.update(median_l_residual=float(np.median(np.abs(residual[:, 0]))),
                     median_ab_residual=float(np.median(np.hypot(residual[:, 1], residual[:, 2]))))
    return stats, flat


def check(args, row, u, v):
    from qingying import engine

    doc = engine.load_document(args.sources / row["file"])
    if doc.source_hash != row["sha256"]:
        raise ValueError(f"Unexpected source digest for {row['id']}")
    folder = args.out / row["id"]
    folder.mkdir()
    x = int(max(0, min(doc.width - 440, doc.width * u - 220)))
    y = int(max(0, min(doc.height - 320, doc.height * v - 160)))
    window = [x, y, min(440, doc.width), min(320, doc.height)]
    looks = dict(recipes(args, doc))
    if args.only and set(args.only) - looks.keys():
        raise ValueError(f"Unknown recipes in --only. Available {list(looks)}")
    flat, before, results = None, None, {}
    for name, patch in looks.items():
        if args.only and name != "base" and name not in args.only:
            continue
        rgb = engine.render(doc, patch)
        stats, flat = measure(rgb, window, flat, folder, name)
        values = peak(rgb)
        del rgb
        if name == "base":
            before = values
        else:
            stats["endpoints"] = {d: endpoints(before, values, d) for d in (8, 16)}
        results[name] = dict(patch=patch, **stats)
    report = dict(id=row["id"], split=row["split"], sha256=doc.source_hash,
                  native=[doc.width, doc.height], window=window, measured_pixels=int(flat.sum()),
                  original_peak_sha256=hashlib.sha256(before).hexdigest(), results=results)
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
    print(row["id"], window, len(results), "renders", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--app", type=Path, default=APP)
    parser.add_argument("--site", nargs=3, metavar=("ID", "X", "Y"), action="append", required=True,
                        help="Source ID and fractional centre in the oriented photo. Repeat for more photos.")
    parser.add_argument("--sets", nargs="+", choices=("adaptive", "film", "film_meter", "finish"),
                        default=["adaptive"])
    parser.add_argument("--only", nargs="+", help="Subset of named recipes, in addition to the original")
    parser.add_argument("--amount", type=int, choices=range(101), default=80, metavar="0..100")
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in (APP.parent, args.app.parent)):
        parser.error("Keep comparison outputs outside Git")
    with Path(__file__).with_name("sources.csv").open(encoding="utf8", newline="") as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream)}
    try:
        sites = {key: (float(x), float(y)) for key, x, y in args.site}
    except ValueError:
        parser.error("Coordinates must be numbers between 0 and 1")
    if len(sites) != len(args.site) or sites.keys() - rows.keys():
        parser.error("Use each ID from sources.csv at most once")
    if not all(0 <= value <= 1 for pos in sites.values() for value in pos):
        parser.error("Coordinates must be between 0 and 1")
    os.environ.update(QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu")
    sys.path.insert(0, str(args.app.resolve()))
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True)
    for key, pos in sites.items():
        check(args, rows[key], *pos)


if __name__ == "__main__":
    main()
