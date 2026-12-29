"""Measure selected RAW grey scales with Auto WB and the editor's neutral picker."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from matrix import arguments

# Hand-labelled development targets. Four mid greys, bright to dark. Only
# the second patch goes to the manual picker. The estimator sees no labels.
GREYS = {
    "967": [(.4661, .5746), (.5064, .5746), (.5487, .5746), (.589, .5746)],
    "968": [(.4513, .5937), (.4873, .5937), (.5212, .5937), (.5572, .5937)],
    "1993": [(.3531, .8635), (.4171, .8635), (.481, .8635), (.5427, .8635)],
    "1346": [(.7378, .5873), (.7378, .4984), (.7378, .4095), (.7378, .3238)],
    "1376": [(.8432, .6571), (.8432, .5429), (.8432, .4286), (.8432, .3143)],
    "2238": [(.4328, .581), (.4685, .581), (.5021, .5841), (.5357, .5873)],
    "865": [(.2415, .7651), (.2415, .6921), (.2415, .619), (.2415, .546)],
    "4096": [(.3833, .705), (.46, .705), (.5367, .705), (.6133, .705)],
}


def measure(row, args):
    from qingying import engine, raw_balance
    path = args.sources / row["file"]
    key = row["id"]
    doc = engine.load_document(path) if args.native else engine.load_proxy(path, 1800)
    if doc.source_hash != row["sha256"]:
        raise ValueError(f"Unexpected digest for {key}")
    out = args.out / key
    out.mkdir()
    results, patch = {}, {}
    confidence = 0.
    try:
        patch, confidence = raw_balance.automatic(doc)
    except ValueError as exc:
        if "缺少可靠" not in str(exc):
            raise
    picked = raw_balance.neutral_patch(doc, GREYS[key][1], 15)
    for name, values in (("base", {}), ("automatic", patch), ("picked", picked)):
        rgb = engine.render(doc, values)
        greys = []
        for u, v in GREYS[key]:
            x, y = round(u * (doc.width - 1)), round(v * (doc.height - 1))
            greys.append(np.median(rgb[y - 7:y + 8, x - 7:x + 8], axis=(0, 1)) * 255.)
        if np.any(np.diff(np.mean(greys, axis=1)) >= 0):
            raise ValueError(f"Check target coordinates and tone order on {key}")
        results[name] = dict(params=values, grey_rgb=np.array(greys).tolist(),
                             spread=float(np.ptp(greys, axis=1).mean()))
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(
            out / (name + ".png"), icc_profile=engine.SRGB_ICC, compress_level=2)
        del rgb
    if engine.hash_file(path) != row["sha256"]:
        raise ValueError(f"Source changed on {key}")
    report = dict(id=key, sha256=doc.source_hash, native=args.native, confidence=confidence,
                  kelvin=doc.metadata.get("camera_wb_kelvin"), results=results)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
    print(key, *(round(r["spread"], 2) for r in results.values()), patch, picked, flush=True)


def main():
    args = arguments(charts=True)
    os.environ.update(QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu")
    sys.path.insert(0, str(args.app.resolve()))
    with Path(__file__).with_name("sources.csv").open(encoding="utf8", newline="") as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream) if r["split"] == "chart"}
    args.out.mkdir(parents=True)
    for key in (args.ids or GREYS):
        measure(rows[key], args)


if __name__ == "__main__":
    main()
