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

# Lighting varies between the planes of a SpyderCube. Inspect them
# separately. The lower white face on the lit side is clipped, so omit it.
CUBE = {k: [(.562, .424), (.500, .421), (.580, .477)] for k in ("799", "800", "801")}

# Hand-labelled targets. Four mid greys, bright to dark for flat targets.
# Only the second patch goes to the picker. The estimator sees no labels.
GREYS = {
    **CUBE,
    "967": [(.4661, .5746), (.5064, .5746), (.5487, .5746), (.589, .5746)],
    "968": [(.4513, .5937), (.4873, .5937), (.5212, .5937), (.5572, .5937)],
    "1993": [(.3531, .8635), (.4171, .8635), (.481, .8635), (.5427, .8635)],
    "1346": [(.7378, .5873), (.7378, .4984), (.7378, .4095), (.7378, .3238)],
    "1376": [(.8432, .6571), (.8432, .5429), (.8432, .4286), (.8432, .3143)],
    "2238": [(.4328, .581), (.4685, .581), (.5021, .5841), (.5357, .5873)],
    "865": [(.2415, .7651), (.2415, .6921), (.2415, .619), (.2415, .546)],
    "4096": [(.3833, .705), (.46, .705), (.5367, .705), (.6133, .705)],
    # Camera models withheld until the metering algorithm was frozen.
    "880": [(.288, .7371), (.4142, .7371), (.5437, .7371), (.6731, .7371)],
    "1028": [(.4235, .4846), (.4676, .4846), (.5118, .4846), (.5588, .4846)],
    "1090": [(.2161, .7672), (.3806, .7672), (.5258, .7672), (.671, .7672)],
    "1182": [(.3088, .7655), (.4324, .7655), (.5559, .7655), (.6794, .7655)],
    "3012": [(.7529, .6564), (.7529, .5771), (.7529, .4978), (.7529, .4141)],
    "5227": [(.3882, .6814), (.4618, .6814), (.5382, .6814), (.6118, .6814)],
    # Separate camera set. Includes three daylight IT8 targets.
    "1183": [(.3085, .7346), (.4336, .7346), (.5559, .7346), (.6837, .7346)],
    "1430": [(.3357, .7147), (.4163, .7147), (.4964, .7147), (.5764, .7147)],
    "1431": [(.2991, .7103), (.3847, .7103), (.4691, .7103), (.5548, .7103)],
    "1432": [(.3457, .7404), (.4275, .7404), (.5092, .7404), (.5909, .7404)],
    "4731": [(.4864, .8012), (.537, .8012), (.5881, .8012), (.6409, .8012)],
}


def estimate(doc):
    from qingying import raw_balance
    try:
        return raw_balance.automatic(doc)
    except ValueError as exc:
        if "缺少可靠" not in str(exc):
            raise
        return {}, 0.


def patches(key, rgb):
    h, w = rgb.shape[:2]
    greys = []
    for u, v in GREYS[key]:
        x, y = round(u * (w - 1)), round(v * (h - 1))
        greys.append(np.median(rgb[y - 7:y + 8, x - 7:x + 8], axis=(0, 1)) * 255.)
    if key not in CUBE and np.any(np.diff(np.mean(greys, axis=1)) >= 0):
        raise ValueError(f"Check target coordinates and tone order on {key}")
    return np.array(greys), float(np.ptp(greys, axis=1).mean())


def stress(key, doc):
    """A sensitivity test, not evidence of additional scenes or illuminants."""
    from qingying import engine
    casts = [(15, 5), (25, -5), (30, 0), (0, 25), (45, 12)]
    trials = [(s*t, s*g, 0.) for t, g in casts for s in (1, -1)]
    trials.extend((0, 0, ev) for ev in (-.5, -.25, -.1, .1, .25, .5))
    for temperature, tint, ev in trials:
        # Apply the editor's relative gain axes to the as-shot linear frame.
        # Do this before reduction so highlights clip as a group is brightened.
        gains = np.exp(np.array([.003*temperature, -.003*tint, -.003*temperature], dtype="f4"))
        gains *= 2.**ev / float(gains @ engine._LUMA)
        linear = doc.rgb * gains
        np.minimum(linear, 1., out=linear)
        frame = engine.Document("", linear, metadata=doc.metadata.copy())
        patch, confidence = estimate(frame)
        _, before = patches(key, engine.render(frame, {}))
        _, after = patches(key, engine.render(frame, patch))
        yield dict(input=[temperature, tint, ev], params=patch, confidence=confidence,
                   before=before, after=after)


def stress_summary(reports):
    shifts, exposures, spans = [], [], []
    for report in reports:
        edits = [report["results"]["automatic"]["params"]]
        for trial in report["stress"]:
            is_ev = trial["input"][2] != 0.
            if is_ev:
                edits.append(trial["params"])
            (exposures if is_ev else shifts).append((trial["before"], trial["after"]))
        spans.append(np.ptp([[e.get("temperature", 0.), e.get("tint", 0.)] for e in edits], axis=0))
    for label, values in (("gain", shifts), ("exposure", exposures)):
        before, after = np.array(values).T
        print(label, len(values), "mean spreads", round(before.mean(), 3), round(after.mean(), 3),
              "improved", (before - after > .1).sum(), "worse", (after - before > .1).sum(),
              "largest increase", round(max(0., (after - before).max()), 3))
    print("Temperature and tint ranges across exposures, mean", np.mean(spans, axis=0),
          "max", np.max(spans, axis=0))


def measure(row, args):
    from qingying import engine, raw_balance
    path = args.sources / row["file"]
    key = row["id"]
    doc = engine.load_document(path) if args.native else engine.load_proxy(path, 1800)
    if doc.source_hash != row["sha256"]:
        raise ValueError(f"Unexpected digest for {key}")
    out = args.out / key
    out.mkdir()
    results = {}
    patch, confidence = estimate(doc)
    picked = raw_balance.neutral_patch(doc, GREYS[key][1], 15)
    for name, values in (("base", {}), ("automatic", patch), ("picked", picked)):
        rgb = engine.render(doc, values)
        greys, spread = patches(key, rgb)
        results[name] = dict(params=values, grey_rgb=greys.tolist(), spread=spread)
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(
            out / (name + ".png"), icc_profile=engine.SRGB_ICC, compress_level=2)
        del rgb
    report = dict(id=key, sha256=doc.source_hash, native=args.native, confidence=confidence,
                  kelvin=doc.metadata.get("camera_wb_kelvin"), results=results)
    if args.stress:
        report["stress"] = list(stress(key, doc))
    if engine.hash_file(path) != row["sha256"]:
        raise ValueError(f"Source changed on {key}")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
    print(key, *(round(r["spread"], 2) for r in results.values()), patch, picked, flush=True)
    return report


def main():
    args = arguments(charts=True)
    os.environ.update(QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu")
    sys.path.insert(0, str(args.app.resolve()))
    with Path(__file__).with_name("sources.csv").open(encoding="utf8", newline="") as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream) if r["split"] == args.split}
    args.out.mkdir(parents=True)
    reports = [measure(rows[key], args) for key in (args.ids or rows)]
    if args.stress:
        stress_summary(reports)


if __name__ == "__main__":
    main()
