"""Audit a matched pair of local matrix runs. Emit JSON, never photo paths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read(root, key):
    return json.loads((root / key / "report.json").read_text("utf8"))


def pixels(root, report, style):
    with Image.open(root / report["id"] / (style + ".png")) as image:
        rgb = np.asarray(image.convert("RGB"))
    assert hashlib.sha256(rgb).hexdigest() == report["results"][style]["pixels_sha256"]
    return rgb


def lab(root, report, style):
    return cv2.cvtColor(pixels(root, report, style).astype("f4") / 255, cv2.COLOR_RGB2Lab)


def endpoints(args, before, after):
    """Count *new* endpoint pixels including small lights missed by the stride."""
    original = pixels(args.before, before, "base").max(axis=2)
    counts = {}
    for style in args.endpoints:
        counts[style] = []
        for root, report in ((args.before, before), (args.after, after)):
            assert style in report["results"], (report["id"], style)
            target = pixels(root, report, style).max(axis=2)
            assert original.shape == target.shape
            counts[style].append(dict(
                clipped=int(np.count_nonzero((original < 255) & (target == 255))),
                black=int(np.count_nonzero((original > 0) & (target == 0)))))
    return counts


def flat_measurements(args, before, after):
    # Reuse exactly the same original pixels in every variant. This measures
    # local variation including real texture. It isn't a sensor noise model.
    original = lab(args.before, before, "base")
    light = cv2.GaussianBlur(original[..., 0], (0, 0), 1.05)
    flat = (light > 8) & (light < 92) & (np.abs(cv2.Laplacian(light, cv2.CV_32F)) < 1.5)

    def residual(frame):
        delta = (frame - cv2.GaussianBlur(frame, (0, 0), 1.05))[flat]
        return float(np.median(np.hypot(delta[:, 1], delta[:, 2])))

    if flat.sum() < 100:
        return None
    result = {"pixels": int(flat.sum()), "base": residual(original)}
    for key in ("auto_documentary", "auto_studio"):
        result[key] = [residual(lab(root, report, key))
                       for root, report in [(args.before, before), (args.after, after)]]
    return result


def exposure_series(before, after):
    """Use fixed measurement regions and compare the same shifted inputs."""
    def reports(root):
        groups = {}
        for path in sorted(root.glob("*/*/report.json")):
            report = json.loads(path.read_text("utf8"))
            key, ev = report["id"], report["input_ev"]
            bracket = groups.setdefault(key, {})
            assert ev not in bracket, (key, ev)
            bracket[ev] = report
        return groups

    def metrics(frames):
        edits = [r["results"] for r in frames]
        looks = [k for k in edits[0] if k.startswith("auto_")]
        assert len(looks) == 6
        controls = [e["balance"]["patch"] for e in edits]
        if any("skin" not in e["base"] for e in edits):
            raise ValueError(f'{frames[0]["id"]} needs at least 100 high-confidence skin samples')
        samples = [[e[k]["skin"] for k in ["balance", *looks]] for e in edits]
        assert len({m["pixels"] for row in samples for m in row}) == 1
        light = np.array([[m["mean_l"] for m in row] for row in samples])
        steps = np.diff(light, axis=0)
        return dict(shadows_range=float(np.ptp([p["shadows"] for p in controls])),
                    largest_balance_step=float(np.abs(steps[:, 0]).max()),
                    minimum_step=float(steps.min()), reversals=int((steps < 0).sum()),
                    steps=steps.size)

    base, candidate = reports(before), reports(after)
    assert base and base.keys() == candidate.keys()
    result = {}
    expected = sorted(next(iter(base.values())))
    for key, old in base.items():
        new = candidate[key]
        levels = sorted(old)
        assert len(levels) > 1 and levels == sorted(new) == expected, key
        for ev in levels:
            for field in ("sha256", "split", "size", "profile", "depth"):
                assert old[ev][field] == new[ev][field] == old[levels[0]][field], (key, ev, field)
            assert old[ev]["results"]["base"] == new[ev]["results"]["base"], (key, ev)
        result[key] = dict(input_ev=levels, before=metrics([old[e] for e in levels]),
                           after=metrics([new[e] for e in levels]))
    return result


def audit(args):
    ids = sorted(path.parent.name for path in args.before.glob("*/report.json"))
    assert ids and ids == sorted(p.parent.name for p in args.after.glob("*/report.json"))
    counts = {group: 0 for group in args.same}
    result = {"exact": counts, "sources": len(ids)}
    for key in ids:
        before, after = read(args.before, key), read(args.after, key)
        assert before["id"] == after["id"] == key
        assert before.get("input_ev") == after.get("input_ev"), key
        for field in ("sha256", "split", "native", "size", "profile", "depth"):
            assert before[field] == after[field], (key, field)
        old, new = before["results"], after["results"]
        assert old["base"]["pixels_sha256"] == new["base"]["pixels_sha256"], key
        for group in counts:
            if group == "legacy":
                names = [k for k, v in old.items() if v["patch"].get("filter_style") == k
                         and not k.startswith("auto_")]
            elif group == "adaptive":
                names = [k for k, v in old.items() if v["patch"].get("filter_style") == k
                         and k.startswith("auto_")]
            elif group == "finish":
                names = [k for k in old if k.endswith(("_clean", "_grain", "_halo", "_paper"))]
            else:
                names = [k for k, v in old.items() if v["patch"].get("film_enabled")
                         and not k.endswith(("_ae", "_clean", "_grain", "_halo", "_paper"))]
            assert len(names) == {"legacy": 16, "film": 6, "finish": 24, "adaptive": 6}[group], (key, group)
            for name in names:
                for field in ("patch", "pixels_sha256"):
                    assert old[name][field] == new[name][field], (key, name, field)
                counts[group] += 1
        if args.flat:
            for name in ("auto_documentary", "auto_studio"):
                assert old[name]["patch"] == new[name]["patch"]
            result.setdefault("flat_ab", {})[key] = flat_measurements(args, before, after)
        if args.endpoints:
            result.setdefault("new_endpoints", {})[key] = endpoints(args, before, after)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--same", nargs="+", choices=["legacy", "film", "finish", "adaptive"], default=[])
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--series", action="store_true",
                        help="Compare exposure subdirectories with --input-ev --sets balance adaptive")
    parser.add_argument("--endpoints", nargs="+", metavar="STYLE",
                        help="Check all pixels for new clipping or black, before then after")
    options = parser.parse_args()
    normal = options.same or options.flat or options.endpoints
    if bool(normal) == options.series:
        parser.error("Use --series alone, or choose --same, --flat or --endpoints")
    result = exposure_series(options.before, options.after) if options.series else audit(options)
    print(json.dumps(result, indent=2, allow_nan=False))
