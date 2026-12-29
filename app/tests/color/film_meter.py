"""Measure opt-in CPU film exposure through framing and EV changes on local photos."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from native_balance import arguments


def crops(linear, fraction):
    height, width = linear.shape[:2]
    dx = max(1, round(fraction * width))
    dy = max(1, round(fraction * height))
    return dict(left=linear[:, dx:], right=linear[:, :-dx],
                top=linear[dy:], bottom=linear[:-dy])


def measure(args, row):
    from qingying import engine, film_cpu

    source = engine.load_proxy(args.sources / row["file"], 1800)
    if source.source_hash != row["sha256"] or source.alpha is not None:
        raise ValueError(f"Expected a verified opaque source for {row['id']}")
    doc = engine.prepare_preview(source, args.edge)
    linear = doc.rgb
    meter = film_cpu.exposure_ev
    original = meter(linear)
    # Trim only one edge at a time. Leave the other three in place and
    # let the meter resize its own input exactly as in CPU film rendering.
    trims = {}
    for percent in (.5, 1., 2., 4.):
        trims[f"{percent:g}"] = {name: meter(frame) - original
                                for name, frame in crops(linear, percent / 100).items()}
    # The global exposure slider precedes the stock and does not clamp
    # to white. A separately simulated camera input *does* clip at white.
    # Neither sweep includes the optional film trim, which follows AE.
    sweeps = {}
    for name in ("slider", "clipped"):
        effective = []
        for tick in range(-10, 11):
            ev = tick * .1
            adjusted = linear * (2. ** ev)
            if name == "clipped":
                np.minimum(adjusted, 1., out=adjusted)
            effective.append(meter(adjusted) + ev)
        sweeps[name] = dict(effective_ev=effective, min_step=float(np.diff(effective).min()))
    return dict(id=row["id"], split=row["split"], sha256=source.source_hash,
                linear_sha256=hashlib.sha256(np.ascontiguousarray(linear)).hexdigest(),
                size=[doc.width, doc.height], auto_ev=original, trim_delta_ev=trims, sweeps=sweeps)


def summarize(reports):
    for percent in ("0.5", "1", "2", "4"):
        shifts = [max(map(abs, r["trim_delta_ev"][percent].values())) for r in reports]
        median, p90, largest = np.percentile(shifts, [50, 90, 100])
        worst = reports[np.argmax(shifts)]["id"]
        print(f"{percent}% trim |EV| median {median:.4f}, p90 {p90:.4f}, max {largest:.4f} ({worst})")
    for name in ("slider", "clipped"):
        steps = np.diff([r["sweeps"][name]["effective_ev"] for r in reports], axis=1)
        print(f"{name} {steps.size} steps, min {steps.min():+.5f}, nonpositive {int((steps <= 0).sum())}")


def main():
    def configure(parser):
        parser.add_argument("--edge", type=int, default=1800)
        parser.add_argument("--reference", type=Path, help="Earlier report folder for the same inputs")

    args, rows = arguments(__doc__, configure)
    if not 64 <= args.edge <= 1800:
        raise ValueError("Use a preview edge from 64 to 1800")
    reports, earlier = [], []
    for row in rows:
        report = measure(args, row)
        target = args.out / (row["id"] + ".json")
        if args.reference:
            other = json.loads((args.reference / target.name).read_text(encoding="utf8"))
            if any(report[k] != other[k] for k in ("id", "sha256", "size", "linear_sha256")):
                raise ValueError(f"Different input to film meter for {row['id']}")
            earlier.append(other)
        target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        reports.append(report)
        worst = max(map(abs, report["trim_delta_ev"]["2"].values()))
        print(row["id"], f"auto {report['auto_ev']:+.4f}, max |2% trim| {worst:.4f}", flush=True)
    if earlier:
        print("Reference")
        summarize(earlier)
        drift = np.abs([r["auto_ev"] - old["auto_ev"] for r, old in zip(reports, earlier)])
        print(f"Uncropped |EV| change median {np.median(drift):.4f}, max {drift.max():.4f}")
    print("Current")
    summarize(reports)


if __name__ == "__main__":
    main()
