"""Local, opt-in Silverlay colour checks on licensed photos. See README.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ("fresh_mint", "fresh_sunshine", "retro_amber", "cinema_teal",
             "japanese_cream", "cinema_steel")
Y = np.array([.2126, .7152, .0722], np.float32)


def arguments(*, charts=False):
    parser = argparse.ArgumentParser(description="Check RAW grey scales" if charts else __doc__)
    parser.add_argument("sources", type=Path, help="Local directory matching sources.csv")
    parser.add_argument("out", type=Path, help="New directory outside the source tree")
    parser.add_argument("--app", type=Path, default=ROOT / "app", help="App checkout to import")
    parser.add_argument("--ids", nargs="+", help="Optional subset within split")
    parser.add_argument("--native", action="store_true", help="Render at full resolution")
    if charts:
        parser.add_argument("--split", choices=("chart", "proof", "cross", "cube"), default="chart")
        parser.add_argument("--stress", action="store_true",
                            help="Also measure controlled gain and exposure changes after decoding")
    else:
        parser.add_argument("--split", choices=("dev", "holdout", "raw", "scene", "sensor",
                                              "chart", "proof", "mobile", "daylight", "mobile_check",
                                              "cube", "formats", "shade", "shade_check",
                                              "open_shade", "series", "midday", "variety",
                                              "community", "community_check"), default="dev")
        parser.add_argument("--sets", nargs="+", choices=("film", "reference", "legacy", "balance",
                                                          "adaptive", "film_meter", "finish", "stack", "bracket"),
                            default=["balance", "film", "reference"])
        parser.add_argument("--amount", type=int, choices=range(101), default=80, metavar="0..100")
        parser.add_argument("--edge", type=int, default=1100)
        parser.add_argument("--bracket-end", type=float, default=1., metavar="EV",
                            help="Last exposure slider stop in bracket (0.1 steps through +3)")
        parser.add_argument("--input-ev", type=float, metavar="EV",
                            help="Meter the 1800 px decoded input after a simulated exposure change")

    args = parser.parse_args()
    if not charts:
        if not 0.1 <= args.bracket_end <= 3. or round(args.bracket_end, 1) != args.bracket_end:
            parser.error("--bracket-end requires tenths of a stop from 0.1 to 3")
        args.steps = range(-2, round(args.bracket_end * 10) + 1)
    if not charts and args.edge < 32:
        parser.error("--edge must be at least 32")
    if not charts and args.input_ev is not None:
        if args.native or not -3. <= args.input_ev <= 3.:
            parser.error("--input-ev requires a preview and a change between -3 and +3 EV")
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in (ROOT, args.app.parent)):
        parser.error("Keep private photos and comparison outputs outside the checkout")
    return args


def recipes(args, doc):
    from qingying import analysis, film_presets, styles
    yield "base", {}
    if "balance" in args.sets:
        yield "balance", analysis.analyze_document(doc, intent="balance", strength=85,
            include_face=False, include_detail=False, include_scene=False, include_hair=False)["patch"]
    if "film" in args.sets:
        for row in film_presets.catalog():
            yield row["id"], row["parameters"]
    if "film_meter" in args.sets:
        for row in film_presets.catalog():
            yield row["id"] + "_ae", {**row["parameters"], "film_auto_exposure": True}
    if "finish" in args.sets:
        for row in film_presets.catalog():
            clean = {**row["parameters"], "film_grain": 0., "film_halation": 0.}
            yield row["id"] + "_clean", clean
            yield row["id"] + "_grain", {**clean, "film_grain": 45.}
            yield row["id"] + "_halo", {**clean, "film_halation": 70.}
            yield row["id"] + "_paper", {**clean, "film_auto_paper": False, "film_paper": "kodak_2393"}
    if "legacy" in args.sets:
        keys = [key for key in styles.FILTER_STYLES if key != "none" and not key.startswith("auto_")]
        assert len(keys) == 16
    else:
        keys = list(REFERENCE) if "reference" in args.sets else []
    if {"adaptive", "stack", "bracket"}.intersection(args.sets):
        adaptive = [key for key in styles.FILTER_STYLES if key.startswith("auto_")]
        if len(adaptive) < 6:
            raise ValueError("This checkout does not have the automatic styles")
        if "bracket" in args.sets:
            # Probe the exposure control with a fixed look. All six directions
            # must see the same user edit at each step.
            for step in args.steps:
                for key in adaptive:
                    yield f"ev{step:+03d}_{key}", {"exposure": step / 10., "filter_style": key,
                                                   "filter_amount": args.amount}
        if "stack" in args.sets:
            patch = analysis.analyze_document(doc, intent="balance", strength=85, include_detail=True,
                include_face=False, include_scene=False, include_hair=False)["patch"]
            yield "balance_detail", patch
            for key in adaptive:
                yield "balance_" + key, {**patch, "filter_style": key, "filter_amount": args.amount}
        if "adaptive" in args.sets:
            keys.extend(adaptive)
    for key in keys:
        yield key, {"filter_style": key, "filter_amount": args.amount}


def samples(rgb):
    # Match each before/after pixel. A fixed stride keeps the report affordable.
    stride = max(1, max(rgb.shape[:2]) // 360)
    return np.ascontiguousarray(rgb[::stride, ::stride], dtype=np.float32) / 255


def metrics(base, image, regions):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2Lab)
    source = cv2.cvtColor(base, cv2.COLOR_RGB2Lab)
    delta = np.linalg.norm(lab - source, axis=-1)
    y = image @ Y
    result = dict(mean_rgb_255=float(np.abs(image - base).mean() * 255),
                  y=np.percentile(y, [1, 10, 50, 90, 99]).tolist(),
                  clipped=float((image.max(axis=-1) == 1).mean()),
                  crushed=float((image.max(axis=-1) == 0).mean()),
                  new_white=float(((image.max(axis=-1) == 1) & (base.max(axis=-1) < 1)).mean()),
                  new_black=float(((image.max(axis=-1) == 0) & (base.max(axis=-1) > 0)).mean()))
    for key, mask in regions.items():
        if mask.sum() >= 100:
            result[key] = dict(pixels=int(mask.sum()), mean_l=float(lab[mask, 0].mean()),
                               de76=np.percentile(delta[mask], [50, 95]).tolist(),
                               ab76=float(np.median(np.linalg.norm((lab - source)[mask, 1:], axis=1))),
                               lab_delta=np.median((lab - source)[mask], axis=0).tolist())
    return result


def compare(args, source):
    from qingying import engine, segmentation
    path = args.sources / source["file"]
    if engine.hash_file(path) != source["sha256"]:
        raise ValueError(f"Unexpected source digest for {source['id']}")
    folder = args.out / source["id"]
    folder.mkdir()
    if args.input_ev is None:
        full = reference = engine.load_document(path)
    else:
        # Recompute every automatic decision for the shifted input. Use the
        # unshifted regions only for like-for-like measurements. Do not
        # reopen the original RAW or reuse its caches when metering the shift.
        reference = engine.load_proxy(path, 1800)
        linear = np.minimum(1., reference.rgb * 2.**args.input_ev)
        full = engine.Document("", linear, alpha=reference.alpha, metadata=reference.metadata.copy())
    doc = full if args.native else engine.prepare_preview(full, args.edge)
    results, frames = {}, {}
    for name, params in recipes(args, full if args.input_ev is not None else doc):
        target = folder / (name + ".png")
        if args.native:
            engine.export_document(doc, params, target, max_edge=args.edge, profile="srgb", depth=8)
        else:
            pixels = engine.render(doc, params)
            Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(
                target, icc_profile=engine.SRGB_ICC, compress_level=2)
        with Image.open(target) as im:
            if not im.info.get("icc_profile"):
                raise ValueError(f"No output profile on {target}")
            rgb = np.asarray(im.convert("RGB"))
        frame = frames[name] = samples(rgb)
        if name == "base":
            stack, _ = segmentation._semantic(reference)
            # Measurements only, never used as ground truth for identity or complexion.
            mask = cv2.resize(stack, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            regions = {"face": mask[..., 3] > 220, "background": mask[..., 0] > 220}
            if "bracket" in args.sets or args.input_ev is not None:
                regions["skin"] = mask[..., 2].astype("uint16") + mask[..., 3] > 220
        results[name] = dict(patch=params, pixels_sha256=hashlib.sha256(rgb).hexdigest(),
                             **metrics(frames["base"], frame, regions))
    if engine.hash_file(path) != source["sha256"]:
        raise ValueError("Source changed")
    # Compare creative directions at equal exposure. The separate response
    # below tracks changes in one direction as the exposure is varied.
    groups = {}
    for name in frames:
        group = name.partition("_")[0] if name.startswith("ev") else ""
        groups.setdefault(group, []).append(name)
    pairs = {f"{a}/{b}": float(255 * np.abs(frames[a] - frames[b]).mean())
             for names in groups.values() for a, b in itertools.combinations(names, 2)}
    report = dict(id=source["id"], sha256=source["sha256"], split=source["split"],
                  size=list(im.size), native=args.native, profile="sRGB", depth=8, results=results,
                  pair_mean_rgb_255=pairs)
    if args.input_ev is not None:
        report["input_ev"] = args.input_ev
    if "bracket" in args.sets:
        changes = {}
        for name in groups["ev+00"]:
            key = name.removeprefix("ev+00_")
            readings = [results[f"ev{step:+03d}_{key}"] for step in args.steps]
            if "skin" in readings[0]:
                increments = np.diff([r["skin"]["mean_l"] for r in readings])
                changes[key] = dict(minimum_step=float(increments.min()),
                                    reversals=int((increments < 0.).sum()))
        report["exposure_steps"] = [step / 10. for step in args.steps]
        report["skin_exposure_response"] = changes
    if "film_meter" in args.sets:
        from qingying import film_cpu
        report["film_auto_ev"] = film_cpu.exposure_ev(doc.rgb)
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf8")
    print(source["id"], len(results), "frames", flush=True)


def main():
    args = arguments()
    os.environ.update(QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu")
    sys.path.insert(0, str(args.app.resolve()))
    with Path(__file__).with_name("sources.csv").open(encoding="utf8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == args.split
                and (not args.ids or row["id"] in args.ids)]
    if not rows or (args.ids and set(args.ids) != {row["id"] for row in rows}):
        raise ValueError("Unknown or empty selection")
    args.out.mkdir(parents=True)
    for row in rows:
        compare(args, row)


if __name__ == "__main__":
    main()
