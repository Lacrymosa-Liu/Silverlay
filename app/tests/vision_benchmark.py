"""Private development comparison, from app/:

python -m tests.vision_benchmark MANIFEST OUTPUT --intent natural --scope both

Use the portrait_benchmark manifest, or --dev-sources for a dedicated local
QA list with name, sha256, author, license and source for each name.jpg.
Sheets show the original, hair disabled and hair enabled. Each pair starts
from the original. The toggle measures the entire option's effect, including
any changes to other controls. "toggle" uses fixed guide regions, while
"owned_toggle" uses each detection's high-confidence hair at render size.
A changed pixel differs by more than two sRGB codes in any channel.
"fit_toggle" measures L* changes above 3 in 460px fit views. These
diagnostics are not quality scores.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from qingying import batch, commercial, engine, hair_colour, hair_specs, people, portrait, recipe, segmentation
from tests import portrait_benchmark as bench


ZONE_MIN = 210
OWNED_MIN = 230


def cases(manifest, ids=None, dev_sources=False):
    if dev_sources:
        root = manifest.parent.resolve()
        selected, names, digests = [], set(), set()
        for row in json.loads(manifest.read_text(encoding="utf-8")):
            name, digest = row["name"], row["sha256"]
            if ("split" in row or not all(row.get(k) for k in ("author", "license", "source"))
                    or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) or name.casefold() in names
                    or not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in digests):
                raise ValueError("Expected a credited development-only list of unique sources")
            path = (root / (name + ".jpg")).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Source outside the manifest directory")
            names.add(name.casefold())
            digests.add(digest)
            selected.append((name, path, digest))
    else:
        selected = bench.cases(manifest, "dev")
    if ids:
        selected = [row for row in selected if row[0] in ids]
    if not selected or (ids and len(selected) != len(ids)):
        raise ValueError("Select distinct development IDs")
    return selected


def _zones(doc, faces):
    """Keep the sampling regions independent of the hair planner under test."""
    stack, _ = segmentation._semantic(doc)
    h, w = stack.shape[:2]
    names = ("background", "hair", "body_skin", "face_skin", "clothing", "accessory")
    zones = {name: stack[..., i] >= ZONE_MIN for i, name in enumerate(names)}
    # Sample high-confidence hair near each detected head. Discard overlapping
    # windows rather than charging one person's changes to both. These windows
    # cannot establish ownership of long hair or resolve occlusions.
    yy, xx = np.ogrid[:h, :w]
    heads = []
    for face in faces:
        x, y, fw, fh = np.asarray(face["bbox"]) * [w, h, w, h]
        heads.append(zones["hair"] & (abs(xx - x - .5 * fw) < 1.1 * fw)
                     & (abs(yy - y) < 1.1 * fh))
    if heads:
        unique = np.sum(heads, axis=0) == 1
        for i, mask in enumerate(heads):
            zones[f"head_hair{i}"] = unique & mask
    return (w, h), zones


def _owned_regions(doc, faces):
    """Mirror the finish matte on the untouched render target for all sitters."""
    regions = {}
    shape = (doc.height, doc.width)
    for i, face in enumerate(faces):
        support = hair_colour._support(doc, face, faces[:i] + faces[i+1:])
        if support is None:
            continue
        area = support.frame.slices(shape, support.rect)
        matte, _ = hair_colour._maps(support, tuple(s.stop - s.start for s in area))
        mask = matte >= OWNED_MIN
        if doc.alpha is not None:
            mask &= doc.alpha[area] >= .999999
        regions[i] = area, mask
    if len(regions) > 1:
        count = np.zeros(shape, np.uint8)
        for area, mask in regions.values():
            count[area] += mask
        for area, mask in regions.values():
            mask &= count[area] == 1
    return regions


def _owned_stats(before, rgb, regions, n_faces):
    """Keep detection order. Missing or ambiguous cores cannot certify zero change."""
    result = [None] * n_faces
    for i, (area, mask) in regions.items():
        if len(before[i]):
            keep = np.ones(len(before[i]), bool)
            result[i] = bench._stats(before[i], rgb[area][mask], {"core": keep})["core"]
    return result


def _fit_light(rgb, regions):
    """Compare in screen space after resampling each sRGB result separately."""
    if not regions:
        return {}
    h, w = rgb.shape[:2]
    ratio = min(1., 460./max(h, w))
    size = max(1, round(w*ratio)), max(1, round(h*ratio))
    guide = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    light = cv2.cvtColor(guide.astype(np.float32)/255., cv2.COLOR_RGB2Lab)[..., 0]
    occupied = np.zeros((h, w), np.uint8)
    samples = {}
    for i, (area, mask) in regions.items():
        occupied[area] = np.uint8(mask)*255
        core = cv2.resize(occupied, size, interpolation=cv2.INTER_AREA) > 204
        samples[i] = light[core]
        occupied[area] = 0
    return samples


def _fit_stats(before, after, n_faces):
    result = [None]*n_faces
    for i, values in before.items():
        if len(values):
            delta = np.abs(after[i]-values)
            result[i] = dict(pixels=len(values), mean_abs_l=round(float(delta.mean()), 4),
                             above_3_percent=round(float(np.mean(delta > 3.))*100., 2))
    return result


def _samples(rgb, faces):
    h, w = rgb.shape[:2]

    def fit(crop):
        scale = min(1., 460 / max(crop.shape[:2]))
        return bench._tile(crop, tuple(max(1, round(v * scale)) for v in crop.shape[1::-1]))

    parts = {"frame": fit(rgb)}
    for i, face in enumerate(faces):
        x, y, fw, fh = np.asarray(face["bbox"]) * [w, h, w, h]
        cx = x + .5 * fw
        parts[f"head{i}"] = fit(rgb[max(0, int(y - 1.1*fh)):int(y + 1.2*fh) + 1,
                                    max(0, int(cx - 1.1*fw)):int(cx + 1.1*fw) + 1])
        # Unscaled detail at the hairline, even on a native export.
        a = int(np.clip(cx - 192, 0, max(0, w - 384)))
        b = int(np.clip(y - 128, 0, max(0, h - 256)))
        parts[f"detail{i}"] = rgb[b:b+256, a:a+384].copy()
    return parts


def _controls(params, state, faces):
    rows = people.ordered_people(params, state)
    local = []
    for face in faces:
        values = next((r["params"] for r in rows if people.match_face(face, r["face"])), None)
        local.append(None if values is None else {k: values[k] for k in hair_specs.RANGES if values.get(k)})
    return dict(by_detection=local, global_hair={k: params[k] for k in recipe.HAIR_RANGES if params.get(k)})


def compare(case, output, *, intent, scope, strengths, edge, full=False, keep=False):
    name, path, digest = case
    doc = engine.load_document(path)
    if doc.source_hash != digest:
        raise ValueError(f"Source changed for {name}")
    proxy = engine.prepare_preview(doc, 1800)
    faces = batch._detect(proxy)
    size, zones = _zones(proxy, faces)
    target = engine.prepare_preview(doc, edge) if edge else doc
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    owned = _owned_regions(target, faces)
    original = bench._render(target, {}, None, not edge, folder)
    report = dict(id=name, sha256=digest, faces=len(faces), size=[target.width, target.height],
                  native_export=not edge, profile="srgb", depth=8, opencv=cv2.__version__, numpy=np.__version__,
                  guide_size=list(size), guide_min_confidence=ZONE_MIN, owned_min_confidence=OWNED_MIN,
                  scene=commercial.scene_stats(proxy),
                  zone_pixels={k: int(v.sum()) for k, v in zones.items()},
                  original_rgb_sha256=sha256(original).hexdigest(), directions={})
    guide, samples = bench._guide(original, size), _samples(original, faces)
    if keep:
        Image.fromarray(original).save(folder / "original.png")
    del original
    for selection in (("primary", "all") if scope == "both" else (scope,)):
        for strength in strengths:
            label = f"{intent}_{selection}_{strength}"
            options = bench.options(intent + "_normal")
            options.update(strength=strength, all_people=selection == "all", scope="full",
                           include_light=full, include_scene=full, include_detail=full)
            if not full:
                options["shape"] = 0
            row = report["directions"][label] = {}
            cells, guides = [samples], []
            for toggle in ("off", "on"):
                opts = dict(options, include_hair=toggle == "on")
                params, state, analysis = batch.auto_pair(proxy, {}, None, faces, **opts)
                rgb = bench._render(target, params, state, not edge, folder)
                if toggle == "off":
                    before = {i: rgb[area][mask] for i, (area, mask) in owned.items()}
                    fit = _fit_light(rgb, owned)
                else:
                    row["owned_toggle"] = _owned_stats(before, rgb, owned, len(faces))
                    row["fit_toggle"] = _fit_stats(fit, _fit_light(rgb, owned), len(faces))
                guides.append(bench._guide(rgb, size))
                cells.append(_samples(rgb, faces))
                row[toggle] = dict(options=opts, rgb_sha256=sha256(rgb).hexdigest(),
                                   controls=_controls(params, state, faces), analysis=analysis,
                                   vs_original=bench._stats(guide, guides[-1], zones))
                if keep:
                    Image.fromarray(rgb).save(folder / f"{label}_{toggle}.png")
                del rgb
            row["toggle"] = bench._stats(guides[0], guides[1], zones)
            for part in samples:
                matrix = np.concatenate([cell[part] for cell in cells], axis=1)
                Image.fromarray(matrix).save(folder / f"{label}_{part}.png")
    if engine.hash_file(path) != digest:
        raise ValueError(f"Source changed while rendering {name}")
    (folder / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dev-sources", action="store_true")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--intent", choices=("natural", "cover"), default="natural")
    parser.add_argument("--scope", choices=("primary", "all", "both"), default="all")
    parser.add_argument("--strengths", type=int, nargs="+", default=[50, 92])
    parser.add_argument("--edge", type=int, default=1200, help="0 for full-size tagged sRGB PNG readback")
    parser.add_argument("--full", action="store_true", help="also enable light, scene, detail and shape (74)")
    parser.add_argument("--keep", action="store_true", help="also save full renders")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Choose a private output directory outside the checkout")
    if args.edge and args.edge < 32:
        parser.error("Choose edge 0 or at least 32")
    if len(set(args.strengths)) != len(args.strengths) or not all(0 <= n <= 100 for n in args.strengths):
        parser.error("Choose distinct strengths from 0 to 100")
    selected = cases(args.manifest, args.ids, args.dev_sources)
    cv2.setNumThreads(1)
    try:
        for case in selected:
            result = compare(case, args.output, intent=args.intent, scope=args.scope, strengths=args.strengths,
                             edge=args.edge, full=args.full, keep=args.keep)
            print(result["id"], result["faces"], result["size"], flush=True)
    finally:
        portrait.close_models()


if __name__ == "__main__":
    main()
