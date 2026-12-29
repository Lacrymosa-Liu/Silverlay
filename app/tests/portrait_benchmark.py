"""Offline, opt-in comparison on licensed local photos. See portrait-adaptive.md.

From app/: python -m tests.portrait_benchmark MANIFEST OUTPUT --split dev
Never put OUTPUT, the original photos or the manifest in source control.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np
from PIL import Image

from qingying import batch, beauty, engine, fit_face, geometry, portrait, projection, segmentation, treatments


def cases(manifest, split):
    """Validate the split before opening any photos. Never resolve remote URLs."""
    seen, hashes, selected = set(), set(), []
    for row in json.loads(manifest.read_text(encoding="utf-8")):
        name, digest = row["id"], row["sha256"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) or name.casefold() in seen:
            raise ValueError(f"Invalid or duplicate id {name!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in hashes:
            raise ValueError(f"Invalid or repeated source digest for {name}")
        if row["split"] not in ("dev", "blind") or not all(
                row.get(k) for k in ("source", "author", "license")):
            raise ValueError(f"Missing split or credit for {name}")
        seen.add(name.casefold())
        hashes.add(digest)
        if row["split"] == split:
            path = (manifest.parent / row["file"]).resolve()
            if not path.is_relative_to(manifest.parent.resolve()):
                raise ValueError(f"Keep {name} under the manifest directory")
            selected.append((name, path, digest))
    return selected


def options(direction):
    """Keep global corrections out of face comparisons, including in groups."""
    opts = dict(intent="natural", strength=96, shape=82, subject="auto", look="per_photo",
                face_preset="follow", makeup="soft", makeup_strength=78, all_people=True,
                include_face=True, include_hair=False, include_light=False, include_scene=False,
                include_detail=False)
    levels = {"low": 25, "normal": 74, "high": 98}
    mode, _, level = direction.partition("_")
    if mode == "linked" and level in ("25", "50", "74", "100"):
        opts.update(intent="cover", strength=int(level), shape=int(level),
                    makeup="defined", makeup_strength=int(level))
    elif mode in ("cover", "natural") and level in levels:
        # Desktop defaults with only the shape slider varied, and local
        # portrait options applied to all detected faces in a group.
        opts.update(intent=mode, strength=92, shape=levels[level], makeup="defined", makeup_strength=100)
    elif direction == "moderate":
        opts.update(strength=75, shape=48, makeup_strength=40)
    elif direction == "auto_look":
        opts.update(look="auto")
    elif direction == "surface":
        opts.update(shape=0, makeup="none", makeup_strength=0)
    elif direction == "strong":
        opts.update(strength=100, shape=94, makeup="defined", makeup_strength=82)
    elif direction in beauty.LOOKS:
        opts.update(look=direction)
    elif direction in dict(treatments.CHOICES):
        opts.update(subject=direction)
    else:
        raise ValueError(f"Unknown direction {direction}")
    return opts


def _guide(rgb, size):
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def _zones(doc, faces):
    # These are diagnostics from the unedited image, not segmentation labels
    # or an aesthetic score. The same masks sample every treatment.
    stack, _ = segmentation._semantic(doc)
    h, w = stack.shape[:2]
    skin = np.zeros((h, w), bool)
    for face in faces:
        skin |= portrait.make_skin_mask((h, w), face, precise=True) > .7
    # The bundled model often saturates near 234/255, including on a
    # clearly empty wall. Do not score only the overshoots at edges.
    return (w, h), dict(skin=skin & (stack[..., 3] >= 200),
                        hair=stack[..., 1] >= 210, backdrop=stack[..., 0] >= 210,
                        accessory=stack[..., 5] >= 210, clothing=stack[..., 4] >= 210)


def _stats(source, result, zones):
    delta = cv2.absdiff(source, result)
    out = {}
    for key, zone in zones.items():
        values = delta[zone]
        if len(values):
            out[key] = dict(pixels=len(values), mae=round(float(values.mean()), 4),
                            changed=int(np.count_nonzero(values.max(axis=1) > 2)),
                            peak=int(values.max()))
    return out


def _shape_only(params, state):
    def keep(values):
        return {k: values[k] for k in geometry.ALL_FACE_KEYS if values.get(k)}
    people = [dict(row, params=keep(row["params"])) for row in state.get("people", [])]
    return keep(params), dict(state, people=people)


def _forward(field, points):
    """Invert the rendered source map at the original landmarks by iteration."""
    size = np.array([field.shape[1]-1, field.shape[0]-1])
    xy = points.copy()
    for _ in range(32):
        x, y = np.minimum(np.floor(xy).astype(int), size-1).T
        u, v = (xy - np.stack((x, y), axis=-1)).T[..., None]
        top = (1-u) * field[y, x, :2] + u * field[y, x+1, :2]
        bottom = (1-u) * field[y+1, x, :2] + u * field[y+1, x+1, :2]
        residual = points - ((1-v)*top + v*bottom) * size
        error = np.linalg.norm(residual, axis=1).max()
        if error < .001:
            break
        xy = np.clip(xy + residual, 0., size)
    return xy, float(error)


def _iris_strain(old, new):
    """Change in aspect independent of the gaze angle and isotropic scale."""
    strain = []
    for i in (469, 474):
        def diameters(points):
            return (points[i:i+2] - points[i+2:i+4]).T
        before = diameters(old)
        if np.linalg.svd(before, compute_uv=False).min() < 2.:
            continue
        major, minor = np.linalg.svd(diameters(new) @ np.linalg.inv(before), compute_uv=False)
        strain.append(round(float(major/max(minor, 1e-6)-1)*100, 3))
    return max(strain, default=None)


def measure_field(face, field):
    """Measure a recorded canvas map, including fold prevention and clipping."""
    old = np.asarray(face["landmarks"]) * [field.shape[1]-1, field.shape[0]-1]
    new, residual = _forward(field, old)
    axis = (old[263]+old[362]) - (old[33]+old[133])
    axis /= max(1., np.linalg.norm(axis))
    basis = np.stack([axis, [-axis[1], axis[0]]])
    before = fit_face._measure(old, basis, 1., 1.)
    after = fit_face._measure(new, basis, 1., 1.)
    # Report only usable apertures and spans, never the mesh itself.
    ratios = {k: round(float((b-a)*100/a), 3)
              for k, a, b in zip(fit_face._NAMES[:19], before, after) if a >= 2.}
    sides = {}
    for side, (a, b, upper, lower) in (("left", (33, 133, 159, 145)),
                                       ("right", (362, 263, 386, 374))):
        sample = {}
        for key, i, j in (("width", a, b), ("lid", upper, lower)):
            span = np.linalg.norm(old[j] - old[i])
            if span >= 2.:
                sample[key + "_pct"] = round(float((np.linalg.norm(new[j] - new[i])/span - 1)*100), 3)
        ids = [a, b, upper, lower]
        delta = new[ids] - old[ids]
        sample["peak_px"] = round(float(np.max(np.linalg.norm(delta, axis=1))), 4)
        sample["center_px"] = round(float(np.linalg.norm(delta[:2].mean(axis=0))), 4)
        sides[side] = sample
    return dict(delta_pct=ratios, eye_sides=sides, iris_strain_pct=_iris_strain(old, new),
                residual_px=round(residual, 5),
                p95_px=round(float(np.percentile(np.linalg.norm(new-old, axis=1), 95)), 3))


def _sites(points, width, height):
    """Independent marks on a single rigid object in the original image."""
    xy = np.asarray(points, np.float64)
    if (xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all()
            or xy.min(initial=0.) < 0. or xy.max(initial=0.) > 1.
            or len(np.unique(xy, axis=0)) < 3):
        raise ValueError("Mark at least three distinct normalized source positions")
    return xy * [width-1, height-1]


def measure_rigid(points, field):
    """Separate absolute travel from shape error on a rim, rail or accessory."""
    source = _sites(points, field.shape[1], field.shape[0])
    target, residual = _forward(field, source)
    a = source - source.mean(axis=0)
    b = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    # The best rigid fit permits rotation and translation, never reflection,
    # scale or shear. Report drift as well so a translated frame still fails.
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    distortion = np.linalg.norm(a @ u @ vt - b, axis=1)
    travel = np.linalg.norm(target-source, axis=1)

    def summary(samples):
        i = int(samples.argmax())
        return dict(peak_px=round(float(samples[i]), 5),
                    rms_px=round(float(np.sqrt(np.mean(samples**2))), 5),
                    peak_site_px=source[i].round(2).tolist())

    return dict(count=len(source), travel=summary(travel), deformation=summary(distortion),
                residual_px=round(residual, 5))


def _field(doc, params, state):
    project = projection.projector(doc, params, state)
    return projection.sampling_grid(doc.width, doc.height, project)


def measured(doc, params, state, faces):
    """Send coordinates through the same projector used by the preview canvas."""
    if not faces:
        return []
    field = _field(doc, params, state)
    return [measure_field(face, field) for face in faces]


def _tile(image, size):
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))


def _samples(rgb, faces):
    h, w = rgb.shape[:2]
    ratio = min(1., 420 / max(h, w))
    samples = {"frame": _tile(rgb, (max(1, round(w * ratio)), max(1, round(h * ratio))))}
    for i, face in enumerate(faces):
        x, y, fw, fh = face["bbox"]
        left, top = max(0, int((x - fw * .24) * w)), max(0, int((y - fh * .22) * h))
        right, bottom = min(w, int((x + fw * 1.24) * w)), min(h, int((y + fh * 1.19) * h))
        crop = rgb[top:bottom, left:right]
        if crop.size:
            scale = min(1., 460 / max(crop.shape[:2]))
            samples[f"face{i}"] = _tile(crop, tuple(max(1, round(t * scale)) for t in crop.shape[1::-1]))
        # Never resize the eye and cheek samples. Select the more visible side
        # geometrically on the original and reuse identical coordinates.
        points = np.float32(face["landmarks"]) * [w - 1, h - 1]
        a, b, corner = max(((33, 133, 61), (362, 263, 291)),
                           key=lambda p: np.linalg.norm(points[p[1]] - points[p[0]]))
        eye = (points[a] + points[b]) / 2
        cheek = eye * .49 + points[corner] * .51
        mouth = (points[61] + points[291]) / 2
        # A larger reported eye can be entirely behind hair or a hand.
        # Retain both viewer-side crops alongside the historical comparison.
        for key, center in (("eye", eye), ("cheek", cheek), ("nose", points[4]), ("mouth", mouth),
                            ("eye_left", (points[33] + points[133]) / 2),
                            ("eye_right", (points[362] + points[263]) / 2)):
            width, height = min(280, w), min(152, h)
            u, v = np.clip(np.rint(center).astype(int) - [width // 2, height // 2],
                           0, [w - width, h - height])
            samples[f"{key}{i}"] = rgb[v:v+height, u:u+width].copy()
    return samples


def _render(doc, params, state, native, directory):
    if not native:
        rgb = engine.render(doc, params, portrait_state=state)
        return np.rint(rgb * 255.).astype(np.uint8)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        target = Path(tmp) / "render.png"
        engine.export_document(doc, params, target, portrait_state=state, depth=8, profile="srgb")
        with Image.open(target) as image:
            if image.size != (doc.width, doc.height) or not image.info.get("icc_profile"):
                raise ValueError("Unexpected size or missing ICC on native export")
            return np.asarray(image.convert("RGB"))


def compare(case, output, directions, edge=1500, keep=False, measure=False,
            isolate_shape=False, isolate_surface=False, subject=None, rigid_sites=None):
    if isolate_surface:
        if isolate_shape:
            raise ValueError("Choose a single isolation mode")
        if __package__:
            from . import portrait_surface_probe
        else:
            import portrait_surface_probe
    name, path, digest = case
    settings = {direction: options(direction) for direction in directions}
    if subject is not None:
        for opts in settings.values():
            opts["subject"] = subject
    doc = engine.load_document(path)
    if doc.source_hash != digest:
        raise ValueError(f"Source changed for {name}")
    proxy = engine.prepare_preview(doc, 1800)
    faces = batch._detect(proxy)
    size, zones = _zones(proxy, faces)
    target = engine.prepare_preview(doc, edge) if edge else doc
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(id=name, sha256=digest, faces=len(faces), size=[target.width, target.height],
                  guide_size=list(size), native_export=not edge, isolate_shape=isolate_shape, isolate_surface=isolate_surface, directions={})
    original = _render(target, {}, None, not edge, folder)
    guide = _guide(original, size)
    cheeks = (portrait_surface_probe.cheek_windows(original.shape[:2], faces[0])
              if isolate_surface and faces else {})
    windows = dict(cheeks)

    if rigid_sites is not None:
        xy = _sites(rigid_sites, target.width, target.height)
        extent = np.minimum([610, 310], [target.width, target.height])
        limit = np.array([target.width, target.height]) - extent
        x, y = np.clip(np.rint(xy.mean(axis=0)).astype(int) - extent // 2, 0, limit)
        windows["rigid"] = (slice(y, y+extent[1]), slice(x, x+extent[0]))

    def samples_of(frame):
        parts = _samples(frame, faces)
        parts.update({key: frame[rect].copy() for key, rect in windows.items()})
        return parts

    samples = [samples_of(original)]
    if keep:
        Image.fromarray(original).save(folder / "original.png")
    del original
    for direction, opts in settings.items():
        params, state, analysis = batch.auto_pair(proxy, {}, None, faces, **opts)
        if isolate_shape:
            params, state = _shape_only(params, state)
        if isolate_surface:
            params, state = portrait_surface_probe.active_surface(params, state)
        rgb = _render(target, params, state, not edge, folder)
        samples.append(samples_of(rgb))
        if keep:
            # 'original' is also a treatment identifier.
            label = "treatment-original" if direction == "original" else direction
            Image.fromarray(rgb).save(folder / (label + ".png"))
        after = _guide(rgb, size)
        entry = dict(options=opts, rgb_sha256=sha256(rgb).hexdigest(),
                     zones=_stats(guide, after, zones), analysis=analysis)
        if state["face"]:
            # An older checkout may have no partial fit or local mode.
            local = (analysis.get("measurements", {}).get("cut_outline")
                     and analysis.get("fit", {}).get("partial"))
            entry["predicted_pct"] = fit_face.predicted(
                state["face"], proxy.width, proxy.height, {}, params,
                **({"local": True} if local else {}))
        if isolate_surface and state["face"]:
            stack, _ = segmentation._semantic(proxy)
            entry["surface"] = portrait_surface_probe.observe(
                guide, after, stack, state["face"], [row["face"] for row in state.get("people", [])])
            entry["surface"]["cheek_relief"] = portrait_surface_probe.cheek_relief(
                rgb.shape[:2], state["face"], stack, cheeks, samples[0], samples[-1])
        if rigid_sites is not None:
            field = _field(target, params, state)
            entry["rigid"] = measure_rigid(rigid_sites, field)
            entry["measured"] = [measure_field(face, field) for face in faces]
            del field
        elif measure:
            entry["measured"] = measured(target, params, state, faces)
        report["directions"][direction] = entry
        del rgb
    for part in samples[0]:
        matrix = np.concatenate([s[part] for s in samples], axis=1)
        Image.fromarray(matrix).save(folder / (part + ".png"))
    if engine.hash_file(path) != digest:
        raise ValueError(f"Source changed while rendering {name}")
    (folder / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                    allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "blind"))
    parser.add_argument("--edge", type=int, default=1500, help="0 for full-size PNG export and readback")
    parser.add_argument("--directions", nargs="+", default=["moderate", "auto", "surface"])
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--subject", choices=list(dict(treatments.CHOICES)),
                        help="fix the treatment while comparing strengths")
    parser.add_argument("--keep", action="store_true", help="also keep all unscaled renderings")
    parser.add_argument("--measure", action="store_true", help="measure the actual rendered coordinate map")
    parser.add_argument("--rigid-sites", type=Path,
                        help="JSON of normalized points by source ID on one fixed object per image")
    isolate = parser.add_mutually_exclusive_group()
    isolate.add_argument("--isolate-shape", action="store_true", help="render only the proposed face geometry")
    isolate.add_argument("--isolate-surface", action="store_true", help="primary face only, no warp or body edit")
    args = parser.parse_args()
    if args.edge and args.edge < 32:
        parser.error("edge must be zero or at least 32")
    selected = cases(args.manifest, args.split)
    if args.ids:
        selected = [row for row in selected if row[0] in args.ids]
        if len(selected) != len(set(args.ids)):
            parser.error("one or more ids not in the requested split")
    if not selected or len(set(args.directions)) != len(args.directions):
        parser.error("no photos in split or repeated directions")
    for direction in args.directions:
        options(direction)
    sites = {}
    if args.rigid_sites:
        sites = json.loads(args.rigid_sites.read_text(encoding="utf-8"))
        for name, _, _ in selected:
            if not isinstance(sites, dict) or name not in sites:
                parser.error(f"missing rigid points for {name}")
            _sites(sites[name], 2, 2)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for case in selected:
            result = compare(case, args.output, args.directions, args.edge, args.keep,
                             args.measure, args.isolate_shape, args.isolate_surface, args.subject,
                             sites.get(case[0]))
            print(result["id"], result["faces"], result["size"], flush=True)
    finally:
        portrait.close_models()


if __name__ == "__main__":
    main()
