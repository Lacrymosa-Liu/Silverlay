"""Opt-in, same-sampler scene fixtures. See docs/validation/portrait-adaptive.md."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from qingying import batch, engine, geometry, portrait, portrait_boundary, projection, segmentation
from tests import portrait_benchmark as bench

# Fixed manual control combinations. No painted protection is used to select
# a renderer. Each case uses exactly the same parameters in both arms.
_MODERN = dict(face_width=-32, face_length=-16, jaw_width=-23, cheekbone_width=-20,
               eye_size=22, eye_width=14, nose_width=-39, lip_size=26, mouth_width=12,
               v_face=18, facial_lift=14)
_LEGACY = dict(face_width=-54, face_length=-16, eye_size=29, nose_width=-39, lip_size=24)
_BODY = dict(shoulder_width=-56, shoulder_lift=18, arm_slim=40, waist_slim=41, body_slim=55)
_ANCHORS = dict(eyes=[33, 133, 362, 263], nose=[98, 327], lips=[61, 291, 0, 17],
                jaw=[172, 397], cheek=[93, 323])


def _round(x):
    return round(float(x), 5)


def line_metrics(field, line):
    """Track source pixels. A translated straight segment still has nonzero drift."""
    a, b = np.asarray(line) * [field.shape[1]-1, field.shape[0]-1]
    length = np.linalg.norm(b-a)
    if length < 1. or not np.isfinite(length):
        raise ValueError("Degenerate segment")
    points = np.linspace(a, b, max(65, int(length) + 1))
    moved, residual = bench._forward(field, points)
    normal = (b-a)[::-1] * [-1., 1.] / length
    drift = moved - points
    _, _, axes = np.linalg.svd(moved-moved.mean(axis=0), full_matrices=False)
    deviation = (moved-moved.mean(axis=0)) @ axes[-1]
    travel = np.linalg.norm(drift, axis=1)
    return dict(peak_px=_round(travel.max()), peak_site_px=list(map(_round, points[travel.argmax()])),
                normal_px=_round(np.abs(drift @ normal).max()),
                bend_rms_px=_round(np.mean(deviation**2)**.5),
                bend_peak_px=_round(np.abs(deviation).max()), residual_px=_round(residual))


def silhouette_metrics(field, shoulders, traces):
    """Follow ordered clothing outlines and parallel bands in source space.

    Mark near-uniform samples along visible edges with clothing on the right
    in image coordinates. The outer parallel bands are proximity checks, not
    ground truth for the background at hair, concavities or overlapping people.
    """
    span = np.linalg.norm(shoulders[1] - shoulders[0])
    size = np.array([field.shape[1]-1, field.shape[0]-1])
    sites, normals = [], []
    for curve in traces:
        points = np.asarray(curve, np.float64)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all() or points.min() < 0 or points.max() > 1):
            raise ValueError("Use at least three normalized points per silhouette")
        points = points * size
        idx = np.arange(len(points))
        tangent = points[(idx+2).clip(max=len(points)-1)] - points[(idx-2).clip(min=0)]
        length = np.linalg.norm(tangent, axis=1)
        if (length < 1e-5).any():
            raise ValueError("Degenerate silhouette")
        sites.append(points)
        normals.append(tangent[:, ::-1] * [1., -1.] / length[:, None])
    points, normal = np.vstack(sites), np.vstack(normals)
    record = {}
    for offset, name in ((-.025, "inside"), (0., "edge"), (.01, "near"),
                         (.025, "adjacent"), (.06, "outside")):
        source = points + offset * span * normal
        use = np.all((source >= 0.) & (source <= size), axis=1)
        if not use.any():
            continue
        target, residual = bench._forward(field, source[use])
        travel = target - source[use]
        perpendicular = np.abs(np.sum(travel*normal[use], axis=1))
        distance = np.linalg.norm(travel, axis=1)
        record[name] = dict(samples=len(distance), median_px=_round(np.median(distance)),
                            peak_px=_round(distance.max()), sum_px=_round(distance.sum()),
                            normal_median_px=_round(np.median(perpendicular)),
                            normal_peak_px=_round(perpendicular.max()), residual_px=_round(residual))
    return record


def _limits(face, params, report, pose=None):
    """Observe the production cap. Sample inverse travel at fixed photograph sites."""
    original = geometry._safety_scale

    def observe(dx, dy, width, height, *, contour, automatic=False):
        scale = original(dx, dy, width, height, contour=contour, automatic=automatic)
        x0 = y0 = 0
        if dx.shape != (height, width):
            # Only the historical linear sampler allocates an ROI.
            values = {k: params.get(k, 0.) for k in geometry.FACE_KEYS}
            fields = geometry._face_fields(face, values, width, height)
            boxes = [geometry._bounds(f, width, height) for f in fields]
            x0, y0 = np.min(boxes, axis=0)[:2]
        pts = np.array(face["landmarks"]) * [width-1, height-1]
        anchors = dict(_ANCHORS)
        if pose is not None:
            anchors["shoulders"] = [len(pts), len(pts)+1]
            pts = np.vstack((pts, pose[[11, 12], :2] * [width-1, height-1]))
        x, y = (np.rint(pts).astype(int) - [x0, y0]).T
        good = (x >= 0) & (x < dx.shape[1]) & (y >= 0) & (y < dx.shape[0])
        pre = np.zeros(len(x))
        pre[good] = np.hypot(dx[y[good], x[good]], dy[y[good], x[good]])
        report.update(global_scale=_round(scale), before_after_cap_px={
            key: [[_round(a), _round(a*scale)] for a in pre[ids]] for key, ids in anchors.items()})
        return scale

    return patch.object(geometry, "_safety_scale", observe)


def _background(field, stack):
    """Motion at all confident scene samples, including those near the silhouette."""
    h, w = stack.shape[:2]
    size = np.array([field.shape[1]-1, field.shape[0]-1])
    confident = stack[..., 0] >= 210
    y, x = np.nonzero(confident)
    sites = np.rint(np.column_stack((x, y)) * size / [w-1, h-1]).astype(int)
    delta = field[sites[:, 1], sites[:, 0], :2] * size - sites
    travel = np.linalg.norm(delta, axis=1)
    # Keep all samples above, including mixed pixels near a jaw. Report the
    # subset at least one segmentation cell inside confident background too.
    distance = cv2.distanceTransform(np.uint8(confident), cv2.DIST_L2, 5)
    clear = distance[y, x] - .5 >= max(w, h)/256.
    return dict(samples=len(travel), over_half_px=int((travel > .5).sum()),
                peak_px=_round(travel.max(initial=0)), sum_px=_round(travel.sum()),
                peak_site_px=sites[travel.argmax()].tolist() if len(travel) else None,
                interior_samples=int(clear.sum()), interior_over_half_px=int((travel[clear] > .5).sum()),
                interior_peak_px=_round(travel[clear].max()) if clear.any() else None)


def _probe(target, faces, params, state, stack, lines, traces=()):
    report = {}
    pose = geometry.geometry_extras(target, params, state).get("pose")
    with _limits(faces[0], params, report, pose):
        project = projection.projector(target, params, state)
        field = projection.sampling_grid(target.width, target.height, project)
    report["faces"] = [bench.measure_field(f, field) for f in faces]
    if pose is not None:
        pts = pose[[11, 12], :2] * [target.width-1, target.height-1]
        moved, residual = bench._forward(field, pts)
        report["shoulders_px"] = [_round(z) for z in np.linalg.norm(moved-pts, axis=1)]
        report["shoulder_residual_px"] = _round(residual)
        if traces:
            report["silhouette"] = silhouette_metrics(field, pts, traces)
    report["lines"] = [line_metrics(field, line) for line in lines]
    report["background"] = _background(field, stack)
    return report


def _windows(rgb, centers):
    h, w = rgb.shape[:2]
    parts = {}
    for key, center in centers.items():
        if center is None:
            continue
        x, y = np.clip(np.rint(center).astype(int) - [150, 115], 0,
                       [max(0, w-300), max(0, h-230)])
        parts[key] = rgb[y:y+230, x:x+300].copy()
    return parts


def _strips(rgb, lines, faces):
    parts = bench._samples(rgb, faces[:1])
    parts = {k: v for k, v in parts.items() if k in ("face0", "frame")}
    h, w = rgb.shape[:2]
    parts.update(_windows(rgb, {f"line{i}": line.mean(axis=0) * [w-1, h-1]
                                for i, line in enumerate(lines)}))
    return parts


def _arm(name):
    if name == "unconstrained":
        return patch.object(portrait_boundary, "for_document", return_value=None)
    return nullcontext()


def compare(case, marking, output, edge, modes):
    name, path, digest = case
    lines = np.asarray(marking["lines"], np.float64)
    if (lines.ndim != 3 or lines.shape[1:] != (2, 2) or not np.isfinite(lines).all()
            or lines.min() < 0 or lines.max() > 1):
        raise ValueError("Require normalized segment coordinates")
    doc = engine.load_document(path)
    if doc.source_hash != digest:
        raise ValueError(f"Source changed for {name}")
    proxy = engine.prepare_preview(doc, 1800)
    faces = batch._detect(proxy)
    if not faces:
        raise ValueError(f"No face in {name}")
    state = dict(face=faces[0], people=[dict(face=f, params={}) for f in faces[1:]])
    stack, _ = segmentation._semantic(proxy)
    target = engine.prepare_preview(doc, edge) if edge else doc
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    traces = marking.get("silhouettes", ())
    source = bench._render(target, {}, None, not edge, folder)
    original = _strips(source, lines, faces)
    body = {k: _BODY[k] for k in marking.get("body", ()) if k in _BODY}
    report = dict(id=name, sha256=digest, size=[target.width, target.height],
                  kind=marking["kind"], native_export=not edge, probes={})
    for mode in modes:
        if mode in ("body", "combined") and not body:
            continue
        base = dict(modern=_MODERN, legacy=_LEGACY, body=body, combined=_MODERN | body)[mode]
        for level, gain in (("normal", 1.), ("high", 1.5)):
            params = {k: round(v*gain) for k, v in base.items()}
            key = f"{mode}_{level}"
            row = dict(controls=params)
            arms = ("unconstrained", "protected")
            centers = {}
            for arm in arms:
                with _arm(arm):
                    row[arm] = _probe(target, faces, params, state, stack, lines, traces)
                worst = max(row[arm]["lines"], key=lambda m: m["peak_px"])
                centers[f"{arm}_segment"] = worst["peak_site_px"]
                centers[f"{arm}_background"] = row[arm]["background"]["peak_site_px"]
            # A segment midpoint can be far from the moving endpoint. Use
            # both arms' worst sites, keeping all three crops registered.
            samples = [original | _windows(source, centers)]
            for arm in arms:
                with _arm(arm):
                    rgb = bench._render(target, params, state, not edge, folder)
                    samples.append(_strips(rgb, lines, faces) | _windows(rgb, centers))
                    del rgb
            for part in samples[0]:
                matrix = np.concatenate([s[part] for s in samples], axis=1)
                Image.fromarray(matrix).save(folder / f"{key}_{part}.png")
            report["probes"][key] = row
            print(name, key, row["unconstrained"]["global_scale"], row["protected"]["global_scale"],
                  flush=True)
    if engine.hash_file(path) != digest:
        raise ValueError(f"Source changed while rendering {name}")
    (folder / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("segments", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "blind"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--edge", type=int, default=1500)
    options = ("modern", "legacy", "body", "combined")
    parser.add_argument("--modes", nargs="+", choices=options, default=options)
    args = parser.parse_args()
    selections = {k: (k, p, sha) for k, p, sha in bench.cases(args.manifest, args.split)}
    marks = json.loads(args.segments.read_text(encoding="utf-8"))
    try:
        for name in args.ids or marks:
            compare(selections[name], marks[name], args.output, args.edge, args.modes)
    finally:
        portrait.close_models()


if __name__ == "__main__":
    main()
