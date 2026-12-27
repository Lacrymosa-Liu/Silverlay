"""Inspect real 478-point face meshes through the shipping geometry renderer.

The probe encodes source x and y in two float colour channels. Rendering those
ramps through apply_geometry recovers the actual inverse sampling map, including
edge fading, multi-person composition and OpenCV's interpolation phase. Solve
that map for each source landmark, rather than re-detecting on the edited face.
This is a diagnostic tool, not a score of beauty or identity.
"""
from __future__ import annotations

from argparse import ArgumentParser
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qingying import analysis, batch, beauty, engine, geometry, portrait


@lru_cache(maxsize=1)
def triangles():
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections
    links = FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    edges = np.asarray([(p.start, p.end) for p in links]).reshape(-1, 3, 2)
    if not np.array_equal(edges[:, :, 1], np.roll(edges[:, :, 0], -1, axis=1)):
        raise ValueError("Unknown face mesh topology")
    rings = [(eye, eye+1+i, eye+1+(i+1)%4) for eye in (468, 473) for i in range(4)]
    return np.vstack([edges[:, :, 0], rings])


def probe(width, height, settings):
    """Sample one inverse displacement field for all the people together."""
    grid = np.zeros((height, width, 3), np.float32)
    grid[..., 0] = np.linspace(0, 1, width, dtype=np.float32)
    grid[..., 1] = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    image, _ = geometry.apply_geometry(grid, settings[0]["face"], settings[0]["params"],
                                       people=settings[1:])
    return (image[..., :2]-grid[..., :2])*np.float32([width-1, height-1])


def sample(field, p):
    """Bilinear interpolation without a second remap grid quantisation."""
    h, w = field.shape[:2]
    x, y = np.clip(p[:, 0], 0, w-1), np.clip(p[:, 1], 0, h-1)
    ix, iy = x.astype(int), y.astype(int)
    jx, jy = np.minimum(ix+1, w-1), np.minimum(iy+1, h-1)
    tx, ty = (x-ix)[:, None], (y-iy)[:, None]
    top = field[iy, ix]*(1.-tx)+field[iy, jx]*tx
    bottom = field[jy, ix]*(1.-tx)+field[jy, jx]*tx
    return top*(1.-ty)+bottom*ty


def project(field, source):
    """Solve q + displacement(q) = source. Return the worst residual in pixels."""
    source = np.asarray(source, dtype=np.float64)
    q = source.copy()
    for _ in range(40):
        residual = q+sample(field, q)-source
        if np.max(np.abs(residual)) < .0005:
            break
        q -= residual
    return q, float(np.max(np.linalg.norm(q+sample(field, q)-source, axis=1)))


def _aligned(p):
    first = (p[33]+p[133])*.5
    second = (p[362]+p[263])*.5
    extent = float(np.linalg.norm(second-first))
    if extent < 2.:
        raise ValueError("Eye separation is too small for an aligned measurement")
    across = (second-first)/extent
    down = np.asarray([-across[1], across[0]])
    if (p[152]-p[10]) @ down < 0:
        down = -down
    return (p-.5*(first+second)) @ np.stack([across, down]).T


def _dimensions(p):
    q = _aligned(p)

    def distance(a, b):
        return np.linalg.norm(q[a]-q[b])

    def height(a, b):
        return abs(float(q[b, 1]-q[a, 1]))

    def imbalance(a, b):
        return 200.*(a-b)/max(a+b, .001)

    span = distance(234, 454)
    lengths = dict(
        cheek=span, temple=distance(127, 356), jaw=distance(172, 397),
        low_jaw=distance(136, 365), chin_width=distance(148, 377),
        face_height=distance(10, 152), lower_face=distance(2, 152), chin_height=height(17, 152),
        nose=distance(98, 327), nose_height=distance(168, 2),
        mouth=distance(61, 291), lip=height(0, 17), smile_gap=height(13, 14),
        eye_spacing=distance(133, 362), left_eye=distance(33, 133), right_eye=distance(263, 362),
        left_opening=height(159, 145), right_opening=height(386, 374),
        left_brow=height(105, 159), right_brow=height(334, 386))
    tilt = float(np.degrees(np.arctan2(*(q[291]-q[61])[::-1])))
    smile = 100.*(q[13, 1]-.5*(q[61, 1]+q[291, 1]))/max(.1, lengths["mouth"])
    offsets = dict(
        chin_offset=q[152, 0]/span*100., mouth_tilt=tilt, smile_lift=smile,
        jaw_bias=imbalance(distance(172, 152), distance(397, 152)),
        eye_bias=imbalance(lengths["left_eye"], lengths["right_eye"]),
        opening_bias=imbalance(lengths["left_opening"], lengths["right_opening"]))
    return lengths, offsets


def proportions(p, q):
    """Percent changes, with a lower bound on denominators for closed lips."""
    a, before = _dimensions(p)
    b, after = _dimensions(q)
    span = a["cheek"]
    changes = {k: 100.*(b[k]-v)/max(v, .025*span) for k, v in a.items()}
    changes.update({k: after[k]-v for k, v in before.items()})
    chain = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378,
             379, 365, 397, 288, 361, 323, 454]

    def turns(z):
        lines = np.diff(z[chain], axis=0)
        theta = np.unwrap(np.arctan2(lines[:, 1], lines[:, 0]))
        return np.degrees(np.diff(theta))

    bends = (turns(q)-turns(p)+180.)%360.-180.
    changes.update(
        max_turn=float(np.abs(bends).max()), turn_point=chain[1+np.argmax(abs(bends))],
        movement=np.max(np.linalg.norm(q-p, axis=1))*100./span,
        face_before=a["face_height"]/span, face_after=b["face_height"]/b["cheek"])
    return changes


def mesh_distortion(p, q, topology=None):
    """Report nearly edge-on projections separately from reliable triangles."""
    indices = triangles() if topology is None else topology
    start, end = p[indices], q[indices]
    a = np.stack([start[:, 1]-start[:, 0], start[:, 2]-start[:, 0]], axis=-1)
    b = np.stack([end[:, 1]-end[:, 0], end[:, 2]-end[:, 0]], axis=-1)
    area = np.linalg.det(a)
    quality = np.abs(area)/np.maximum(1.e-8, np.square(a).sum(axis=(1, 2)))
    eligible = (np.abs(area) > .12) & (quality > .035)
    valid = eligible & (quality >= .10)
    if not valid.any():
        raise ValueError("No reliable triangles in the supplied mesh")
    weak = eligible & ~valid
    signed = np.linalg.det(b)
    flipped = (area*signed) < 0.
    jac = b[valid] @ np.linalg.inv(a[valid])
    factors = signed[valid]/area[valid]
    sv = np.linalg.svd(jac, compute_uv=False)
    stretch = sv[:, 0]/np.maximum(sv[:, 1], .0001)
    worst = indices[valid][np.argmax(stretch)]
    return dict(
        triangles=int(np.sum(valid)), reversed_triangles=int(np.sum(valid & flipped)),
        reversed_thin=int(np.sum(weak & flipped)), min_area=np.min(factors),
        p01_area=np.percentile(factors, 1), p99_area=np.percentile(factors, 99),
        max_area=np.max(factors), peak_stretch=np.max(stretch),
        p99_stretch=np.percentile(stretch, 99), peak_triangle="-".join(map(str, worst)))


def jacobians(field):
    """Test all four corner Jacobians of each bilinearly interpolated cell.

    The determinant varies affinely within each cell. Checking all four extrema
    avoids hiding a local fold by averaging opposite derivatives.
    """
    horizontal = np.diff(field, axis=1)
    vertical = np.diff(field, axis=0)
    low, high = np.inf, -np.inf
    folded = np.zeros(vertical.shape[:1]+horizontal.shape[1:2], bool)
    for u in (horizontal[:-1], horizontal[1:]):
        for v in (vertical[:, :-1], vertical[:, 1:]):
            det = (1.+u[..., 0])*(1.+v[..., 1])-u[..., 1]*v[..., 0]
            low, high = min(low, float(det.min())), max(high, float(det.max()))
            folded |= det <= 0.
    return dict(field_min=low, field_max=high, folded_cells=int(folded.sum()))


def boundary(field, meshes, edited):
    """Measure the frame and displacement outside the union of edited faces."""
    frame = max(abs(field[[0, -1]]).max(), abs(field[:, [0, -1]]).max())
    moved = np.any(np.abs(field) > .0005, axis=2)
    ys = np.flatnonzero(moved.any(1))
    xs = np.flatnonzero(moved.any(0))
    if not len(xs):
        return dict(frame_edge=frame, nearby=0., distant=0., idle_px=0., field_min=1.,
                    field_max=1., folded_cells=0)
    x0, y0 = max(0, xs[0]-3), max(0, ys[0]-3)
    tile = field[y0:ys[-1]+4, x0:xs[-1]+4]
    radii = np.full(tile.shape[:2], np.inf, np.float32)
    base_width = np.ones(tile.shape[:2], np.float32)
    idle = 0.
    for p, active in zip(meshes, edited):
        if not active:
            unedited, _ = project(field, p)
            idle = max(idle, np.linalg.norm(unedited-p, axis=1).max())
            continue
        span = max(1., float(np.linalg.norm(p[234]-p[454])))
        mask = np.ones(tile.shape[:2], np.uint8)
        hull = np.rint(p[portrait._OVAL]-[x0, y0]).astype(np.int32)
        cv2.fillPoly(mask, [hull], 0)
        normalized = cv2.distanceTransform(mask, cv2.DIST_L2, 3)/span
        base_width[normalized < radii] = span
        np.minimum(radii, normalized, out=radii)
    motion = cv2.magnitude(tile[..., 0], tile[..., 1])/base_width
    return dict(frame_edge=frame, nearby=100.*motion[radii > .06].max(initial=0.),
                distant=100.*motion[radii > .15].max(initial=0.), idle_px=idle,
                **jacobians(tile))


def observations(path, preview_edge=1440):
    """Fresh source measurements before any optional face fitting."""
    doc = engine.load_document(path)
    work = engine.prepare_preview(doc, preview_edge)
    proxy = engine.prepare_preview(work, 1100)
    faces = batch._detect(work)
    row = dict(id=path.stem, file=path.name, digest=doc.source_hash, size=[doc.width, doc.height],
               analysis_size=[proxy.width, proxy.height], people=[])
    for i, face in enumerate(faces):
        data = analysis.analyze_document(work, {"face": face}, intent="cover", look="signature",
                                         scope="shape", face_preset="none", shape=100., strength=92.)
        row["people"].append(dict(index=i, face=face, stats=data["measurements"]))
    return row


def dimensions(row, edge):
    longest = max(row["size"])
    return tuple(max(2, round(min(1., edge/longest)*v)) for v in row["size"])


def parameters(row, form, amount, fitted=True):
    from qingying.fit_face import fit
    width, height = row.get("analysis_size", dimensions(row, 1100))
    settings = []
    for person in row["people"]:
        stats = person["stats"]
        patch = {}
        if stats.get("shape_ok"):
            if fitted:
                patch, _ = fit(person["face"], width, height, form, stats, amount)
            else:
                patch = beauty.form_patch(form, stats, amount)
        settings.append({"face": person["face"], "params": patch})
    return settings


def measure(row, form, amount, edge, fitted=True):
    settings = parameters(row, form, amount, fitted)
    active = [any(person["params"].values()) for person in settings]
    if not any(active):
        return []
    width, height = dimensions(row, edge)
    field = probe(width, height, settings)
    meshes = [np.asarray(p["face"]["landmarks"])*[width-1, height-1] for p in settings]
    shared = boundary(field, meshes, active)
    result = []
    for idx, vertices in enumerate(meshes):
        if not active[idx]:
            continue
        changed, error = project(field, vertices)
        if error > .05:
            raise ValueError(f"Forward solve residual {error:.3f}px for {row['id']} {form}")
        stats = row["people"][idx]["stats"]
        metrics = {**shared, **mesh_distortion(vertices, changed), **proportions(vertices, changed)}
        meta = dict(name=row["id"], person=idx+1, form=form, amount=amount, fitted=bool(fitted),
                    w=width, h=height, span=round(float(np.linalg.norm(vertices[234]-vertices[454])), 2),
                    yaw=round(stats["yaw_proxy"], 5), gap=round(stats.get("smile_gap", 0.), 5),
                    contact=round(stats.get("contour_contact", 0.), 5), error=round(error, 6))
        meta.update({k: round(float(v), 6) if not isinstance(v, (int, str)) else v for k, v in metrics.items()})
        result.append(meta)
    return result


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(records, amounts, edge, out, compare):
    """Compare both paths on the exact same records and sampling grid."""
    totals = []
    for i, row in enumerate(records):
        for amount in amounts:
            for form in beauty.SHAPES:
                for fitted in ([False, True] if compare else [True]):
                    totals.extend(measure(row, form, amount, edge, fitted))
        if (i+1)%10 == 0:
            print(f"{i+1}/{len(records)} photos, {len(totals)} measurements", flush=True)
    _write_csv(out/"geometry.csv", totals)
    return totals


def _crop_panel(image, box, size=364):
    left, top, right, bottom = box
    part = image[top:bottom, left:right]
    factor = min(size/part.shape[1], size/part.shape[0])
    w, h = round(part.shape[1]*factor), round(part.shape[0]*factor)
    x, y = (size-w)//2, (size-h)//2
    output = np.full((size+30, size, 3), .079, np.float32)
    interp = cv2.INTER_CUBIC if factor > 1. else cv2.INTER_AREA
    output[y:y+h, x:x+w] = cv2.resize(part, (w, h), interpolation=interp)
    return output


def proof(row, path, index, amount, out):
    """Render all six fitted directions. Only geometry changes in this proof."""
    if not 0 <= index < len(row["people"]):
        raise ValueError(f"Missing person {index+1} in {row['id']}")
    doc = engine.load_document(path)
    if doc.source_hash != row["digest"]:
        raise ValueError(f"Source changed during review: {path.name}")
    work = engine.prepare_preview(doc, 1440)
    original = engine.render(work, {})
    landmarks = row["people"][index]["face"]["landmarks"]
    points = np.asarray(landmarks)*[work.width-1, work.height-1]
    center = (points.min(axis=0)+points.max(axis=0))*.5
    radius = float(np.max(np.ptp(points, axis=0)))*.645
    box = np.rint(np.concatenate([np.maximum(center-radius, 0.),
                  np.minimum(center+radius, [work.width, work.height])])).astype(int)
    panels = []
    aligned = {}
    for form in ("original", *beauty.SHAPES):
        title = form
        if form == "original":
            image = original
        else:
            settings = parameters(row, form, amount, fitted=True)
            image, _ = geometry.apply_geometry(original, settings[0]["face"], settings[0]["params"],
                                               people=settings[1:])
            if not any(settings[index]["params"].values()):
                title += "  /  skipped"
            if form in ("round", "strong"):
                field = probe(work.width, work.height, settings)
                aligned[form], _ = project(field, points)
        panel = _crop_panel(image, box)
        cv2.putText(panel, title, (10, panel.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (.87, .88, .94), 1)
        panels.append(panel)
    trace = original*.41
    for form, ink in (("round", (1., .72, .22)), ("strong", (.04, .98, .85))):
        for group in (portrait._OVAL, portrait._LEFT_EYE, portrait._RIGHT_EYE, portrait._LIPS,
                      portrait._LEFT_BROW, portrait._RIGHT_BROW, portrait._LOWER_NOSE):
            poly = np.rint(aligned[form][group]).astype(np.int32)
            cv2.polylines(trace, [poly], True, ink, max(1, round(radius*.004)))
    panel = _crop_panel(trace, box)
    cv2.putText(panel, "round  /  strong", (10, panel.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (.87, .88, .94), 1)
    panels.append(panel)
    result = np.vstack((np.hstack(panels[:4]), np.hstack(panels[4:])))
    Image.fromarray(np.uint8(np.clip(result*255.+.5, 0., 255.))).save(out, quality=98, subsampling=0)


def _sources(paths):
    photos = []
    for path in paths:
        if path.is_dir():
            photos.extend(sorted(p for p in path.iterdir()
                                 if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")))
        else:
            photos.append(path.resolve(strict=True))
    unique, digests, stems = [], set(), {}
    for path in photos:
        key = path.stem.casefold()
        digest = engine.hash_file(path)
        if key in stems and stems[key] != digest:
            raise ValueError(f"Different photos share a file stem: {path.stem}")
        stems[key] = digest
        if digest in digests:
            continue
        unique.append(path)
        digests.add(digest)
    if not unique:
        raise ValueError("No photographs selected")
    return unique


def run(args):
    cv2.setNumThreads(1)
    amounts = args.amount or [74., 100.]
    if not 320 <= args.edge <= 2304 or any(not 0. < v <= 100. for v in amounts):
        raise ValueError("Use an edge of 320 to 2304 px and strengths in (0, 100]")
    files = _sources(args.inputs)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Select an empty output directory")
    args.out.mkdir(exist_ok=True, parents=True)
    items = [observations(path) for path in files]
    index = {row["id"]: (row, path) for row, path in zip(items, files)}
    if args.save_meshes:
        (args.out/"observations.json").write_text(
            json.dumps(items, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    rows = evaluate(items, amounts, args.edge, args.out, args.compare)
    applied = {(r["name"], r["person"]) for r in rows if r["fitted"]}
    manifest = []
    for record, path in zip(items, files):
        if engine.hash_file(path) != record["digest"]:
            raise RuntimeError(f"Source changed: {path.name}")
        people = record["people"]
        manifest.append(dict(name=record["id"], file=record["file"], sha256=record["digest"],
                             detected=len(people), eligible=sum(bool(p["stats"].get("shape_ok")) for p in people),
                             fitted=sum((record["id"], i+1) in applied for i in range(len(people)))))
    _write_csv(args.out/"sources.csv", manifest)
    for selector in args.proof:
        stem, _, person = selector.partition("@")
        row, photo = index[stem]
        idx = int(person or 1)-1
        for amount in amounts:
            target = args.out/f"{row['id']}-{idx+1}-{amount:g}.jpg"
            proof(row, photo, idx, amount, target)
    accepted = [r for r in rows if r["fitted"]]
    summary = dict(
        photos=len(items), detected=sum(m["detected"] for m in manifest), applied=len(applied),
        cases=len(accepted), edge=args.edge, strengths=amounts,
        max_residual_px=max((r["error"] for r in accepted), default=None),
        max_border_px=max((r["frame_edge"] for r in accepted), default=None),
        cases_with_folds=sum(r["folded_cells"] > 0 for r in accepted),
        cases_with_reversed_triangles=sum(r["reversed_triangles"] > 0 for r in accepted))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--edge", default=1080, type=int, help="Long edge of measured grid")
    parser.add_argument("--amount", type=float, action="append", help="Repeat to test multiple strengths")
    parser.add_argument("--compare", action="store_true", help="Also measure the pre-fit recommendation")
    parser.add_argument("--save-meshes", action="store_true", help="Store landmarks locally for inspection")
    parser.add_argument("--proof", action="append", default=[], help="File stem or stem@person, starting at 1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("inputs", type=Path, nargs="+", help="Images or folders of JPEG/PNG/TIFF photographs")
    try:
        run(parser.parse_args())
    finally:
        portrait.close_models()
