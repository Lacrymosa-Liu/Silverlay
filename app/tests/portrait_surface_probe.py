"""Matched-coordinate observations for --isolate-surface, never a beauty score."""
from __future__ import annotations

import cv2
import numpy as np

from qingying import hair_specs, geometry, people, portrait
from qingying.portrait_specs import EXTRA_BODY, EXTRA_GEOMETRY


def active_surface(params, state):
    """Keep the primary sitter's local pass. Give neighbours zero edits."""
    skip = set((*hair_specs.PERSON, *geometry.ALL_FACE_KEYS, *EXTRA_GEOMETRY,
                *EXTRA_BODY, "body_skin_sync"))
    patch = {k: params[k] for k in people.PERSON_KEYS if k not in skip and k in params}
    rows = [dict(row, params={}) for row in state.get("people", [])]
    return patch, dict(state, people=rows)


def _area(shape, face, indices):
    h, w = shape
    p = np.float32(face["landmarks"]) * np.float32([w-1, h-1])
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(p[indices]).astype(np.int32)], 1)
    return mask, float(np.linalg.norm(p[234]-p[454]))


def _changes(delta, mask):
    values = delta[mask]
    if not len(values):
        return {"pixels": 0}
    peak = values.max(axis=1)
    return {"pixels": len(peak), "changed": int((peak > 2).sum()),
            "mae": round(float(values.mean()), 4), "peak": int(peak.max()),
            "p99": round(float(np.percentile(peak, 99)), 3)}


def _bands(lab, span):
    light = lab[..., 0]
    mid = cv2.GaussianBlur(light, (0, 0), max(.78, .003 * span))
    low = cv2.GaussianBlur(light, (0, 0), max(2.8, .020 * span))
    return light-mid, mid-low


def _complexion(before, after, skin, span):
    """Use the same relatively flat pixels for both frequency estimates."""
    if skin.sum() < 120:
        return {}
    original, result = [cv2.cvtColor(a.astype(np.float32)/255., cv2.COLOR_RGB2Lab)
                        for a in (before, after)]
    fine, middle = _bands(original, span)
    fine2, middle2 = _bands(result, span)
    flat = skin & (np.abs(middle) <= np.percentile(np.abs(middle[skin]), 78))

    def ratio(a, b):
        denom = np.mean(np.abs(a[flat]))
        if denom > .08:
            return round(float(np.mean(np.abs(b[flat])) / denom), 4)
        return None

    return dict(samples=int(flat.sum()), fine_ratio=ratio(fine, fine2),
                middle_ratio=ratio(middle, middle2),
                lab_shift=np.median(result[flat]-original[flat], axis=0).round(3).tolist())


def observe(before, after, stack, face, neighbours):
    """Inspect the covering *inside* the face separately from the outer join.

    The semantic guide is calculated on the source, so it cannot move with
    an edit. It is fallible and must be checked against the native crops.
    """
    shape = stack.shape[:2]
    oval, span = _area(shape, face, portrait._OVAL)
    inward = cv2.distanceTransform(oval, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1-oval, cv2.DIST_L2, 5)
    core = inward > .035*span
    join = (outside < .09*span) & ~core
    skin = (stack[..., 3] > 187) & (portrait.make_skin_mask(shape, face, precise=True) > .7)
    zones = dict(face=skin)
    for i, label in enumerate(("background", "hair", "body", "skin", "clothes", "accessories")):
        if i != 3:
            zones[label] = (stack[..., i] > 182) & core
            zones[label+"_join"] = (stack[..., i] > 202) & join
    for label, indices in (("lip", portrait._LIPS), ("left_eye", portrait._LEFT_EYE),
                           ("right_eye", portrait._RIGHT_EYE)):
        zone, _ = _area(shape, face, indices)
        zones[label] = zone.astype(bool)
    for i, neighbour in enumerate(neighbours):
        zone, breadth = _area(shape, neighbour, portrait._OVAL)
        zones[f"person_{i+2}"] = cv2.distanceTransform(zone, cv2.DIST_L2, 5) > .02*breadth
    delta = cv2.absdiff(before, after)
    return dict(bands=_complexion(before, after, skin, span),
                areas={k: _changes(delta, mask) for k, mask in zones.items()})


def cheek_windows(shape, face):
    """Fix both windows on the source. Their wider context stays unscaled."""
    h, w = shape
    dx, dy = min(w, 390), min(h, 266)
    p = np.asarray(face["landmarks"]) * [w-1, h-1]
    windows = {}
    for side, i, j, corner in (("left", 33, 133, 61), ("right", 362, 263, 291)):
        center = (p[i]+p[j])*.245 + p[corner]*.51
        x, y = np.clip(np.rint(center).astype(int) - [dx//2, dy//2], 0, [w-dx, h-dy])
        windows["cheek_" + side] = np.s_[y:y+dy, x:x+dx]
    return windows


def _relief(source, output, skin, span):
    """Measure signed correspondence as well as energy in a pore-sized band."""
    radius = .005*span
    border = max(4, int(np.ceil(3.*radius)))
    if span < 165. or min(skin.shape) <= 2*border:
        return {}
    keep = skin.copy()
    keep[:border] = keep[-border:] = False
    keep[:, :border] = keep[:, -border:] = False
    if keep.sum() < 180:
        return {}

    def band(rgb):
        light = cv2.cvtColor(rgb.astype(np.float32)/255., cv2.COLOR_RGB2Lab)[..., 0]
        small = cv2.GaussianBlur(light, (0, 0), max(.60, .0018*span))
        middle = cv2.GaussianBlur(light, (0, 0), radius)
        return small-middle

    old = band(source)
    # Use the same coordinates in both versions and leave stronger edges out.
    keep &= np.abs(old) <= np.percentile(np.abs(old[keep]), 94.)
    a, b = old[keep], band(output)[keep]
    result = dict(samples=int(a.size))
    if np.mean(np.abs(a)) > .08:
        result["ratio"] = round(float(np.mean(np.abs(b))/np.mean(np.abs(a))), 4)
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        if norm > 1e-6:
            result["similarity"] = round(float(np.clip(a @ b / norm, -1., 1.)), 4)
    return result


def cheek_relief(shape, face, stack, windows, source, output):
    """Score aligned native pixels, using only the source guide for selection."""
    h, w = shape
    gh, gw = stack.shape[:2]
    skin = ((stack[..., 3] > 187) &
            (portrait.make_skin_mask((gh, gw), face, precise=True) > .7))
    pts = np.asarray(face["landmarks"]) * [w-1, h-1]
    span = float(np.linalg.norm(pts[234]-pts[454]))
    result = {}
    for key, (ys, xs) in windows.items():
        # Pixel centres in the export and the fixed analysis proxy.
        y = np.minimum(gh-1, ((np.arange(ys.start, ys.stop)+.5)*gh/h).astype(int))
        x = np.minimum(gw-1, ((np.arange(xs.start, xs.stop)+.5)*gw/w).astype(int))
        result[key] = _relief(source[key], output[key], skin[np.ix_(y, x)], span)
    return result
