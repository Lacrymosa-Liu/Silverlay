"""Manual fine-hair cleanup using local, non-generative float inpainting.

Only the user's thin strokes are reconstructed from nearby pixels. This does
not identify hair, alter a hairstyle, or synthesize missing background detail.
Match the material on opposite banks of a thin stroke, including repeating
texture. Keep the float Navier-Stokes fallback for broad strokes and pixels
that cannot be bracketed by visible donors at the edge of the photograph.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


MAX_STROKES = 200
MAX_POINTS_PER_STROKE = 2000
MAX_TOTAL_POINTS = 100_000
RADIUS_RANGE = (.0001, .02)
# A stroke is only repaired from donors right next to it: at least this many
# usable pixels, and this fraction of the ring around the stroke. A strand whose
# neighbours are all transparent/protected is left untouched rather than filled
# from a few remote pixels.
MIN_NEAR_DONORS = 8
NEAR_DONOR_FRACTION = .3
# Limit exceptional broad gestures before allocating work planes. Fine hairs
# normally occupy a tiny fraction of this. Split a huge selection into strokes.
MAX_ROI_PIXELS = 4_000_000


def _number(value: Any, low: float, high: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} 必须是数字")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} 必须在 {low:g} 到 {high:g} 范围内")
    return result


def _validated_strokes(state: dict) -> list[tuple[np.ndarray, float, float]]:
    if not isinstance(state, dict):
        raise ValueError("去碎发记录必须是对象")
    strokes = state.get("hair_cleanup", [])
    if not isinstance(strokes, list) or len(strokes) > MAX_STROKES:
        raise ValueError(f"去碎发最多支持 {MAX_STROKES} 笔")
    result = []
    total = 0
    for stroke in strokes:
        if not isinstance(stroke, dict) or set(stroke) != {"points", "radius", "strength"}:
            raise ValueError("每笔去碎发需要 points、radius 和 strength")
        points = stroke["points"]
        if not isinstance(points, list) or not 1 <= len(points) <= MAX_POINTS_PER_STROKE:
            raise ValueError(f"每笔去碎发需要 1 到 {MAX_POINTS_PER_STROKE} 个点")
        total += len(points)
        if total > MAX_TOTAL_POINTS:
            raise ValueError("去碎发总点数超过 100000")
        clean = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("去碎发坐标必须是 [x, y]")
            clean.append([_number(point[0], 0, 1, "横坐标"), _number(point[1], 0, 1, "纵坐标")])
        radius = _number(stroke["radius"], *RADIUS_RANGE, "去碎发半径")
        strength = _number(stroke["strength"], 0, 1, "去碎发力度")
        result.append((np.asarray(clean, dtype=np.float32), radius, strength))
    return result


def _stroke_coverage(shape: tuple[int, int], points: np.ndarray, radius_norm: float):
    """Return a bounded ROI and antialiased capsule coverage of the actual path."""
    height, width = shape
    radius = radius_norm * width
    search = max(2.0, min(12.0, radius * 1.8))
    points = points * np.array([max(1, width-1), max(1, height-1)], np.float32)
    # A single preview-pixel fraction removes redundant mouse samples while
    # preserving curved strands. Each segment uses a tight work rectangle.
    if len(points) > 2:
        points = cv2.approxPolyDP(points.reshape(-1, 1, 2), .2, False).reshape(-1, 2)
    margin = radius + search + 3
    x0 = max(0, int(math.floor(float(points[:, 0].min())-margin)))
    y0 = max(0, int(math.floor(float(points[:, 1].min())-margin)))
    x1 = min(width, int(math.ceil(float(points[:, 0].max())+margin+1)))
    y1 = min(height, int(math.ceil(float(points[:, 1].max())+margin+1)))
    if (x1-x0)*(y1-y0) > MAX_ROI_PIXELS:
        raise ValueError("这笔去碎发区域过大，请分段描绘少量碎发")
    coverage = np.zeros((y1-y0, x1-x0), np.float32)
    local = points - [x0, y0]
    support = radius + .5  # pixel coverage, including subpixel-width strokes
    feather = max(.6, min(2.5, radius*.3))
    segments = zip(local[:-1], local[1:]) if len(local) > 1 else [(local[0], local[0])]
    for a, b in segments:
        xa = max(0, int(math.floor(min(a[0], b[0])-support)))
        ya = max(0, int(math.floor(min(a[1], b[1])-support)))
        xb = min(x1-x0, int(math.ceil(max(a[0], b[0])+support+1)))
        yb = min(y1-y0, int(math.ceil(max(a[1], b[1])+support+1)))
        yy, xx = np.ogrid[ya:yb, xa:xb]
        dx, dy = xx.astype(np.float32)-a[0], yy.astype(np.float32)-a[1]
        segment = b-a
        length2 = float(segment @ segment)
        if length2 > 1e-8:
            t = np.clip((dx*segment[0]+dy*segment[1])/length2, 0, 1)
            distance = np.sqrt((dx-t*segment[0])**2+(dy-t*segment[1])**2)
        else:
            distance = np.sqrt(dx*dx+dy*dy)
        weight = np.clip((support-distance)/feather, 0, 1)
        weight *= weight*(3-2*weight)
        patch = coverage[ya:yb, xa:xb]
        np.maximum(patch, weight, out=patch)
    return (x0, y0, x1, y1), coverage, search


def apply_hair_cleanup(rgb: np.ndarray, state: dict,
                       alpha: np.ndarray | None = None,
                       protected: np.ndarray | None = None) -> np.ndarray:
    """Return edited display-sRGB float32; never mutate RGB, state or alpha.

    Coordinates refer to the oriented source, before geometry. ``hair_cleanup``
    contains up to 200 strokes, each ``{points: [[nx,ny],...], radius: r,
    strength: s}``; r is image-width-normalized (.0001.. .02), s is 0..1.
    Each stroke has its own strength. No stroke or zero strengths is exact
    identity. Pixels outside stroke coverage remain bit-for-bit unchanged.

    Alpha is not returned or altered: the caller retains the original alpha.
    Transparent/partly transparent pixels are protected and excluded as color
    donors. This removes a strand against visible background, not an alpha matte.
    Fine deterministic neighboring texture can be continued; unique occluded
    objects cannot be reconstructed reliably by this local algorithm.

    ``protected`` (HxW, >0 = protected) is treated like transparency: never
    written and never used as a colour donor, whatever the strokes say.
    """
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 1 or not np.isfinite(source).all():
        raise ValueError("去碎发需要有限数值的 RGB 照片")
    a = None
    if alpha is not None:
        a = np.asarray(alpha, dtype=np.float32)
        if a.shape != source.shape[:2] or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
            raise ValueError("透明通道尺寸或数值无效")
    guard = None
    if protected is not None:
        guard = np.asarray(protected)
        if guard.shape != source.shape[:2]:
            raise ValueError("保护区尺寸与照片不一致")
        guard = guard > 0
    strokes = _validated_strokes(state)
    active = [s for s in strokes if s[2] > 0]
    if not active or min(source.shape[:2]) < 3:
        return source.copy()
    result = source.copy(order="C")
    for points, radius, strength in active:
        (x0, y0, x1, y1), coverage, search = _stroke_coverage(source.shape[:2], points, radius)
        opaque = np.ones(coverage.shape, bool) if a is None else a[y0:y1, x0:x1] >= .999999
        if guard is not None:
            opaque &= ~guard[y0:y1, x0:x1]
        coverage *= opaque
        selected = coverage > 0
        if not selected.any():
            continue
        unknown = selected | ~opaque
        reach = int(math.ceil(search))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach+1, 2*reach+1))
        band = (cv2.dilate(selected.astype(np.uint8), kernel) > 0) & ~selected
        near = np.count_nonzero(band & ~unknown)
        if near < max(MIN_NEAR_DONORS, NEAR_DONOR_FRACTION*np.count_nonzero(band)):
            continue
        patch = result[y0:y1, x0:x1]
        blend = coverage[selected]*np.float32(strength)
        if radius*source.shape[1] <= 12. and len(blend) <= 50_000 and selected.size <= 1_000_000:
            from .stray_restore import estimate
            target, supported = estimate(patch, selected, band & opaque, radius*source.shape[1], reach)
        else:
            target = np.empty((len(blend), 3), np.float32)
            supported = np.zeros(len(blend), bool)
        if not supported.all():
            mask = np.ascontiguousarray(unknown.astype(np.uint8)*255)
            for channel in range(3):
                plane = np.ascontiguousarray(patch[..., channel])
                # Do not let hidden RGB enter the solver, including at the
                # work-patch border. Keep float precision on all channels.
                if not opaque.all():
                    plane = plane.copy()
                    plane[~opaque] = 0.
                restored = cv2.inpaint(plane, mask, search, cv2.INPAINT_NS)
                target[~supported, channel] = restored[selected][~supported]
        before = patch[selected]
        values = before + (target-before)*blend[:, None]
        if not np.isfinite(values).all():
            raise ValueError("去碎发修复产生无效像素，请缩小修饰范围")
        patch[selected] = np.clip(values, 0, 1)
    return result
