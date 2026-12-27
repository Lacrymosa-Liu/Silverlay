"""Local, source-referenced hairline adjustment, positive toward the crown.

The manual trace in hair_geometry has its own historical sign. This module
never converts that trace. It locates a hair/forehead boundary on the clean
source, then moves a narrow band of the *current* pixels along the person's
head axis. The geometric field can also be applied to a coordinate grid.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from numbers import Real
import threading

import cv2
import numpy as np

from . import model_runtime
from .portrait import _LEFT_BROW, _RIGHT_BROW

# Measurements in an eye-aligned strip. A unit is one measured cheek span.
_UNITS = 280.
_WIDTH = 287
_HEIGHT = 225
_X0 = (_WIDTH - 1) / 2
_Y0 = _HEIGHT - 1
_MAX_TRAVEL = .057
_PLATEAU = .011 * _UNITS
# Shared source reduction retained by both the desktop and batch importer.
_EDGE = 1280
_MIN_FACE = .075 * _EDGE
_CACHE_SIZE = 64
_lock = threading.RLock()
_cache = OrderedDict()


@dataclass(frozen=True)
class _Result:
    status: str
    message: str
    # Rows of [observed edge, hair allowance, skin allowance, travel].
    profile: np.ndarray | None = None
    confidence: float = 0.


def close():
    with _lock:
        _cache.clear()


def _soft(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


def _smoothed(x, sigma):
    return cv2.GaussianBlur(np.asarray(x, np.float32)[None, :], (0, 1), sigma,
                            borderType=cv2.BORDER_REPLICATE)[0]


def _limited(values, slope, sigma):
    """Greatest slope-bounded minorant, softened inside the measured limit.

    A single column of background must not make the warp jump abruptly to
    zero. Propagate constraints from both directions, keeping every bound.
    """
    dx = np.arange(len(values), dtype=np.float32) * np.float32(slope)
    left = np.minimum.accumulate(values - dx) + dx
    right = np.minimum.accumulate((values + dx)[::-1])[::-1] - dx
    cap = np.maximum(0., np.minimum(values, np.minimum(left, right)))
    return np.minimum(cap, _smoothed(cap, sigma))


def _frame(face, width, height):
    """Return a frame from the eyes and cheeks, never from the canvas top."""
    if not isinstance(face, dict):
        return None
    try:
        p = np.asarray(face.get("landmarks"), np.float64)
    except (TypeError, ValueError):
        return None
    if (p.shape != (478, 2) or not np.isfinite(p).all() or
            np.any(p < 0.) or np.any(p > 1.)):
        return None
    p = p * [width - 1, height - 1]
    a, b = p[[33, 133]].mean(0), p[[263, 362]].mean(0)
    distance = float(np.linalg.norm(b - a))
    if distance < 3.:
        return None
    axis = (b - a) / distance
    down = np.array([-axis[1], axis[0]])
    if down @ (p[152] - p[10]) < 0:
        down = -down
    axes = np.stack((axis, down))
    span = float((p[454] - p[234]) @ axis)
    if span < 12.:
        return None
    origin = (a + b) * .5
    local = (p - origin) @ axes.T / span
    center = np.median(local[[9, 10, 151], 0])
    origin += axis * center * span
    local[:, 0] -= center
    return origin, axes, span, local


def _grid(frame):
    origin, axes, span, _ = frame
    xx = (np.arange(_WIDTH) - _X0) / _UNITS
    yy = (np.arange(_HEIGHT) - _Y0) / _UNITS
    return np.float32(origin + span * (xx[None, :, None] * axes[0] +
                                        yy[:, None, None] * axes[1]))


def _fit(rgb, semantic, valid, points):
    """Pick a coherent edge with occupied hair above and exposed skin below."""
    hair, face, accessory, background = cv2.split(semantic.astype(np.float32) / 255.)
    good = valid > 252
    brow = _Y0 + _UNITS * float(np.min(points[_LEFT_BROW + _RIGHT_BROW, 1]))
    if not 115. < brow < 215.:
        return _Result("pose", "眉眼位置不稳定，请改用手描发际线")
    y = np.arange(_HEIGHT)[:, None]
    x = np.arange(_WIDTH)
    center = np.abs(x - _X0) <= 46
    if good[25:int(brow)-14, center].mean() < .76:
        return _Result("cropped", "发际线附近超出画面，已保留原图")
    region = (y < brow - 10) & (y >= 14) & center
    if np.mean(hair[region] > .42) < .10:
        return _Result("no_hair", "没有足够的额前头发，已保留原图")
    if np.mean(accessory[region] > .3) > .038:
        return _Result("accessory", "额前有发饰或遮挡，请改用手描发际线")
    detail = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    gray = cv2.GaussianBlur(detail, (0, 0), 1.1)
    # Look both close to the transition and farther into the two materials.
    # This rejects isolated strands without assuming that all hair is dark.
    def side(img, lo, hi):
        size = hi - lo
        index = np.clip(np.arange(_HEIGHT) + lo, 0, _HEIGHT - 1)
        return cv2.boxFilter(img, -1, (3, size), anchor=(1, 0),
                             borderType=cv2.BORDER_REPLICATE)[index]
    up = side(hair, -20, -4)
    down = side(face, 4, 20)
    close = np.abs(side(gray, -7, -2) - side(gray, 2, 7))
    distant = np.abs(side(gray, -18, -6) - side(gray, 6, 18))
    evidence = (up + down) * .32 + np.minimum(up, down) * .20
    evidence += np.minimum(close, .40) * .43 + np.minimum(distant, .42) * .22
    evidence[(y < 18) | (y > brow - 31) | ~good] = 0.
    candidates = np.argmax(evidence, axis=0)
    choice = candidates, x
    trusted = ((up[choice] > .49) & (down[choice] > .50) &
               (evidence[choice] > .58) & (distant[choice] > .041) &
               (np.abs(x - _X0) <= .443 * _UNITS))
    if trusted[center].mean() < .56:
        return _Result("covered", "刘海或遮挡较多，无法确认额前发根")
    # Fit the observed arc, downweight stray local maxima and fill only short
    # gaps. A sustained interruption is never bridged by a guessed curve.
    first = np.interp(x, x[trusted], candidates[trusted])
    trend = _smoothed(first, 6.3)
    trusted &= np.abs(candidates - trend) < 14.
    if trusted[center].mean() < .54:
        return _Result("uncertain", "发缘过于分散，请改用手描发际线")
    joined = cv2.morphologyEx(trusted.astype(np.uint8)[None], cv2.MORPH_CLOSE,
                              np.ones((1, 20), np.uint8))[0]
    runs = np.flatnonzero(np.diff(np.r_[0, joined, 0])).reshape(-1, 2)
    runs = [(a, b) for a, b in runs if a < _X0 - 32 and b > _X0 + 32]
    if not runs or runs[0][1] - runs[0][0] < .39 * _UNITS:
        return _Result("covered", "可见发根不连续，请改用手描发际线")
    start, end = runs[0]
    use = (x >= start) & (x < end)
    trusted &= use
    curve = _smoothed(np.interp(x, x[trusted], candidates[trusted]), 4.6)
    slope = np.gradient(curve)
    central = center & use
    gap = brow - curve
    if (np.percentile(gap[central], 20) < .19 * _UNITS or
            np.median(gap[central]) < .207 * _UNITS or
            np.percentile(np.abs(slope[central]), 85) > 1.27 or
            np.median(distant[choice][central]) < .075):
        return _Result("covered", "额前留白不足或刘海遮挡，已保留原图")
    # Test the exposed forehead for crossing fringe, accessories and holes.
    middle = (y > curve + .050 * _UNITS) & (y < brow - .032 * _UNITS)
    visible = middle & central
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 15), np.uint8))
    clutter = (dark > .132) | (hair > .26) | (face < .42) | ~good
    if (np.mean(clutter[visible]) > .093 or
            np.percentile(np.mean(clutter & visible, axis=0)[central], 85) > .061):
        return _Result("covered", "额前有成束碎发或遮挡，请改用手描发际线")
    # Short pointed bangs can terminate well above the brows. Look for
    # narrow, persistent dark streaks *below* the presumed roots, and for
    # deep cast shadows whose straight edges would be bent by the warp.
    band = (y >= curve + 4) & (y <= curve + 18) & central
    streak = cv2.morphologyEx(detail, cv2.MORPH_BLACKHAT, np.ones((1, 11), np.uint8))
    strands = ((streak > .13) & band).sum(0) >= 6
    spread = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((1, 47), np.uint8))
    if (strands.sum() >= 2 or np.mean(streak[band] > .13) > .018 or
            np.mean(spread[visible] > .29) > .43):
        return _Result("covered", "发缘有刘海、碎发或强阴影，请改用手描发际线")
    # A large isolated turn at one temple is often a hanging side lock.
    # End the taper before the turn. Preserve a central continuous arc.
    abrupt = (np.abs(slope) > 1.78) & use
    left = np.flatnonzero(abrupt & (x < _X0 - 39))
    right = np.flatnonzero(abrupt & (x > _X0 + 39))
    if left.size:
        start = int(left[-1]) + 1
    if right.size:
        end = int(right[0])
    if end - start < .39 * _UNITS:
        return _Result("covered", "两侧发缘被遮挡，请改用手描发际线")
    curve = _smoothed(curve, 5.3)
    gap = brow - curve
    upper = (y < curve - 8) & ((hair < .25) | (background > .22) |
                                (accessory > .23) | ~good)
    ceiling = np.max(np.where(upper, y, 0), axis=0).astype(np.float32)
    ceiling = cv2.dilate(ceiling[None], np.ones((1, 9), np.uint8))[0]
    uppers = _limited(np.clip(curve - ceiling - 3., 0., .215 * _UNITS), .67, 4.5)
    lowers = _limited(np.clip(gap - .056 * _UNITS, 0., .209 * _UNITS), .67, 4.5)
    # Maintain a strip of unscaled hair roots. Beyond it the release is
    # continuous on both sides and stops before crown, brows or frame edges.
    taper = _soft(np.minimum(x - start, end - 1 - x) / (.18 * _UNITS))
    taper *= 1. - .36 * np.minimum(1., ((x - _X0) / (.414 * _UNITS))**2)
    limit = np.maximum(0., np.minimum(uppers, lowers) - _PLATEAU)
    travel = taper * np.minimum(np.minimum(.17 * gap, _MAX_TRAVEL * _UNITS), .35 * limit)
    travel = _limited(travel, .325, 6.)
    if np.percentile(travel[center], 60) < .022 * _UNITS:
        return _Result("limited", "发根附近可用空间不足，已保留原图")
    profile = np.stack((curve, uppers, lowers, travel), axis=1).astype(np.float32)
    profile.flags.writeable = False
    return _Result("ok", "已定位发际线，眉眼与头顶轮廓保留", profile,
                   round(float(np.mean(evidence[choice][trusted])), 4))


def _detect(doc, face):
    from .segmentation import _semantic
    rgb = model_runtime.analysis_image(doc, _EDGE)
    h, w = rgb.shape[:2]
    frame = _frame(face, w, h)
    if not frame or frame[2] < _MIN_FACE:
        return _Result("small", "面部过小，无法确认额前发根")
    _, axes, span, points = frame
    if abs(points[1, 0]) > .28 or axes[0, 0] < .49:
        return _Result("pose", "侧转或倾斜过大，请改用手描发际线")
    coords = _grid(frame)
    valid = ((coords[:, :, 0] >= 2) & (coords[:, :, 0] < w - 3) &
             (coords[:, :, 1] >= 2) & (coords[:, :, 1] < h - 3))
    patch = cv2.remap(rgb, coords, None, cv2.INTER_LINEAR)
    patch = np.uint8(np.clip(np.rint(patch * 255.), 0., 255.))
    stack, _ = _semantic(doc)
    sh, sw = stack.shape[:2]
    maps = coords * np.float32([(sw - 1) / (w - 1), (sh - 1) / (h - 1)])
    masks = cv2.remap(stack[..., [1, 3, 5, 0]], maps, None, cv2.INTER_LINEAR)
    return _fit(patch, masks, valid.astype(np.uint8) * 255, points)


def _observe(doc, face):
    if doc is None or not face:
        return _Result("no_face", "请先选择人物")
    ref = getattr(doc, "_analysis_source", None)
    source = (ref() if ref is not None else None) or doc
    if not _frame(face, source.width, source.height):
        return _Result("no_face", "缺少可靠的面部定位")
    key = None
    token = getattr(source, "source_hash", "")
    if token and len(token) == 64:
        points = np.asarray(face["landmarks"], np.float32)
        key = (token, source.width, source.height, bool(source.metadata.get("preview_only")),
               hashlib.sha256(points.tobytes()).digest())
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key]
    try:
        result = _detect(doc, face)
    except (OSError, RuntimeError, ImportError, ValueError, cv2.error):
        # A transient missing model must not be cached as a visual decision.
        return _Result("unavailable", "本地发肤分割不可用，已保留原图")
    if key is not None:
        model_runtime.register_close(close)
        with _lock:
            _cache[key] = result
            _cache.move_to_end(key)
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
    return result


def _position(profile, frame, *, border=False):
    origin, axes, span, _ = frame
    x = np.flatnonzero(profile[:, 3] > 0.)
    if border:
        x = np.arange(max(0, x[0] - 1), min(_WIDTH, x[-1] + 2))
    rows = profile[x]
    local = np.stack((x - _X0, rows[:, 0] - _Y0), axis=1)
    if border:
        top, bottom = local.copy(), local.copy()
        top[:, 1] -= rows[:, 1]
        bottom[:, 1] += rows[:, 2]
        local = np.vstack((top, bottom))
    return origin + (local @ axes) * (span / _UNITS)


def _bounds(profile, frame):
    corners = _position(profile, frame, border=True)
    lo = np.floor(corners.min(0) - 3.).astype(int)
    hi = np.ceil(corners.max(0) + 4.).astype(int)
    return tuple(int(k) for k in (*lo, *hi))


def _plan(doc, face, others):
    result = _observe(doc, face)
    if result.profile is None:
        return result
    ref = getattr(doc, "_analysis_source", None)
    source = (ref() if ref is not None else None) or doc
    w, h = source.width, source.height
    frame = _frame(face, w, h)
    if not frame:
        return _Result("small", "当前面部区域太小")
    x0, y0, x1, y1 = _bounds(result.profile, frame)
    if min(x0, y0) < 0 or x1 > w or y1 > h:
        return _Result("cropped", "发际线太靠近画面边缘，已保留原图")
    for person in others or ():
        if not isinstance(person, dict):
            continue
        box = person.get("bbox")
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            continue
        x, y, bw, bh = map(float, box)
        # Protect more than just the neighbour's face: include their fringe.
        if ((x - .08 * bw) * w < x1 and (x + 1.08 * bw) * w > x0 and
                (y - .37 * bh) * h < y1 and (y + 1.08 * bh) * h > y0):
            return _Result("overlap", "发际线靠近另一位人物，已保留原图")
    if source.alpha is not None and not (np.min(source.alpha[y0:y1, x0:x1]) >= 1.):
        return _Result("alpha", "移动区域有透明边界，已保留原图")
    if source is not doc:
        frame = _frame(face, doc.width, doc.height)
        if frame is None:
            return _Result("small", "当前预览太小，无法显示发际线")
        x0, y0, x1, y1 = _bounds(result.profile, frame)
        if min(x0, y0) < 0 or x1 > doc.width or y1 > doc.height:
            return _Result("cropped", "发际线太靠近预览边缘，已保留原图")
        if doc.alpha is not None and not (np.min(doc.alpha[y0:y1, x0:x1]) >= .999999):
            return _Result("alpha", "预览区域有透明边界，已保留原图")
    return result


def inspect(doc, face, others=()):
    """Inspect on a worker. Return only source-relative geometry and a status."""
    result = _plan(doc, face, others)
    data = {"status": result.status, "message": result.message}
    if result.profile is not None:
        frame = _frame(face, doc.width, doc.height)
        path = _position(result.profile, frame) / [doc.width - 1, doc.height - 1]
        samples = np.linspace(0, len(path) - 1, min(len(path), 41)).round().astype(int)
        travel = float(np.max(result.profile[:, 3])) / _UNITS
        data.update(points=path[samples].tolist(), travel_ratio=round(travel, 6),
                    max_pixels=round(travel * frame[2], 3), confidence=result.confidence)
    return data


def _distance(frame, profile, strength, box):
    """One-axis inverse field. The signed distance is in output pixels."""
    x0, y0, x1, y1 = box
    origin, axes, span, _ = frame
    yy, xx = np.ogrid[y0:y1, x0:x1]
    px = xx.astype(np.float32) - np.float32(origin[0])
    py = yy.astype(np.float32) - np.float32(origin[1])
    xx, yy = np.float32(axes * (_UNITS / span))
    x = px * xx[0] + py * xx[1] + _X0
    y = px * yy[0] + py * yy[1] + _Y0
    np.clip(x, 0., _WIDTH - 1.001, out=x)
    idx = x.astype(np.int32)
    frac = x - idx.astype(np.float32)

    def sample(k):
        column = profile[:, k]
        a = column[idx]
        return a + (column[idx + 1] - a) * frac

    # A positive slider raises the visible edge, so the inverse samples
    # toward the brows. At the moving edge, both sides translate equally.
    shift = sample(3) * np.float32(strength * .01)
    distance = y - (sample(0) - shift)
    span_out = np.where(distance < 0., sample(1) - shift, sample(2) + shift)
    t = (np.abs(distance) - _PLATEAU) / np.maximum(1., span_out - _PLATEAU)
    # Shift <= .35 of each source transition span. In the stretched half,
    # the local scale is >= 1 - 1.5*.35/1.35, well away from a fold.
    return (shift * np.float32(span / _UNITS)) * (1. - _soft(t))


def apply(doc, rgb, face, strength, others=(), checkpoint=None):
    """Apply to float32 display RGB, a scalar map, or an inverse-coordinate grid.

    Source pixels are immutable. An unavailable or disabled edit returns the
    input, so callers can also avoid an unnecessary full-size copy.
    """
    if (isinstance(strength, (bool, np.bool_)) or not isinstance(strength, Real)
            or not -100. <= float(strength) <= 100.):
        raise ValueError("自动发际线强度应在 -100 到 100 之间")
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim not in (2, 3) or (source.ndim == 3 and source.shape[2] != 3):
        raise ValueError("自动发际线需要 RGB 或单通道图像")
    if not strength or not face or doc is None:
        return source
    if checkpoint is not None:
        checkpoint()
    result = _plan(doc, face, others)
    if checkpoint is not None:
        checkpoint()
    if result.profile is None:
        return source
    h, w = source.shape[:2]
    frame = _frame(face, w, h)
    if not frame:
        return source
    x0, y0, x1, y1 = _bounds(result.profile, frame)
    if min(x0, y0) < 0 or x1 > w or y1 > h:
        return source
    # Every wholly opaque alpha plane is already invariant. Keep all
    # partially transparent edge pixels, including hidden RGB, untouched.
    if rgb is doc.alpha:
        return source
    from .resample import sample
    ax, ay = np.float32(frame[1][1])
    max_shift = float(np.max(result.profile[:, 3])) * frame[2] / _UNITS
    halo = int(np.ceil(abs(float(ay) * max_shift * strength * .01))) + 3
    dst = source.copy()
    tx = np.arange(x1 - x0, dtype=np.float32)[None, :]
    # Keep temporary grids bounded on large files. Include source samples
    # on either side of every tile to prevent a seam at the tile boundary.
    step = max(48, min(320, 520_000 // max(1, x1 - x0)))
    for top in range(y0, y1, step):
        if checkpoint is not None:
            checkpoint()
        end = min(top + step, y1)
        delta = _distance(frame, result.profile, float(strength), (x0, top, x1, end))
        if not np.any(delta):
            continue
        left = max(y0, top - halo)
        right = min(y1, end + halo)
        strip = np.ascontiguousarray(source[left:right, x0:x1])
        ty = np.arange(right - left, dtype=np.float32)[:, None]
        mx = np.broadcast_to(tx, strip.shape[:2]).copy()
        my = np.broadcast_to(ty, strip.shape[:2]).copy()
        rows = slice(top - left, end - left)
        mx[rows] += delta * ax
        my[rows] += delta * ay
        dst[top:end, x0:x1] = sample(strip, mx, my)[rows]
    return dst
