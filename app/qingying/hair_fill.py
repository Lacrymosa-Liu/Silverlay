"""Fill a selected hair part with real nearby hair texture, using aligned cloning.

This is a manual source-point tool, not a hair detector or image generator.
GIMP documents this established interaction at
https://docs.gimp.org/3.0/en/gimp-tool-clone.html . No GIMP code is included.
OpenCV (Apache-2.0) supplies float remapping and the distance transform. A soft
brush, a bounded colour offset and soft illumination matching around the
painted region blend the donor. Poisson cloning is deliberately not used: the bright scalp must not set
the cloned hair's brightness, and cv.seamlessClone is an 8-bit RGB operation.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .hair import MAX_POINTS_PER_STROKE, MAX_ROI_PIXELS, MAX_STROKES, MAX_TOTAL_POINTS, RADIUS_RANGE, _number


def _validated_strokes(state: dict) -> list[tuple[np.ndarray, float, float, np.ndarray]]:
    if not isinstance(state, dict):
        raise ValueError("发缝填充记录必须是对象")
    strokes = state.get("hair_fill", [])
    if not isinstance(strokes, list) or len(strokes) > MAX_STROKES:
        raise ValueError(f"发缝填充最多支持 {MAX_STROKES} 笔")
    result, total = [], 0
    for stroke in strokes:
        if not isinstance(stroke, dict) or set(stroke) != {"points", "radius", "strength", "source"}:
            raise ValueError("每笔发缝填充需要 points、radius、strength 和 source")
        points = stroke["points"]
        if not isinstance(points, list) or not 1 <= len(points) <= MAX_POINTS_PER_STROKE:
            raise ValueError(f"每笔发缝填充需要 1 到 {MAX_POINTS_PER_STROKE} 个点")
        total += len(points)
        if total > MAX_TOTAL_POINTS:
            raise ValueError("发缝填充总点数超过 100000")
        def point(value):
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("发缝填充坐标必须是 [x, y]")
            return [_number(value[0], 0, 1, "横坐标"), _number(value[1], 0, 1, "纵坐标")]
        points = np.asarray([point(p) for p in points], np.float32)
        donor = np.asarray(point(stroke["source"]), np.float32)
        radius = _number(stroke["radius"], *RADIUS_RANGE, "发缝填充半径")
        strength = _number(stroke["strength"], 0, 1, "发缝填充力度")
        result.append((points, radius, strength, donor))
    return result


def _stroke_patch(shape: tuple[int, int], points: np.ndarray, radius_norm: float):
    """A continuous soft capsule brush, with extra untouched pixels for blending."""
    h, w = shape
    radius = radius_norm*w
    pts = points*np.array([max(w-1, 1), max(h-1, 1)], np.float32)
    if len(pts) > 2:
        pts = cv2.approxPolyDP(pts.reshape(-1, 1, 2), .2, False).reshape(-1, 2)
    margin = radius*1.65+3
    x0 = max(0, math.floor(float(pts[:, 0].min())-margin))
    y0 = max(0, math.floor(float(pts[:, 1].min())-margin))
    x1 = min(w, math.ceil(float(pts[:, 0].max())+margin+1))
    y1 = min(h, math.ceil(float(pts[:, 1].max())+margin+1))
    if (x1-x0)*(y1-y0) > MAX_ROI_PIXELS:
        raise ValueError("这笔发缝填充区域过大，请分段描绘")
    distance = np.full((y1-y0, x1-x0), np.inf, np.float32)
    local = pts-np.array([x0, y0], np.float32)
    support = radius+.5
    segments = zip(local[:-1], local[1:]) if len(local) > 1 else [(local[0], local[0])]
    for a, b in segments:
        xa = max(0, math.floor(float(min(a[0], b[0]))-support))
        ya = max(0, math.floor(float(min(a[1], b[1]))-support))
        xb = min(x1-x0, math.ceil(float(max(a[0], b[0]))+support+1))
        yb = min(y1-y0, math.ceil(float(max(a[1], b[1]))+support+1))
        yy, xx = np.ogrid[ya:yb, xa:xb]
        dx, dy = xx.astype(np.float32)-a[0], yy.astype(np.float32)-a[1]
        line = b-a
        length2 = float(line@line)
        if length2 > 1e-8:
            t = np.clip((dx*line[0]+dy*line[1])/length2, 0, 1)
            dist = np.sqrt((dx-t*line[0])**2+(dy-t*line[1])**2)
        else:
            dist = np.sqrt(dx*dx+dy*dy)
        patch = distance[ya:yb, xa:xb]
        np.minimum(patch, dist, out=patch)
    weight = np.clip((support-distance)/max(.75, radius*.55), 0, 1)
    weight *= weight*(3-2*weight)
    # Outside-stroke ring is read only. It never becomes part of the brush.
    outside = np.asarray(weight == 0, np.uint8)
    edge_distance = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (outside > 0) & (edge_distance <= max(2., radius*.6))
    return (x0, y0, x1, y1), weight, ring


def _colour_offset(target: np.ndarray, donor: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Only tiny colour matching from similar perimeter pixels, never bare scalp."""
    if np.count_nonzero(ring) < 8:
        return np.zeros(3, np.float32)
    a, b = target[ring], donor[ring]
    lum_a = a@np.array([.2126, .7152, .0722], np.float32)
    lum_b = b@np.array([.2126, .7152, .0722], np.float32)
    comparable = np.abs(lum_a-lum_b) <= np.maximum(.035, lum_b*.3)
    comparable &= np.max(np.abs(a-b), axis=1) <= .09
    if np.count_nonzero(comparable) < 8:
        return np.zeros(3, np.float32)
    return np.clip(np.median(a[comparable]-b[comparable], axis=0), -.025, .025).astype(np.float32)


def _illumination(target, donor, valid, ring, radius, shift):
    """Transfer detail, avoiding a second highlight or dark stripe.

    Estimate illumination from the outside of the stroke only. A soft robust
    weight limits the influence of exposed bright scalp and stray highlights.
    The donor keeps its original high-frequency luminance, colour and alignment.
    With very few trustworthy samples keep the original bounded clone.
    """
    if radius <= 1.5 or np.count_nonzero(ring) < 24:
        return None
    lum = np.array([.2126, .7152, .0722], np.float32)
    ambient = target @ lum
    texture = donor @ lum
    weight = ring.astype(np.float32)/(.18+np.maximum(ambient, 0.))
    # Filter numerator and denominator together; forbidden samples have
    # exactly zero weight in both planes even if their RGB is nonzero.
    fields = np.stack((ambient*weight, weight, texture*valid, valid), axis=2)
    h, w = ring.shape
    sigma = max(2., radius*.82)
    if sigma > 9.:
        small = (max(1, round(w*6./sigma)), max(1, round(h*6./sigma)))
        fields = cv2.resize(fields, small, interpolation=cv2.INTER_AREA)
        fields = cv2.GaussianBlur(fields, (0, 0), 6., borderType=cv2.BORDER_CONSTANT)
        fields = cv2.resize(fields, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        fields = cv2.GaussianBlur(fields, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    around = fields[..., 0]/np.maximum(fields[..., 1], 1e-5)
    base = fields[..., 2]/np.maximum(fields[..., 3], 1e-5)
    delta = around-base-float(shift @ lum)
    confidence = np.clip((fields[..., 1]-.045)*6., 0., 1.)
    confidence *= np.clip((fields[..., 3]-.32)*2.7, 0., 1.)
    # Leave a matched source alone. An offset in display space preserves
    # measured strand contrast even when source and destination lighting differ.
    difference = np.clip((np.abs(delta)-.035)*14., 0., 1.)
    # Match some of the texture amplitude of a brighter surface without
    # flattening the sampled high-frequency donor contrast when lowering it.
    gain = np.clip((texture-base)/(.12+base), -.75, .75)
    factor = 1.+np.where(delta>0., .60, .18).astype(np.float32)*gain
    return np.clip(delta, -.29, .23)*difference*confidence*.90*factor


def _remap_translated(source, map_x, map_y, border=0):
    """Sample the same INTER_LINEAR grid on frames beyond OpenCV's short limit.

    The maps are translation-only, so each 1024px destination tile needs at
    most 1027px of source. Keep a one-pixel halo for bilinear edge samples.
    The normal-size path remains bit-for-bit the original OpenCV operation.
    """
    def sample(src, mx, my):
        if src.dtype == np.bool_:
            # Even 1/1024 coverage at a bilinear corner must block the donor.
            # Use float only for the touched tiles of a full-size guard.
            src = src.astype(np.float32)
        return cv2.remap(src, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    if source.dtype != np.bool_ and max(*source.shape[:2], *map_x.shape) < 32767:
        return sample(source, map_x, map_y)
    h,w=source.shape[:2]
    dtype = np.float32 if source.dtype == np.bool_ else source.dtype
    out=np.full((*map_x.shape,*source.shape[2:]),border,dtype=dtype)
    for y in range(0,map_x.shape[0],1024):
        for x in range(0,map_x.shape[1],1024):
            tile=np.s_[y:y+1024,x:x+1024]
            mx,my=map_x[tile],map_y[tile]
            left=max(0,math.floor(float(mx.min()))-1)
            top=max(0,math.floor(float(my.min()))-1)
            right=min(w,math.ceil(float(mx.max()))+2)
            bottom=min(h,math.ceil(float(my.max()))+2)
            if left < right and top < bottom:
                out[tile]=sample(source[top:bottom,left:right],mx-left,my-top)
    return out


def apply_hair_fill(rgb: np.ndarray, state: dict,
                    alpha: np.ndarray | None = None,
                    protected: np.ndarray | None = None) -> np.ndarray:
    """Return display-sRGB float32 with real sampled hair inside manual strokes.

    ``hair_fill`` is a list of ``{points:[[nx,ny],...], radius:r, strength:s,
    source:[nx,ny]}``. The source corresponds to the first destination point;
    that translation stays fixed for the entire stroke, so hair strands stay
    spatially continuous. Points are normalized in the EXIF-oriented image,
    before geometry. Radius is a fraction of image width, .0001.. .02. Strength
    is per stroke, 0..1. Limits match hair_cleanup: 200 strokes, 2000 points each,
    100000 points total and at most four million pixels per working ROI.

    Source pixels always come from this call's original RGB, avoiding feedback
    when paths overlap. Source outside the image, transparent donor pixels and
    partially transparent destination pixels are protected, not reflected or
    tiled. Alpha is not returned or changed. Nothing outside actual brush
    coverage changes. Empty/zero-strength states are exactly unchanged.
    Choose donor hair with matching direction and lighting; this operation does
    not grow hair, rotate strands, or infer hidden hairstyle structure.

    protected (HxW, >0 = protected) is never written and never sampled:
    a destination pixel whose donor touches protection is left unchanged.
    """
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 1 or not np.isfinite(source).all():
        raise ValueError("发缝填充需要有限数值的 RGB 照片")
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
    result = source.copy(order="C")
    if not active:
        return result
    h, w = source.shape[:2]
    scale = np.array([max(w-1, 1), max(h-1, 1)], np.float32)
    for points, radius, strength, source_point in active:
        offset = (source_point-points[0])*scale
        if np.max(np.abs(offset)) < 1e-5:
            continue
        (x0, y0, x1, y1), weight, ring = _stroke_patch((h, w), points, radius)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        map_x, map_y = xx+offset[0], yy+offset[1]
        valid = (map_x >= 0) & (map_y >= 0) & (map_x <= w-1) & (map_y <= h-1)
        if a is not None:
            donor_alpha = _remap_translated(a, map_x, map_y)
            valid &= (donor_alpha >= .999999) & (a[y0:y1, x0:x1] >= .999999)
        if guard is not None:
            donor_guard = _remap_translated(guard, map_x, map_y, border=1)
            valid &= (donor_guard <= 0) & ~guard[y0:y1, x0:x1]
        weight *= valid
        selected = weight > 0
        if not selected.any():
            continue
        donor = _remap_translated(source, map_x, map_y)
        target_original = source[y0:y1, x0:x1]
        ring &= valid
        shift = _colour_offset(target_original, donor, ring)
        light = _illumination(target_original, donor, valid, ring, radius*w, shift)
        target = result[y0:y1, x0:x1]
        sampled = donor[selected]+shift
        if light is not None:
            sampled += light[selected, None]
        np.clip(sampled, 0, 1, out=sampled)
        blend = (weight[selected]*np.float32(strength))[:, None]
        target[selected] += (sampled-target[selected])*blend
    return result
