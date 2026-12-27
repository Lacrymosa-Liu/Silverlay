"""Move a user-traced hairline by locally resampling existing pixels.

The open guide is expressed in the EXIF-oriented source image coordinates. Its
end-to-end direction defines a normal facing down in the image (right for an
exactly vertical guide). Reversing the tracing order has no effect. This module
does not detect a hairline, synthesize hair, or reinterpret forehead landmarks.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


MAX_HAIRLINE_POINTS = 2000
MIN_RADIUS = .005
MAX_RADIUS = .2
MAX_SHIFT_FRACTION = .3


def _number(value: Any, low: float, high: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{label}必须是有限数字")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label}必须在 {low:g} 到 {high:g} 范围内")
    return value


def _guide(hairline: dict, width: int, height: int) -> tuple[np.ndarray, float]:
    if not isinstance(hairline, dict) or set(hairline) != {"points", "radius"}:
        raise ValueError("发际线需要 points 开放引导线和 radius 影响半径")
    values = hairline["points"]
    if not isinstance(values, (list, tuple, np.ndarray)) or not 2 <= len(values) <= MAX_HAIRLINE_POINTS:
        raise ValueError(f"发际线引导线需要 2～{MAX_HAIRLINE_POINTS} 个点")
    points = []
    for point in values:
        if not isinstance(point, (list, tuple, np.ndarray)) or len(point) != 2:
            raise ValueError("发际线坐标必须是归一化 [x, y]")
        points.append([_number(point[0], 0, 1, "发际线横坐标"),
                       _number(point[1], 0, 1, "发际线纵坐标")])
    points = np.asarray(points, dtype=np.float32) * [width - 1, height - 1]
    points = np.asarray(points, dtype=np.float32)
    radius = _number(hairline["radius"], MIN_RADIUS, MAX_RADIUS, "发际线影响半径") * width
    if np.linalg.norm(points[-1] - points[0]) < 2:
        raise ValueError("请沿真实发际线画一条开放引导线，首尾不能重合或过近")
    # Canonical order makes reverse tracing bit-identical, including floating
    # point distance calculations at the segment end caps.
    if tuple(points[0]) > tuple(points[-1]):
        points = points[::-1].copy()
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    points = points[keep]
    return points, radius


def _build_inverse_maps(height: int, width: int, points: np.ndarray, radius: float,
                        amount: float) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray]:
    """Return bounded local maps and their exact active mask, without pixels.

    Distance to any polyline is 1-Lipschitz. The support kernel (1-s²)^3 has
    maximum slope below 1.718/R. The edge smoothstep spans 2R and has slope at
    most .75/R. With displacement <= .3R the field is < .741-Lipschitz, keeping
    the inverse map from folding, even at line corners and near image borders.
    """
    tangent = points[-1] - points[0]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    if normal[1] < 0 or (normal[1] == 0 and normal[0] < 0):
        normal *= -1
    shift = float(amount) / 100 * MAX_SHIFT_FRACTION * radius
    moved = points + normal * shift
    lo, hi = moved.min(axis=0) - radius, moved.max(axis=0) + radius
    x0, y0 = max(0, math.floor(float(lo[0]))), max(0, math.floor(float(lo[1])))
    x1, y1 = min(width, math.ceil(float(hi[0])) + 1), min(height, math.ceil(float(hi[1])) + 1)
    distance_squared = np.full((y1-y0, x1-x0), radius * radius, dtype=np.float32)
    # Work in each segment's small support box instead of multiplying a full
    # image-sized map by every pen event. Repeated points simply add round caps.
    for start, end in zip(moved[:-1], moved[1:]):
        xa = max(x0, math.floor(float(min(start[0], end[0]) - radius)))
        ya = max(y0, math.floor(float(min(start[1], end[1]) - radius)))
        xb = min(x1, math.ceil(float(max(start[0], end[0]) + radius)) + 1)
        yb = min(y1, math.ceil(float(max(start[1], end[1]) + radius)) + 1)
        if xa >= xb or ya >= yb:
            continue
        yy, xx = np.ogrid[ya:yb, xa:xb]
        px = xx.astype(np.float32) - start[0]
        py = yy.astype(np.float32) - start[1]
        delta = end-start
        length_squared = float(delta @ delta)
        if length_squared > 1e-10:
            parameter = np.clip((px*delta[0] + py*delta[1]) / length_squared, 0, 1)
            squared = (px-parameter*delta[0])**2 + (py-parameter*delta[1])**2
        else:
            squared = px*px + py*py
        region = distance_squared[ya-y0:yb-y0, xa-x0:xb-x0]
        np.minimum(region, squared, out=region)
    weight = np.maximum(0, 1 - distance_squared / (radius * radius)) ** 3
    yy, xx = np.ogrid[y0:y1, x0:x1]
    edge_distance = np.minimum(np.minimum(xx, width-1-xx), np.minimum(yy, height-1-yy)).astype(np.float32)
    edge = np.clip(edge_distance / (2*radius), 0, 1)
    weight *= edge*edge*(3-2*edge)
    displacement = shift * weight
    map_x = np.ascontiguousarray(xx.astype(np.float32) - displacement * normal[0])
    map_y = np.ascontiguousarray(yy.astype(np.float32) - displacement * normal[1])
    np.clip(map_x, 0, width-1, out=map_x)
    np.clip(map_y, 0, height-1, out=map_y)
    active = (map_x != xx) | (map_y != yy)
    return (x0, y0, x1, y1), map_x, map_y, active


def apply_hairline(rgb: np.ndarray, hairline: dict | None, amount: float,
                   alpha: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Move existing hairline pixels using an explicit user-drawn open guide.

    ``hairline = {"points": [[nx, ny], ...], "radius": fraction_of_image_width}``.
    Amount is -100..100: positive moves along the guide's image-down normal,
    reducing the forehead on an upright portrait; negative moves oppositely.
    Maximum travel is .3*radius. The affected region stays within 1.3*radius
    of the original guide; pixels elsewhere (including distant eyes) are exact.
    There is no automatic eye protection inside a user-selected wide region.

    RGB is float32 display sRGB. Alpha is transformed with premultiplied RGB.
    Input arrays and the guide are never modified. None/zero are exact identity
    copies; applying a saved guide to the same source is deterministic.
    """
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 1 or not np.isfinite(source).all():
        raise ValueError("发际线调整需要有限数值的 H×W×3 RGB 图片")
    height, width = source.shape[:2]
    a = None if alpha is None else np.asarray(alpha, dtype=np.float32)
    if a is not None and (a.shape != (height, width) or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1)):
        raise ValueError("透明通道尺寸或数值无效")
    amount = _number(amount, -100, 100, "发际线调整强度")
    result, output_alpha = source.copy(), None if a is None else a.copy()
    if hairline is None:
        return result, output_alpha
    points, radius = _guide(hairline, width, height)
    if amount == 0 or min(width, height) < 3:
        return result, output_alpha
    if max(width, height) >= 32767:
        raise ValueError("当前发际线调整支持单边小于 32767 像素的照片")
    (x0, y0, x1, y1), map_x, map_y, active = _build_inverse_maps(height, width, points, radius, amount)
    if not active.any():
        return result, output_alpha
    if a is None:
        sampled = cv2.remap(source, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        target = result[y0:y1, x0:x1]
        target[active] = sampled[active]
    else:
        # Pack premultiplied color and alpha so both use the very same single
        # resampling operation, with no colored fringes at transparent edges.
        # On a 50 MP RGBA original, premultiplying the whole frame would
        # allocate over 1.3 GiB for a guide that touches only the hairline.
        # Preserve global interpolation phase by shifting integer origins.
        if width*height > 1_000_000:
            left = max(0, math.floor(float(map_x.min()))-1)
            top = max(0, math.floor(float(map_y.min()))-1)
            right = min(width, math.ceil(float(map_x.max()))+2)
            bottom = min(height, math.ceil(float(map_y.max()))+2)
            source = source[top:bottom, left:right]
            a = a[top:bottom, left:right]
            map_x -= left
            map_y -= top
        packed = np.empty((*a.shape, 4), dtype=np.float32)
        np.multiply(source, a[..., None], out=packed[..., :3])
        packed[..., 3] = a
        sampled = cv2.remap(packed, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sampled_rgb = sampled[..., :3] / np.maximum(sampled[..., 3:], 1e-8)
        result[y0:y1, x0:x1][active] = sampled_rgb[active]
        output_alpha[y0:y1, x0:x1][active] = sampled[..., 3][active]
    return result, output_alpha
