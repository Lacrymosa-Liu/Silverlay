"""Skin warm/cool tone shift in Lab, relative to each pixel's own colour.

Positive values move skin toward a warmer, peachier tone; negative toward a
cooler, rosier tone. It is an offset, not a paint-over: luminance, texture,
freckles and colour variation are kept, and different skin tones stay
different. Already-saturated pixels receive less, highlights and deep shadows
are tapered. ``tone == 0`` or zero weight is exact identity.
"""
from __future__ import annotations

import cv2
import numpy as np

# (delta_a, delta_b) at |tone| = 100. Chosen from measured reference edits,
# where warmed skin moved mostly along +b with a small +a component.
WARM = (2.2, 8.0)
COOL = (1.2, -7.0)


def apply_skin_tone(rgb_display: np.ndarray, weight: np.ndarray, tone: float) -> np.ndarray:
    source = np.asarray(rgb_display, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("肤色冷暖需要 H×W×3 的 RGB 图片。")
    tone = float(tone)
    if not np.isfinite(tone) or not -100 <= tone <= 100:
        raise ValueError("肤色冷暖必须在 -100～100 之间。")
    weight = np.asarray(weight, dtype=np.float32)
    if weight.shape != source.shape[:2] or not np.isfinite(weight).all():
        raise ValueError("肤色蒙版尺寸不符或包含无效数值。")
    if tone == 0:
        return source.copy()
    positive = weight > 1e-5
    rows = np.flatnonzero(positive.any(axis=1))
    cols = np.flatnonzero(positive.any(axis=0))
    if not len(rows):
        return source.copy()
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = np.ascontiguousarray(np.clip(source[y0:y1, x0:x1], 0, 1))
    w = np.clip(weight[y0:y1, x0:x1], 0, 1)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2Lab)
    da, db, k, room = lab_offsets(lab, w, tone)
    a, b = lab[..., 1], lab[..., 2]
    lab[..., 1] = a + da * k
    lab[..., 2] = b + db * k * room
    rendered = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    out = source.copy()
    sel = positive[y0:y1, x0:x1] & (k > 1e-6)
    np.copyto(out[y0:y1, x0:x1], rendered, where=sel[...,None])
    return out


def lab_offsets(lab: np.ndarray, w: np.ndarray, tone: float):
    """Return component offsets and per-pixel weights for either render path."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    t = abs(tone) / 100.0
    da, db = (WARM if tone > 0 else COOL)
    # Light/shadow protection: speculars stay neutral, deep shadows stay put.
    guard = (1.0 - 0.7 * np.clip((L - 80.0) / 15.0, 0, 1)) * np.clip((L - 8.0) / 12.0, 0, 1)
    if tone > 0:
        # Pixels that are already very yellow/red get progressively less.
        room = np.clip((34.0 - b) / 14.0, 0, 1)
    else:
        room = np.clip((b + 4.0) / 14.0, 0, 1)
    k = w * guard * t
    return da, db, k, room
