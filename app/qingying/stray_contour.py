"""Confirm a possible disconnected ponytail in a face-aligned local view."""
from __future__ import annotations

import cv2
import numpy as np

from . import body_skin, model_runtime, segmentation


def _local(source, origin, axes, width, size):
    # Reuse the same on-device classes. Include the crown as a control
    # and enough space below each ear for an isolated tail.
    thumb = model_runtime.analysis_image(source, segmentation.EDGE)
    if thumb.shape[1::-1] != size:
        return
    side, unit = 640, 195.
    center = np.float32([side*.5-.5, side*.5-.5-.30*unit])
    matrix = axes.T*(width/unit)
    transform = np.column_stack((matrix, origin-matrix@center))
    image = cv2.warpAffine(thumb, transform, (side, side), borderMode=cv2.BORDER_REPLICATE,
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    try:
        score = body_skin._segment(np.rint(image*255.).astype(np.uint8))
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        return
    if score.shape != (side, side, 6) or not np.isfinite(score).all():
        return
    return cv2.warpAffine(score[..., :2], transform, size, flags=cv2.INTER_LINEAR)


def secondary(source, stack, guard, distance, frame, u, v):
    """Return support *only outside* a twice-confirmed descending lock.

    Hair confidence in the full photo can drop below the core threshold
    where an ear separates a dark ponytail from the head. Look for an
    elongated, already visible component before running a second view.
    Neither a local prediction alone nor a weak body contour is enough.
    """
    origin, axes, width, _ = frame
    hair = stack[..., 1]
    side = (v > .16) & (v < 1.76) & (abs(u) > .29) & (abs(u) < 1.33)
    mask = np.uint8(side & (hair > 38) & ~guard)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = np.zeros(n, bool)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < max(20., .005*width**2) or max(w, h) < .18*width:
            continue
        rect = np.s_[y:y+h, x:x+w]
        part = labels[rect] == i
        d = distance[rect][part]/width
        if not .10 <= d.min() <= .63 or d.max() < .43 or hair[rect][part].max() < 75:
            continue
        if np.ptp(v[rect][part]) >= max(.18, 1.25*np.ptp(u[rect][part])):
            candidates[i] = True
    if not candidates.any():
        return
    crown = (distance == 0.) & (abs(u) < .96) & (v < .40)
    if not crown.any():
        return
    local = _local(source, origin, axes, width, hair.shape[::-1])
    if local is None or np.mean(local[..., 1][crown] > .55) < .45:
        return
    backed = candidates[labels] & (local[..., 1] > .65)
    counts = np.bincount(labels[backed], minlength=n)
    ok = counts > np.maximum(.13*stats[:, cv2.CC_STAT_AREA], .0035*width**2)
    backed &= ok[labels]
    if not backed.any():
        return
    away = cv2.distanceTransform(np.uint8(~backed), cv2.DIST_L2, 5)
    clear = ((away < .31*width) & (local[..., 0] > .55) &
             (stack[..., 0] > 169) & (hair < 71) & ~guard)
    return away, clear
