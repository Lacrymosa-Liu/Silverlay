"""CPU fine-line proposals for explicit user review, not semantic hair detection.
Never edits an image. Coordinates refer to original-oriented source/preview.
"""
from __future__ import annotations
import math
import cv2
import numpy as np

from .hair import _stroke_coverage


def footprint_is_clear(shape, stroke, blocked_full, box=None):
    """True when the stroke's real coverage and donor band avoid every blocked pixel.

    Checks what apply_hair_cleanup will actually write and sample (capsule of
    radius + .5 px plus the donor search band), not the candidate centre line.
    """
    (x0, y0, x1, y1), coverage, search = _stroke_coverage(
        shape, np.asarray(stroke['points'], np.float32), stroke['radius'])
    band = max(1, int(np.ceil(search)) + 1)
    touched = cv2.dilate((coverage > 0).astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)) > 0
    if not touched.any() or (blocked_full is not None and np.any(touched & blocked_full[y0:y1, x0:x1])):
        return False
    if box is not None:  # nothing written or sampled outside the user's box
        ys, xs = np.nonzero(touched)
        bx0, by0, bx1, by1 = box
        if xs.min() + x0 < bx0 or ys.min() + y0 < by0 or xs.max() + x0 >= bx1 or ys.max() + y0 >= by1:
            return False
    return True


def _ridge_response(gray, threshold):
    """Extract a centreline only when its two flanks have the same polarity.

    A dark hair should be lighter on *both* sides, with comparable background.
    Treating bright hairs as negative input keeps the two searches independent.
    """
    h, w = gray.shape
    response = np.zeros_like(gray)
    for dx, dy in ((4, 0), (0, 4), (3, 3), (-3, 3)):
        x, y = abs(dx), abs(dy)
        if w <= 2*x or h <= 2*y:
            continue
        center = np.s_[y:h-y, x:w-x]
        def shifted(i, j):
            return gray[y+j:h-y+j, x+i:w-x+i]
        left, right = shifted(-dx, -dy), shifted(dx, dy)
        g = gray[center]
        score = np.minimum(left, right)-g
        a, b = int(np.sign(dx)), int(np.sign(dy))
        peak = (g <= shifted(a, b)) & (g < shifted(-a, -b))
        peak &= np.abs(left-right) < np.maximum(13., score*1.4)
        peak &= score > threshold
        np.maximum(response[center], score, out=response[center], where=peak)
    return response


def _trace_quality(gray, pts, threshold):
    """Prefer isolated curves on clean backgrounds to gaps in dense hair.

    Compare contrast across a local normal both close to and beyond the line.
    Split corners rather than connecting a stray hair to a crossing edge.
    """
    extended = np.pad(pts, ((3, 3), (0, 0)), mode="edge")
    tangent = extended[6:]-extended[:-6]
    tangent /= np.maximum(.01, np.linalg.norm(tangent, axis=1, keepdims=True))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))

    def sample(distance):
        q = pts+normal*distance
        # Bilinear samples also work on a very wide, shallow selection
        # where OpenCV remap would hit its signed-short dimension limit.
        h, w = gray.shape
        x, y = np.clip(q[:, 0], 0., w-1.), np.clip(q[:, 1], 0., h-1.)
        x0, y0 = x.astype(int), y.astype(int)
        x1, y1 = np.minimum(w-1, x0+1), np.minimum(h-1, y0+1)
        tx, ty = x-x0, y-y0
        a = gray[y0, x0]*(1.-tx)+gray[y0, x1]*tx
        b = gray[y1, x0]*(1.-tx)+gray[y1, x1]*tx
        return a*(1.-ty)+b*ty

    center = sample(0.)
    left, right = sample(7.), sample(-7.)
    contrast = np.minimum(sample(4.), sample(-4.))-center
    both = np.minimum(np.minimum(left, right)-center, contrast) > threshold*.78
    clear = both & (np.abs(left-right) < np.maximum(12., contrast*.7))
    profile = (np.minimum(sample(2.4), sample(-2.4))-center)/np.maximum(contrast, 1.)
    bent = np.linalg.norm(tangent[4:]-tangent[:-4], axis=1) > .56
    breaks = np.flatnonzero(bent)+2
    for ix in np.split(np.arange(len(pts)), breaks):
        if len(ix) < 13 or np.mean(clear[ix]) < .75:
            continue
        # Trim at abrupt bends and entry into unbalanced background detail.
        good = ix[clear[ix]]
        idx = np.arange(good[0], good[-1]+1)
        points = pts[idx]
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if length < 28:
            continue
        shape = float(np.median(profile[idx]))
        if shape < .37:
            continue
        radius = float(np.clip(4.4-2.6*shape, 1.7, 3.25))
        score = float(np.median(contrast[idx]))
        if score < max(6.5, threshold*1.22):
            continue
        spread = float(np.median(np.abs(left[idx]-right[idx])))
        quality = float(np.mean(clear[idx]))/(1.+spread*.07)
        yield points, length, score, radius, quality


def _line_components(gray, threshold):
    strength = _ridge_response(gray, threshold)
    raw = np.uint8(strength > 0)
    # Bridge at most a single pixel of grain, not long gaps or occlusions.
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    keep = (stats[:, 4] >= 20) & (stats[:, 4] <= 2500)
    keep &= np.maximum(stats[:, 2], stats[:, 3]) >= 20
    keep[0] = False
    for k in np.flatnonzero(keep):
        x, y, w, h, _ = stats[k]
        ys, xs = np.nonzero(labels[y:y+h, x:x+w] == k)
        xs += x
        ys += y
        scores = strength[ys, xs]
        good = scores > 0
        if np.count_nonzero(good) < 20:
            continue
        score = float(np.median(scores[good]))
        if score < max(7., 1.27*threshold):
            continue
        xy = np.column_stack((xs, ys)).astype(np.float32)
        mean = xy.mean(0)
        vals, axes = np.linalg.eigh(np.cov(xy.T))
        if vals[-1] < 16 or vals[-1]/max(vals[0], .1) < 8:
            continue
        axis = axes[:, -1]
        normal = np.array([-axis[1], axis[0]])
        along = (xy-mean) @ axis
        length = float(np.ptp(along))
        if length < 28 or length > 1800:
            continue
        # A curved trace uses two-pixel bins along the dominant direction.
        order = np.argsort(along)
        bins = np.floor((along[order]-along.min())*.5)
        groups = np.split(order, np.flatnonzero(np.diff(bins))+1)
        pts, widths = [], []
        for group in groups:
            q = xy[group]
            center = q.mean(axis=0)
            pts.append(center)
            widths.append(float(np.max(np.abs((q-center) @ normal))))
        if len(pts) < 12 or np.percentile(widths, 90) > 1.7:
            continue
        points = np.asarray(pts)
        points = cv2.GaussianBlur(points[:, None, :], (1, 5), .76,
                                  borderType=cv2.BORDER_REPLICATE)[:, 0]
        if np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) > 6.:
            continue
        yield from _trace_quality(gray, points, threshold)


def _close_short_gaps(plane, traces, threshold):
    """Reconnect a hair interrupted by a few pixels of grain.

    Two continuations, an unsupported bridge or a change of direction all
    leave the cuts separate. The final full brush footprint is checked later.
    """
    if not 2 <= len(traces) <= 80:
        yield from traces
        return
    ends = np.asarray([[t[0][0], t[0][-1]] for t in traces]).reshape(-1, 2)
    distances = np.linalg.norm(ends[None, :]-ends[:, None], axis=2)
    near = (distances > .01) & (distances < 8.5)
    used = set()
    for i, trace in enumerate(traces):
        if i in used:
            continue
        a, length, score, radius, quality = trace
        for end in (0, 1):
            tip = 2*i+end
            neighbours = np.flatnonzero(near[tip])
            if len(neighbours) != 1:
                continue
            other = int(neighbours[0])
            j, head = divmod(other, 2)
            if np.count_nonzero(near[other]) != 1 or j <= i or j in used:
                continue
            b, length_b, score_b, radius_b, quality_b = traces[j]
            if (max(score, score_b) > 2.2*min(score, score_b) or abs(radius-radius_b) > .8
                    or len(a)+len(b) > 1998 or min(quality, quality_b) < .65):
                continue
            first, second = a if end else a[::-1], b[::-1] if head else b
            gap = distances[tip, other]
            direction = (second[0]-first[-1])/gap
            vectors = np.asarray([first[-1]-first[-5], second[4]-second[0]])
            if np.any(vectors @ direction < .92*np.linalg.norm(vectors, axis=1)):
                continue
            probe = np.linspace(first[-1], second[0], max(3, math.ceil(gap)+1))
            normal = np.array([-direction[1], direction[0]])*4.
            def read(points):
                x, y = np.rint(points).astype(int).T
                return plane[y.clip(0, plane.shape[0]-1), x.clip(0, plane.shape[1]-1)]
            contrast = np.minimum(read(probe+normal), read(probe-normal))-read(probe)
            if np.mean(contrast > threshold*.5) < .75:
                continue
            used.add(j)
            trace = (np.vstack((first, second)), length+length_b+float(gap),
                     min(score, score_b), max(radius, radius_b), min(quality, quality_b))
            break
        yield trace


def propose_strokes(rgb, box, alpha=None, protected=None, limit=24, polarity="dark"):
    """Propose thin, continuous, isolated lines. Never select anything by default."""
    if polarity not in ("dark", "bright", "both"):
        raise ValueError("请选择暗线、亮线或同时检测。")
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = map(int, box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1-x0 < 8 or y1-y0 < 8:
        return []
    if (x1-x0)*(y1-y0) > 1_000_000:
        raise ValueError("框选范围过大，请缩小到 100 万像素以内。")
    src = np.asarray(rgb[y0:y1, x0:x1], np.float32)
    if not np.isfinite(src).all():
        raise ValueError("图像数据无效。")
    gray = cv2.cvtColor(np.clip(src, 0., 1.), cv2.COLOR_RGB2GRAY)*255.
    smooth = cv2.GaussianBlur(gray, (7, 7), 1.08)
    noise = float(np.median(np.abs(gray-smooth)))
    threshold = max(4.2, noise*1.95)
    blocked = None
    if alpha is not None:
        a = np.asarray(alpha)
        if a.shape != (h, w):
            raise ValueError("透明通道尺寸与照片不一致。")
        blocked = ~(a >= .999999)
    if protected is not None:
        mask = np.asarray(protected)
        if mask.shape != (h, w):
            raise ValueError("保护区尺寸与照片不一致。")
        blocked = mask > 0 if blocked is None else blocked | (mask > 0)
    output = []
    directions = ("dark", "bright") if polarity == "both" else (polarity,)
    for direction in directions:
        plane = smooth if direction == "dark" else -smooth
        traces = list(_line_components(plane, threshold))
        for pts, length, score, radius, quality in _close_short_gaps(plane, traces, threshold):
            points = pts+[x0, y0]
            stroke = {"points": (points/[max(1, w-1), max(1, h-1)]).tolist(),
                      "radius": float(np.clip(radius/w, .0001, .02)), "strength": 1.0}
            if not footprint_is_clear((h, w), stroke, blocked, (x0, y0, x1, y1)):
                continue
            output.append({"stroke": stroke, "score": score, "polarity": direction,
                           "length": length, "radius_pixels": stroke["radius"]*w,
                           "quality": quality, "backend": "CPU OpenCV"})
    output.sort(key=lambda z: z["quality"]*min(z["score"], 20)**.5*min(z["length"], 240), reverse=True)
    return output[:limit]
