"""CPU fine-line proposals for explicit user review.
Never edits an image. Coordinates refer to original-oriented source/preview.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import stray_lines, stray_textile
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


def _alignment(shape, traces):
    """Local density of other coherent lines, ignoring their polarity.

    Use double angles so runs in opposite tracing order contribute alike.
    A crossing has less weight than a group of parallel highlights in bangs.
    """
    votes = np.zeros(shape+(3,), np.float32)
    for points, _ in traces:
        tangent = np.gradient(points, axis=0)
        tangent = cv2.GaussianBlur(tangent[:, None], (1, 17), 3.,
                                   borderType=cv2.BORDER_REPLICATE)[:, 0]
        u, v = tangent.T
        x, y = np.rint(points).astype(int).T
        votes[y, x, 0] = 1.
        votes[y, x, 1] = u*u-v*v
        votes[y, x, 2] = 2.*u*v
    side = 57
    return cv2.boxFilter(votes, -1, (side, side), normalize=False,
                         borderType=cv2.BORDER_CONSTANT)/side


def _isolation(gray, rgb, line, field):
    """Reject folds, paint edges and repeating texture before user review."""
    q, normal = line.points, line.normal
    length, contrast = len(q), line.contrast
    if not 35 <= length <= 1800 or line.signal < 3.1 or contrast < 4.8:
        return
    if (line.skew > .47*contrast or line.sigma > 2.2 or
            np.linalg.norm(q[-1]-q[0]) < .78*length):
        return
    x, y = np.rint(q).astype(int).T
    count, cos2, sin2 = field[y, x].T
    u, v = normal[:, 1], -normal[:, 0]
    crowd = np.median(.5*(count+(u*u-v*v)*cos2+2.*u*v*sin2))
    if crowd > 3.1 and line.signal < (8. if length < 120 else 6.):
        return

    # Measure the background well beyond the expected footprint. A line
    # along a material boundary has a sustained bias or a noisy outer bank.
    # In a reduced preview the first outside samples may already belong to
    # a different strand. Move them closer only for a narrow, well resolved
    # peak. Keep the distant texture rails below at their original spacing.
    spacing = max(.65, min(1., line.sigma)) if line.signal >= 7. else 1.
    offsets = np.float32([2, 4, 5, 6, 8, 10, 12, 15, 18])*spacing
    strip = stray_lines.sample(gray, q, normal, np.r_[-offsets[::-1], 0., offsets])
    left, center, right = strip[:, 8::-1], strip[:, 9:10], strip[:, 10:]
    excess = line.sign*(.5*(left+right)-center)
    weaker = np.minimum(line.sign*(left-center), line.sign*(right-center))
    valid = (weaker[:, 1:5].mean(1) > .34*contrast) & (excess[:, 0] > .23*contrast)
    support = valid.mean()
    if support < .67 or np.median(abs(np.diff(excess[:, 1]))) > .21*contrast:
        return
    gap = np.median(np.median(abs(left[:, 2:]-right[:, 2:]), axis=1))/contrast
    shift = np.maximum(abs(left[:, 3:]-left[:, 1:2]), abs(right[:, 3:]-right[:, 1:2]))
    if gap > .63 or np.median(shift) > .65*contrast:
        return
    rough = .5*(abs(np.diff(left[:, 2:], axis=1)).mean(1)+
                abs(np.diff(right[:, 2:], axis=1)).mean(1))
    if np.median(rough) > .28*contrast:
        return

    # The colour of a strand can change with illumination. Its contrast
    # direction relative to both flanks should remain locally consistent.
    colors = stray_lines.sample(rgb, q, normal, [-5, 0, 5])
    # Two materials can have the same luminance. Preserve a sustained
    # chromatic step even if a fine seam on the boundary looks isolated.
    step = (colors[:, 0]-colors[:, 2])*255.
    if np.ptp(np.median(step, axis=0)) > max(10., .36*contrast):
        return
    diff = (.5*(colors[:, 0]+colors[:, 2])-colors[:, 1])*255.
    direction = diff/np.maximum(1., np.linalg.norm(diff, axis=1, keepdims=True))
    if np.linalg.norm(direction[line.reliable].mean(axis=0)) < .89:
        return

    # Repeating fibres have much larger changes across the tangent than
    # along it, on both flanks. Require an isolated side in textured areas.
    z = np.arange(9)*2.+max(6., 3.*line.sigma+2.)
    rails = stray_lines.sample(gray, q, normal, np.r_[-z[::-1], z]).reshape(length, 2, 9)
    across = abs(np.diff(rails[1:-1], axis=2)).mean(axis=2)
    along = abs(rails[2:, :, 1:]-rails[:-2, :, 1:]).mean(axis=2)
    texture = max(np.median(across.mean(1)), np.median(along.mean(1)))
    if texture >= 1.8:
        if length < 47.*line.sigma:
            return
        if length < 90*spacing and (line.signal < 3.8 or support < .76 or gap > .44 or
                            np.median(rough) > .20*contrast):
            return
        ratio = (np.median(across, axis=0)+.75)/(np.median(along, axis=0)+.75)
        dense = (np.ptp(rails, axis=2) > max(8., .82*contrast)).all(axis=1).mean()
        if dense > .50 or (ratio.min() > 1.33 and (line.signal < 7. or dense > .10)):
            return
        if contrast > 63. and (line.sigma > 1.2 or texture > 5.):
            return
    # A box may contain a whole pinstriped lapel. Use the same repeated
    # ridge veto as automatic cleanup, including on otherwise quiet cloth.
    if stray_textile.repeated(gray, q, line.sign):
        return
    # Pale grout and rigging can be thin, symmetrical and very clean.
    # Restrict this veto to weak, nearly straight shadows on bright banks.
    if line.sign > 0 and contrast < 24. and np.median(rails) > 230.:
        spread = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]
        if spread < .012*length*math.sqrt(length):
            return
    # A coloured rim or chain can have matching banks but a broad,
    # strongly tinted centre. Keep narrow backlit filaments eligible.
    if contrast > 19. and line.sigma > .85:
        near = stray_lines.sample(rgb, q, normal, [-4., -3., 0., 3., 4.])
        change = .25*(near[:, 0]+near[:, 1]+near[:, 3]+near[:, 4])-near[:, 2]
        if np.ptp(np.median(change, axis=0))*255. > (.30 if contrast > 65. else .55)*contrast:
            return
    return float(support * min(1., line.signal/5.) / (1.+gap+.24*max(0., crowd-1.)))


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
    # A protected gap must veto the whole proposed stroke. Do not trim the
    # search domain around it and then offer the two halves separately.
    traces = list(stray_lines.trace(gray, np.ones(gray.shape, bool), 35.))
    if not traces:
        return []
    field = _alignment(gray.shape, traces)
    proposed = {'dark': [], 'bright': []}
    for path, sign in traces:
        direction = 'dark' if sign > 0 else 'bright'
        if polarity not in ('both', direction):
            continue
        for line in stray_lines.profiles(gray, path, sign):
            quality = _isolation(gray, src, line, field)
            if quality is None:
                continue
            radius = np.clip(2.1*line.sigma+.32+line.halo, 1.7, 5.3)
            length = float(np.linalg.norm(np.diff(line.points, axis=0), axis=1).sum())
            proposed[direction].append((line.points, length, float(line.contrast), radius, quality))
    for direction, rows in proposed.items():
        if not rows:
            continue
        plane = gray if direction == "dark" else -gray
        for pts, length, score, radius, quality in _close_short_gaps(plane, rows, 4.):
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
