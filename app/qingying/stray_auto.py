"""Remove isolated flyaways against a background, before any geometry.

Only the untouched photograph determines the edit. Each accepted pixel owns
two guide coordinates and a weight. Reconstruct at output resolution using
opaque, unselected background in the current render. Cached instructions
therefore contain neither a previous grade nor a retained Document.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

import cv2
import numpy as np

from . import (hand_masks, model_runtime, segmentation, stray_backdrop, stray_contour,
               stray_lines, stray_restore, stray_tips)
from .hairline_auto import _frame
from .portrait import _OVAL

_EDGE = 2560
_MAX_CACHE = 32 * 1024**2
_cache = OrderedDict()
_pending = {}
_lock = threading.Lock()
# The largest index stored here is on the analysis grid, not in a panorama.
_FIELDS = np.dtype([('t', 'i4'), ('l', 'i4'), ('r', 'i4'),
                    ('sign', 'f4'), ('w', 'f4'), ('score', 'f4')])


@dataclass(frozen=True)
class _Plan:
    status: str
    message: str
    size: tuple[int, int] = (0, 0)
    edits: np.ndarray | None = None
    domain: np.ndarray | None = None

    def memory(self):
        return 0 if self.edits is None else self.edits.nbytes + self.domain.nbytes


def close():
    with _lock:
        _cache.clear()
        for event in _pending.values():
            event.set()
        _pending.clear()


def _ramp(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _box(other):
    """Also accept a neighbouring detection for which only a box survived."""
    if not isinstance(other, dict):
        return None
    try:
        p = np.asarray(other.get('landmarks'), np.float32)
        b = np.asarray(other.get('bbox'), np.float32)
    except (ValueError, TypeError, OverflowError):
        return None
    if b.shape == (4,) and np.isfinite(b).all():
        x, y, w, h = b
        if x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= 1.002 and y+h <= 1.002:
            return tuple(map(float, b))
    if p.shape != (478, 2) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        return None
    x, y = np.min(p[_OVAL], axis=0)
    w, h = np.ptp(p[_OVAL], axis=0)
    return tuple(map(float, (x, y, w, h))) if min(w, h) > 0 else None


def _support(stack, face, neighbours, alpha, hands=(), source=None):
    """Only the exterior of an anchored head, including hair below the chin."""
    h, w = stack.shape[:2]
    frame = _frame(face, w, h)
    if not frame or frame[2] < min(60., max(33., max(w, h)*.066)):
        return _Plan('small', '人物过小，无法可靠区分背景散丝')
    origin, axes, width, _ = frame
    y, x = np.ogrid[:h, :w]
    x = (x.astype(np.float32)-float(origin[0]))/width
    y = (y.astype(np.float32)-float(origin[1]))/width
    u = x*float(axes[0, 0])+y*float(axes[0, 1])
    v = x*float(axes[1, 0])+y*float(axes[1, 1])
    region = (abs(u) < 1.82) & (v > -1.50) & (v < 2.50)

    # Background predictions alone can include ears, a lapel or a dark pin.
    guard = np.zeros((h, w), np.uint8)
    points = np.asarray(face['landmarks'], np.float32)[_OVAL]*[w-1, h-1]
    cv2.fillConvexPoly(guard, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
    guard[(stack[..., 2:].max(2) > 51) | (stack[..., 5] > 23)] = 1
    for hand in hands:
        points = np.rint(hand*np.float32([w-1, h-1])).astype(np.int32)
        cv2.fillConvexPoly(guard, cv2.convexHull(points), 1)
    if alpha is not None:
        opaque = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
        guard[~(opaque >= .999999)] = 1
    for bx, by, bw, bh in neighbours:
        cv2.ellipse(guard, (round((bx+.5*bw)*w), round((by+.4*bh)*h)),
                    (round(1.18*bw*w), round(1.23*bh*h)), 0, 0, 360, 1, -1)
    guard = cv2.distanceTransform(1-guard, cv2.DIST_L2, 5) < max(2., .016*width)

    hair = stack[..., 1]
    core = ((hair > 132) & region & ~guard).astype(np.uint8)
    r = max(1, round(width*.010))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, disk)
    n, labels = cv2.connectedComponents(core)
    near = (abs(u) < .95) & (v > -1.15) & (v < .72)
    keep = np.bincount(labels[near], minlength=n) > max(20., width*width*.005)
    keep[0] = False
    if not keep.any():
        if neighbours:
            return _Plan('overlap', '其他人物靠近头发，已保留原图')
        return _Plan('no_hair', '未能确认人物的头发外缘，已保留原图')
    distance = cv2.distanceTransform(np.uint8(~keep[labels]), cv2.DIST_L2, 5)
    # Isolated holes inside the hair do not qualify as a backdrop.
    backdrop = ((stack[..., 0] > 115) & ~guard).astype(np.uint8)
    _, bg, stats, _ = cv2.connectedComponentsWithStats(backdrop)
    large = stats[:, cv2.CC_STAT_AREA] > max(64., width*width*.043)
    large[0] = False
    margin = cv2.distanceTransform(np.uint8(~large[bg]), cv2.DIST_L2, 5)
    # A long tip can leave the original head window. Keep the same
    # distance to *connected* hair even at the lateral edge of that window.
    valid = (~guard & (v > -1.5) & (v < 2.5) & (stack[..., 0] > 49) & (hair < 198) &
             (distance <= max(15., width*.44)) & (margin < max(2., .014*width)))
    if source is not None:
        extra = stray_contour.secondary(source, stack, guard, distance, frame, u, v)
        if extra is not None:
            away, clear = extra
            outside = clear & large[bg] & (v > -1.5) & (v < 2.5)
            valid |= outside
            # The global model may have counted part of this lock as
            # background even within the old search radius.
            valid &= away > 0
            distance[outside] = np.minimum(distance[outside], away[outside])
    if not valid.any():
        return _Plan('protected', '发缘附近没有足够的可用背景，已保留原图')
    return valid.astype(np.uint8), distance, width


def _sample(image, x, y):
    # cv2.remap limits both dimensions of its sampling grid to SHRT_MAX.
    def grid(a):
        out = np.zeros(((len(x)+255)//256, 256), np.float32)
        out.ravel()[:len(x)] = a
        return out

    values = cv2.remap(image, grid(x), grid(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return values.ravel()[:len(x)]


def _connected_tail(trace, anchors, reach):
    """A crossing can split a single hair. Join only aligned, like-polarity
    ends and never paint the intervening gap without its own evidence.
    """
    spread = np.ptp(trace[:, :2], axis=0)
    axis = trace[:, int(np.argmax(spread))]
    for end in (trace[np.argmin(axis)], trace[np.argmax(axis)]):
        close = ((abs(anchors[:, 0]-end[0]) <= reach) &
                 (abs(anchors[:, 1]-end[1]) <= reach) & (anchors[:, 6] == end[6]))
        if not close.any():
            continue
        near = anchors[close]
        dx, dy = near[:, 0]-end[0], near[:, 1]-end[1]
        gap = np.hypot(dx, dy)
        parallel = abs(near[:, 2]*end[2]+near[:, 3]*end[3])
        across = np.maximum(abs(dx*end[2]+dy*end[3]), abs(dx*near[:, 2]+dy*near[:, 3]))
        if np.any((gap <= reach) & (parallel > .84) & (across < 2.+.28*gap)):
            return True
    return False


def _crossing_groups(lines, domain, distance, background, span):
    """Resolve an X where the hair matte swallows the middle of two fine arcs.

    Only a long, bent span with two independent open ends can certify a
    crossing. The second arc must itself reach open space. Never extrapolate
    a path, promote it to a new seed, or bridge a gap in the edit domain.
    """
    if not 2 <= len(lines) <= 32:
        return
    open_ends, arch = [], []
    for line in lines:
        q = line.points
        x, y = np.rint(q).astype(int).T
        certain = background[y, x] > 189
        if (certain.mean() >= .57 or certain.sum() < 24 or
                distance[y, x].min() < .035*span or not domain[y, x].all()):
            continue
        ends = int(certain[:20].mean() >= .8) + int(certain[-20:].mean() >= .8)
        if not ends:
            continue
        rms = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(len(q))
        if rms < .65:
            continue
        open_ends.append(line)
        if (ends == 2 and rms > 2. and line.signal >= 6. and
                certain.mean() >= .35 and len(q) >= .24*span):
            arch.append(line)
    for main in arch:
        q = main.points[12:-12:2]
        for other in open_ends:
            if main is other or main.sign != other.sign:
                continue
            if not .55 < other.contrast/main.contrast < 1.8:
                continue
            t = other.points[12:-12:2]
            if (q.max(0) < t.min(0)-2).any() or (q.min(0) > t.max(0)+2).any():
                continue
            # Subsampled closest points are at most two pixels apart at
            # an actual intersection. Require distinct local tangents.
            delta = q[:, None]-t[None]
            sep = (delta*delta).sum(2)
            i, j = np.unravel_index(sep.argmin(), sep.shape)
            dot = abs(main.normal[12+2*i] @ other.normal[12+2*j])
            if sep[i, j] <= 4. and dot < .88:
                yield main, other


def _exterior(gray, distance, background, span, scale, line, *, crossing=False):
    """Separate a fine exposed filament from a seam, lock or returning curl."""
    q = line.points
    n = len(q)
    if n < max(22., min(45., .048*span)):
        return
    y, x = np.rint(q).astype(int).T[::-1]
    d = distance[y, x]
    near = float(d.min())
    root = min(d[0], d[-1])
    if root > near+.044*span or d.max() < .025*span:
        return
    if not crossing and np.mean(background[y, x] > 189) < .57:
        return
    # An almost straight cable can have a tapered, non-uniform response.
    # Use the minor eigenvalue of the path, independent of camera roll.
    dx, dy = (q-q.mean(axis=0)).T
    xx, yy, xy = (dx*dx).mean(), (dy*dy).mean(), (dx*dy).mean()
    variance = .5*(xx+yy-np.hypot(xx-yy, 2.*xy))
    # A short, very clean tip can be interrupted by a transparency or a
    # hand veto. Keep the visible arc if it clearly leaves the hair mass.
    tolerance = .48 if scale == 1 else .69
    if scale == 1 and line.signal > 6. and d.max()-near > .055*span:
        tolerance = .32
    if n < 36:
        tolerance = .75
    # A crossing can split an arc into almost straight pieces. A short
    # piece may follow an already verified line but cannot be its own seed.
    curved = variance >= tolerance*tolerance
    if not curved and (variance < .20**2 or n < 36 or scale > 1 or line.signal < 6.):
        return
    if np.linalg.norm(q[-1]-q[0]) < .77*n:
        return
    he = line.contrast
    if (line.skew > max(8., .52*he) or line.grain > max(3., he*.22)
            or line.signal < 2.35 or (line.signal < 3.35 and n < .12*span)):
        return
    # A bright fibre against a mid-tone background is as plausible as a
    # dark one. Bound integrated contrast relative to available headroom.
    strip = stray_lines.sample(gray, q, line.normal, [-23, -4, 4, 23])
    far_l, left, right, far_r = strip.T
    level = .5*(left+right)
    headroom = np.median(level if line.sign > 0 else 255.-level)
    mass = 2.5*line.sigma*he/max(43., headroom)
    jump = np.minimum(abs(far_l-left), abs(far_r-right))
    # Near white or black the small denominator amplifies a modest
    # absolute contrast. Allow for that only for a resolved, narrow peak
    # seen in open space, never for a bright lock on a dark background.
    limited = (scale == 1 and headroom < 64. and he < .55*headroom and
               line.sigma < 1.1 and line.signal > 7. and d.max()-near > .05*span and
               np.mean(background[y, x] > 200) > .90 and np.median(jump) < 4.)
    if (np.median(jump) > 19. or mass > (1.25 if limited else 1.) or
            (line.sigma > 1.68 and mass > .84) or
            (scale > 1 and mass*scale > 1.28)):
        return
    radius = float(np.clip(.64+line.sigma*2.85+1.18*line.halo, 2.4, 6.3))
    if (scale > 1 and radius < 3.9) or (mass > .76 and d.max() < .09*span):
        return
    width = max(3., span*(.011+.014*np.clip((44.-he)/30., 0., 1.)))
    if 2.35*line.sigma > width:
        return
    if stray_backdrop.continues(gray, distance, background, span, q, line.sign, he):
        return
    anchor = curved and near <= max(10., span*.042)+min(.08*span, .18*n)
    return _pack(line, radius), anchor


def _pack(line, radius):
    # Preserve an independent weight for each tip and for short occlusions.
    # Packed columns: x y nx ny contrast radius sign weight.
    n = len(line.points)
    tip = np.minimum(np.arange(n), np.arange(n)[::-1])
    fade = _ramp(tip+1., 0., min(6., .12*n))
    values = np.broadcast_to([line.contrast, radius, line.sign], (n, 3))
    return np.column_stack((line.points, line.normal, values, fade)).astype(np.float32)


def _stop_at_lock(gray, distance, span, points):
    """Fade a trace before it enters a tuft that the matte missed.

    The two ends can be equally close to the head. Test each separately,
    retaining the middle and ignoring isolated changes at crossings.
    """
    n = len(points)
    if n < 12:
        return
    x, y = np.rint(points[[0, -1], :2]).astype(int).T
    near = distance[y, x] < max(9., .057*span)
    if not near.any():
        return
    r = float(points[0, 5])
    power = float(points[0, 4])
    samples = stray_lines.sample(gray, points[:, :2], points[:, 2:4]*r,
                                 [-3.25, -2.75, -2.25, -1.65, -1.34, -1., -.78,
                                  0., .78, 1., 1.34, 1.65, 2.25, 2.75, 3.25])
    sides = np.stack((samples[:, 6::-1], samples[:, 8:]), axis=2)
    banks = np.median(sides[:, :4], axis=1)
    # A textured or strongly graded backdrop can have the same drift as
    # a lock. Only use this extra stop if the reference level is stable.
    base = np.median(banks)
    if np.median(abs(banks-base)) >= 3.:
        return
    far = np.median(sides[:, 4:], axis=1)
    skew = abs(banks[:, 0]-banks[:, 1])
    jump = abs(far-banks).max(1)
    noise = abs(sides[:, :4]-banks[:, None]).mean(axis=(1, 2))
    peak = points[:, 6]*(banks.mean(1)-samples[:, 7])
    # Both banks may drift together into a veil of defocused hairs.
    # Drift alone can also occur on a good tip in front of a pale lock.
    veil = np.min(points[:, 6:7]*(base-banks), axis=1) > max(4., .24*power)
    abrupt = (noise > max(3., .17*power)) | (peak > max(29., 1.8*power))
    barrier = (skew > max(15., .72*power)) | ((jump > max(17., .8*power)) & (abrupt | veil))
    blocked = barrier | (veil & ((noise > 1.2) | (jump > 10.)))
    length = min(n//3, round(max(4*r, .15*span)))
    for at_root, step in zip(near, (1, -1)):
        if not at_root or barrier[::step][:7].sum() < 3:
            continue
        exposed = np.convolve(~blocked[::step][:length+6], np.ones(6), mode='valid')
        clear = np.flatnonzero(exposed >= 5)
        start = int(clear[0]) if len(clear) else length
        points[::step, 7] *= _ramp(np.arange(n), start, start+max(4., 1.6*r))


def _ridges(gray, domain, distance, background, span, scale, checkpoint, source=None):
    # Restrict the *seed search* in extensive noisy regions. The tint of
    # the background or hair never determines permissible polarity.
    search = domain > 0
    if np.count_nonzero(search) > 785000:
        local = cv2.GaussianBlur(gray, (9, 9), 1.6)
        energy = cv2.blur(abs(gray-local), (15, 15))
        search &= (distance < span*.19) | (energy < 3.)
    accepted, detached, tips = [], [], []
    witnesses, interrupted = [], []
    minimum = max(22., min(45., .049*span))
    traces = stray_lines.measured_traces(gray, search, 17. if scale == 1 else minimum)
    for i, (q, sign, supported) in enumerate(traces):
        if not i % 32:
            checkpoint()
        covered = False
        if supported >= minimum:
            for line in stray_lines.profiles(gray, q, sign):
                arc = _exterior(gray, distance, background, span, scale, line)
                if arc is None:
                    if (scale == 1 and max(72., .12*span) <= len(line.points) <= 600 and
                            line.sigma < 1.5 and line.signal > 4. and
                            line.reliable.mean() > .88):
                        interrupted.append(line)
                    continue
                points, anchor = arc
                (accepted if anchor else detached).append(points)
                if anchor and scale == 1:
                    witnesses.append(line)
                covered |= anchor and len(points) > .55*len(q)
        if scale == 1 and not covered:
            line = stray_tips.exposed(gray, distance, background, span, q, sign)
            if line is not None:
                radius = np.clip(.64+line.sigma*2.85+1.18*line.halo, 2.3, 5.6)
                tips.append(_pack(line, radius))
                witnesses.append(line)
            else:
                taper = stray_tips.tapered(gray, distance, background, span, q, sign)
                if taper is not None:
                    radius = np.clip(.64+2.85*taper.sigma+1.18*taper.halo, 2.3, 5.6)
                    tips.append(_pack(taper, radius))
    recovered = set()
    for main, other in _crossing_groups(interrupted, search, distance, background, span):
        arc = _exterior(gray, distance, background, span, scale, main, crossing=True)
        if arc is None or not arc[1]:
            continue
        branch = _exterior(gray, distance, background, span, scale, other, crossing=True)
        if branch is None:
            continue
        for line, (path, _) in ((main, arc), (other, branch)):
            if id(line) not in recovered:
                tips.append(path)
                recovered.add(id(line))
    if not accepted and not tips:
        return
    if detached and accepted:
        anchors = np.concatenate(accepted)
        reach = np.clip(.04*span, 8., 21.)
        accepted.extend(trace for trace in detached if _connected_tail(trace, anchors, reach))
    if source is not None and scale == 1:
        for line, radius in stray_tips.crossings(source, gray, domain, distance, background,
                                                span, witnesses, checkpoint):
            tips.append(_pack(line, radius))
    if scale == 1:
        for line in stray_tips.tails(gray, search, background, span, witnesses, checkpoint):
            radius = np.clip(.64+line.sigma*2.85+1.18*line.halo, 2.3, 5.6)
            tips.append(_pack(line, radius))
    # Only the original anchors qualify otherwise detached segments.
    for path in accepted+tips:
        _stop_at_lock(gray, distance, span, path)
    return np.concatenate(accepted+tips)


def _best(records):
    """One write per pixel even where the same strand appears at two scales."""
    order = np.lexsort((-records['score'], records['t']))
    first = np.r_[True, np.diff(records['t'][order]) != 0]
    return records[order[first]]


def _instructions(points, scale, domain, checkpoint):
    """Rasterise a continuous footprint, with two flanks for eligibility.

    Gate complete transverse sections, not individual pixels according to
    how dark they currently look. Per-pixel colour thresholds leave black
    specks at the root and clip the undershoot of a bright strand.
    """
    h, w = domain.shape
    step = np.float32([w/round(w/scale), h/round(h/scale)])
    edge = int(np.ceil(6.4*scale))
    axis = np.arange(-edge, edge+1, dtype=np.int32)
    dy, dx = np.repeat(axis, len(axis)), np.tile(axis, len(axis))
    batch = max(1, 250000//len(dx))
    for start in range(0, len(points), batch):
        checkpoint()
        q = points[start:start+batch]
        xy = (q[:, :2]+.5)*step-.5
        radius = q[:, 5]*scale
        offset = 1.22*radius[:, None]*q[:, 2:4]
        lx, ly = np.rint(xy-offset).astype(np.int32).T
        rx, ry = np.rint(xy+offset).astype(np.int32).T
        valid = ((lx >= 0) & (rx >= 0) & (lx < w) & (rx < w) &
                 (ly >= 0) & (ry >= 0) & (ly < h) & (ry < h))
        ids = np.flatnonzero(valid)
        valid[ids] &= domain[ly[ids], lx[ids]] & domain[ry[ids], rx[ids]]
        if not valid.any():
            continue
        xc, yc = np.rint(xy).astype(np.int32).T
        col = xc[:, None]+dx
        row = yc[:, None]+dy
        distance = np.hypot(col-xy[:, 0:1], row-xy[:, 1:2])
        i, j = np.nonzero(valid[:, None] & (distance < radius[:, None]+.5) &
                          (col >= 0) & (col < w) & (row >= 0) & (row < h))
        x, y = col[i, j], row[i, j]
        r = radius[i]
        z = np.clip((r+.5-distance[i, j])/np.maximum(.85, .45*r), 0., 1.)
        weight = q[i, 7]*z*z*(3.-2.*z)
        keep = domain[y, x] & (weight > .015)
        if not keep.any():
            continue
        score = weight*(1.+.25*_ramp(q[i, 4], 4., 30.))/scale**.25
        records = np.empty(keep.sum(), dtype=_FIELDS)
        values = y*w+x, ly[i]*w+lx[i], ry[i]*w+rx[i], q[i, 6], weight, score
        for name, field in zip(_FIELDS.names, values):
            records[name] = field[keep]
        yield _best(records)


def _soften_clumps(edits, stack, gray, span):
    """Retain the texture of dense tufts near an uncertain silhouette.

    Count equivalent traces, not painted area. A broad defocused single
    hair may cover a whole window; its width alone must not make a tuft.
    """
    h, w = gray.shape
    target, left, right = (edits[name] for name in ('t', 'l', 'r'))
    separation = np.hypot(left % w-right % w, left // w-right // w)
    count = np.zeros((h, w), np.float32)
    count.flat[target] = edits['w']*1.22/np.maximum(2., separation)
    n = int(np.clip(.108*span, 48., 99.))
    traces = cv2.boxFilter(count, cv2.CV_32F, (n, n), normalize=False,
                           borderType=cv2.BORDER_CONSTANT).ravel()[target]/n
    bg = cv2.resize(stack[..., 0], (w, h)).ravel()[target].astype(np.float32)
    risk = _ramp(bg, 235., 153.)*_ramp(traces, .85, 2.1)
    # A narrow gap between two locks can be mistaken for an exterior.
    # Check for an open flank more than a few fibre widths away, without
    # requiring the side facing the head to be part of the background.
    x, y = (left % w+right % w)*.5, (left // w+right // w)*.5
    length = np.maximum(separation, 1.)
    reach = np.maximum(max(.036*span, 20.), 1.45*length)
    dx = (right % w-left % w)*reach/length
    dy = (right // w-left // w)*reach/length
    guide = cv2.boxFilter(gray, cv2.CV_32F, (11, 11))
    jump = np.minimum(abs(_sample(guide, x-dx, y-dy)-gray.ravel()[left]),
                      abs(_sample(guide, x+dx, y+dy)-gray.ravel()[right]))
    risk = np.maximum(risk, _ramp(jump, 11., 35.))
    risk = np.maximum(risk, .57*_ramp(traces, 1.85, 3.65))
    edits['w'] *= (1.-.84*risk)


def _measure(source, face, neighbours, checkpoint):
    checkpoint()
    try:
        stack, _ = segmentation._semantic(source)
    except (OSError, ImportError, RuntimeError, ValueError, cv2.error):
        return _Plan('unavailable', '本地发肤分割不可用，已保留原图')
    checkpoint()
    hands = ()
    if np.count_nonzero(stack[..., 2] > 45) >= 10:
        try:
            hands = hand_masks.detect(source)
        except (OSError, ImportError, RuntimeError, ValueError, cv2.error):
            return _Plan('unavailable', '无法确认手部位置，已保留原图')
    support = _support(stack, face, neighbours, source.alpha, hands, source)
    if isinstance(support, _Plan):
        return support
    domain, distance, span = support
    image = model_runtime.analysis_image(source, _EDGE)
    h, w = image.shape[:2]
    factor = w/stack.shape[1]
    span *= factor
    distance *= factor
    valid = cv2.resize(domain, (w, h), interpolation=cv2.INTER_NEAREST) != 0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)*255.
    chunks = []
    count = 0
    for scale in (1, 2, 4):
        checkpoint()
        if (scale > 1 and span/scale < 80) or min(h, w) < 16*scale:
            break
        size = round(w/scale), round(h/scale)
        d = cv2.resize(distance, size, interpolation=cv2.INTER_LINEAR)/scale
        branch = cv2.resize(domain, size, interpolation=cv2.INTER_NEAREST)
        g = gray if scale == 1 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        exterior = cv2.resize(stack[..., 0], size)
        candidates = _ridges(g, branch, d, exterior, span/scale, scale, checkpoint, source)
        if candidates is None:
            continue
        for selected in _instructions(candidates, scale, valid, checkpoint):
            chunks.append(selected)
            count += len(selected)
            if count > 480000:
                return _Plan('texture', '发缘细节过密，建议局部手修')
    if not chunks:
        return _Plan('none', '没有足够明确的背景散丝，已保留原图')
    edits = _best(np.concatenate(chunks))
    _soften_clumps(edits, stack, gray, span)
    if np.count_nonzero(edits['w'] > .45) < max(4., span*.02):
        return _Plan('none', '散丝与背景难以区分，已保留原图')
    edits.flags.writeable = domain.flags.writeable = False
    return _Plan('ok', '已定位背景散丝，建议放大检查发梢', (w, h), edits, domain)


def _plan(doc, face, others, checkpoint):
    if doc is None or not face:
        return _Plan('no_face', '请先选择人物')
    ref = getattr(doc, '_analysis_source', None)
    source = (ref() if ref is not None else None) or doc
    if _frame(face, source.width, source.height) is None:
        return _Plan('no_face', '缺少可靠的面部定位')
    neighbours = tuple(_box(o) for o in (others or ()))
    expected = face.get('face_count', 1)
    if (type(expected) is not int or not 1 <= expected <= len(neighbours)+1 or
            None in neighbours):
        return _Plan('overlap', '无法确认其他人物的位置，已保留原图')
    token = getattr(source, 'source_hash', '')
    if len(token) != 64 or source.alpha is not None:
        return _measure(source, face, neighbours, checkpoint)
    points = np.asarray(face['landmarks'], np.float32)
    key = (token, source.width, source.height, bool(source.metadata.get('preview_only')),
           points.tobytes(), tuple(sorted(neighbours)))
    model_runtime.register_close(close)
    # The inspector and a render often start together. Only one does the
    # expensive work; a queued render can still be cancelled while waiting.
    while True:
        checkpoint()
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key]
            event = _pending.get(key)
            if event is None:
                event = _pending[key] = threading.Event()
                break
        event.wait(.05)
    try:
        result = _measure(source, face, neighbours, checkpoint)
        checkpoint()
        with _lock:
            if _pending.get(key) is event and result.status != 'unavailable':
                _cache[key] = result
                while len(_cache) > 10 or sum(v.memory() for v in _cache.values()) > _MAX_CACHE:
                    _cache.popitem(last=False)
        return result
    finally:
        with _lock:
            if _pending.get(key) is event:
                del _pending[key]
            event.set()


def inspect(doc, face, others=()):
    """Return a short, non-persistent diagnosis for the active person."""
    plan = _plan(doc, face, others, lambda: None)
    return {'status': plan.status, 'message': plan.message}


def _project(plan, w, h, checkpoint):
    """Map sparse edits, never a filled-in image, to the current resolution."""
    sw, sh = plan.size
    edits = plan.edits
    if (w, h) == (sw, sh):
        for start in range(0, len(edits), 80000):
            yield edits[start:start+80000]
        return
    sx, sy = w/sw, h/sh
    if max(sx, sy) <= 1.:
        # Multiple fine strands may occupy a single preview pixel. Apply
        # the most reliable one once, with distinct samples on either side.
        e = edits.copy()
        for name in ('t', 'l', 'r'):
            pos = edits[name]
            x = np.floor((pos % sw+.5)*sx).astype(np.int32)
            y = np.floor((pos // sw+.5)*sy).astype(np.int32)
            e[name] = y*w+x
        e = e[(e['t'] != e['l']) & (e['t'] != e['r'])]
        if len(e):
            yield _best(e)
        return

    # Large original: interpolate coverage only. All high-resolution donors
    # are offsets into the current render. Avoid a canvas-sized float mask.
    alpha = np.zeros((sh, sw), np.float32)
    alpha.flat[edits['t']] = edits['w']
    nx, ny = int(np.ceil(sx)), int(np.ceil(sy))
    step = max(1, 100000//(nx*ny))
    grid_y, grid_x = np.indices((ny, nx), dtype=np.int32)
    for start in range(0, len(edits), step):
        checkpoint()
        chunk = edits[start:start+step]
        col, row = chunk['t'] % sw, chunk['t'] // sw
        xx = np.ceil(col*sx-.5).astype(np.int32)[:, None]+grid_x.ravel()
        yy = np.ceil(row*sy-.5).astype(np.int32)[:, None]+grid_y.ravel()
        i, j = np.nonzero((xx < (col[:, None]+1)*sx-.5) & (yy < (row[:, None]+1)*sy-.5))
        x, y = xx[i, j], yy[i, j]
        e = chunk[i]
        e['t'] = y*w+x
        e['w'] = _sample(alpha, (x+.5)/sx-.5, (y+.5)/sy-.5)
        valid = e['w'] > .015
        for name in ('l', 'r'):
            a = x+np.rint((e[name] % sw-col[i])*sx).astype(np.int32)
            b = y+np.rint((e[name] // sw-row[i])*sy).astype(np.int32)
            valid &= (a >= 0) & (a < w) & (b >= 0) & (b < h)
            e[name] = b*w+a
        if valid.any():
            yield e[valid]


def apply(doc, rgb, face, strength, others=(), checkpoint=lambda: None):
    """Blend a source-relative, background-only repair with a 0–100 slider."""
    amount = float(strength)/100.
    if not np.isfinite(amount) or amount <= 0. or doc is None or not face:
        return rgb
    h, w = rgb.shape[:2]
    if (w, h) != (doc.width, doc.height) or min(w, h) < 16:
        return rgb
    checkpoint()
    plan = _plan(doc, face, others, checkpoint)
    if plan.edits is None:
        return rgb
    checkpoint()
    return _render(doc, rgb, plan, min(1., amount)*100., checkpoint)


_TILE = 288
_PIXEL = np.dtype([('t', 'i4'), ('ink', 'f4'), ('radius', 'f4')])


def _tiles(doc, plan, w, h, checkpoint):
    """Group the strokes once. Each donor halo needs at most eight neighbours."""
    mh, mw = plan.domain.shape
    pitch = (w+_TILE-1)//_TILE
    tiles = {}
    for batch in _project(plan, w, h, checkpoint):
        checkpoint()
        valid = np.ones(len(batch), bool)
        for field in ('t', 'l', 'r'):
            idx = batch[field]
            if doc.alpha is not None:
                valid &= doc.alpha.flat[idx] >= 1.
            # The new grid must still have opaque background on both flanks.
            x = ((idx % w+.5)*(mw/w)).astype(np.int32)
            y = ((idx // w+.5)*(mh/h)).astype(np.int32)
            valid &= plan.domain[y, x] > 0
        if not valid.any():
            continue
        rows = batch[valid]
        left, right = rows['l'], rows['r']
        pixels = np.empty(len(rows), dtype=_PIXEL)
        pixels['radius'] = np.hypot(left % w-right % w, left // w-right // w)/2.44
        pixels['ink'] = rows['sign']*rows['w']
        pixels['t'] = target = rows['t']
        tile = (target % w)//_TILE+pitch*((target // w)//_TILE)
        order = np.argsort(tile)
        for ids in np.split(order, np.flatnonzero(np.diff(tile[order]))+1):
            row, col = divmod(int(tile[ids[0]]), pitch)
            tiles.setdefault((row, col), []).append(pixels[ids])
    return tiles


def _render(doc, rgb, plan, strength, checkpoint):
    """Reconstruct simultaneous traces in small windows, with donor overlap."""
    h, w = rgb.shape[:2]
    mh, mw = plan.domain.shape
    tiles = _tiles(doc, plan, w, h, checkpoint)
    result = None
    for (row, col), parts in tiles.items():
        checkpoint()
        pixels = np.concatenate(parts) if len(parts) > 1 else parts[0]
        r = float(np.clip(pixels['radius'].max(), 1.4, 15.))
        halo = int(np.ceil(3.6*r+8))
        y, x = np.divmod(pixels['t'], w)
        a, b = max(0, x.min()-halo), max(0, y.min()-halo)
        c, d = min(w, x.max()+1+halo), min(h, y.max()+1+halo)
        region = np.s_[b:d, a:c]
        ix = ((np.arange(a, c)+.5)*(mw/w)).astype(int)
        iy = ((np.arange(b, d)+.5)*(mh/h)).astype(int)
        allowed = plan.domain[iy[:, None], ix] > 0
        if doc.alpha is not None:
            allowed &= doc.alpha[region] >= 1.
        ink = np.zeros(allowed.shape, np.float32)
        for j in range(b//_TILE, (d-1)//_TILE+1):
            for i in range(a//_TILE, (c-1)//_TILE+1):
                for group in tiles.get((j, i), ()):
                    yy, xx = np.divmod(group['t'], w)
                    loc = (xx >= a) & (xx < c) & (yy >= b) & (yy < d)
                    ink[yy[loc]-b, xx[loc]-a] = group['ink'][loc]
        patch = stray_restore.paint(rgb[region], allowed, ink, -ink, r, strength)
        if patch is None:
            continue
        u, v, delta = patch
        u, v = u+a, v+b
        core = (u//_TILE == col) & (v//_TILE == row)
        if core.any():
            if result is None:
                result = rgb.copy()
            result[v[core], u[core]] += delta[core]
    checkpoint()
    return rgb if result is None else result
