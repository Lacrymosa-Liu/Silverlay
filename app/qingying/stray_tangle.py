"""Independent pairs of short, dark filaments on a neck or shoulder.

A strand can curve through another strand before reaching either the hair
mask or an existing anchor. Use mutual support only for independently
exposed ridges. In particular, two fragments on one rail cannot support
each other. A verified pair can witness a short crossing arm at two
scales. No arm can support another.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from . import stray_follow, stray_lines, stray_links


@dataclass(frozen=True)
class _Run:
    line: stray_lines.Profile
    near: float
    vertical: float
    thin: bool
    crossing_only: bool


def _hook(normal):
    """A small hook turns progressively. A junction changes course abruptly."""
    angle = np.unwrap(np.arctan2(normal[:, 1], normal[:, 0]))
    rotation = angle[8:]-angle[:-8]
    acceleration = rotation[8:]-rotation[:-8]
    return np.ptp(angle) > 2.1 and abs(acceleration).max() < .63


def _evidence(rgb, gray, xy):
    q = stray_lines._smooth(xy, 1.15)
    n = stray_lines.normals(xy, 3.35)
    turn = np.linalg.norm(n[8:]-n[:-8], axis=1)
    tight = turn[4:-4].max() > .77
    if tight and (turn[4:-4].max() > 1.15 or not _hook(n)):
        return
    # Compare *radial* recovery against *longitudinal* grain. A crossing
    # briefly obscures the flanks, so use medians rather than maxima.
    z = np.float32([1., 2., 3., 4., 5., 7., 12.])
    strip = stray_lines.sample(gray, q, n, np.r_[-z[::-1], 0., z])
    sides = np.stack((strip[:, len(z)-1::-1], strip[:, len(z)+1:]), axis=2)
    excess = sides-strip[:, len(z):len(z)+1, None]
    levels = np.median(excess.mean(2), axis=0)
    power = levels[1:4].max()
    if (power < 5.6 or levels[0] < .134*power or levels[1] < .43*power or
            levels[5] > 1.32*power or levels[6] > 1.62*power):
        return
    close = excess[:, 1:3].mean(1)
    outer = excess[:, 3:5].mean(1)
    clear = ((close.min(1) > .12*power) & (outer.min(1) > .07*power)
             & (close.mean(1) > .34*power))
    grain = np.median(abs(np.diff(sides[:, 3:5], axis=0)))
    variation = np.median(abs(np.diff(sides[:, 2:5], axis=1)))
    signal = power/max(1., grain+variation)
    skew = np.median(abs(close[:, 0]-close[:, 1]))
    height = np.median(close.min(1))/power
    sigma = math.sqrt(-.5/math.log(1.-min(.82, levels[0]/power)))
    if tight and (sigma >= 1.07 or signal < 3.8 or clear.mean() < .86):
        return
    left, mid, right = stray_lines.sample(rgb, q, n, [-3., 0., 3.]).transpose(1, 0, 2)
    colour = np.median(.5*(left+right)-mid, axis=0)*255.
    line = stray_lines.Profile(q, n, 1., power, sigma, signal, grain, variation, skew, 0., clear)
    return line, turn, height, colour, levels[-1]


def _measure(rgb, gray, xy, horizontal, vertical, near):
    found = _evidence(rgb, gray, xy)
    if found is None:
        return
    line, turn, height, colour, _ = found
    sigma, power = line.sigma, line.contrast
    signal, skew, clear = line.signal, line.skew, line.reliable
    thin = sigma < 1.07
    if thin:
        # A narrow, steep-sided peak can bend tightly in a tangle.
        ordinary = (clear.mean() >= .77 and height >= .61 and skew <= .34*power
                    and signal >= 3.3 and power >= 9.)
    else:
        # Wider shadows are easily confused with horizontal skin folds,
        # clavicles and necklaces. Insist on the outer, oblique runs.
        ordinary = (power >= 7. and abs(horizontal) >= .39 and vertical >= .52
                    and near <= .18 and sigma <= 1.85 and clear.mean() >= .69
                    and height >= .51 and skew <= .33*power and signal >= 3.7
                    and (sigma <= 1.58 or signal >= 3.9)
                    and turn[5:-5].max() <= .59 and np.mean(turn > .25) <= .24)
    if not ordinary and (abs(horizontal) < .32 or near > .25 or sigma > 1.95 or
                         power > 22. or clear.mean() < .65 or height < .46 or
                         skew > .50*power or signal < 2.65 or turn.max() > .58):
        return
    if colour.min() < .35*power or np.ptp(colour) > (.42 if thin else .74)*power:
        return
    return _Run(line, near, vertical, thin, not ordinary)


def _crossing(a, b, size, body):
    """Test the four arms of a faint X, not merely two nearby responses."""
    u, v = a.line, b.line
    if (min(a.near, b.near) > .16 or max(u.signal, v.signal) < 3.5
            or abs(u.sigma-v.sigma) > .52
            or min(u.contrast, v.contrast) < .47*max(u.contrast, v.contrast)):
        return False
    p, q = u.points, v.points
    if np.any(p.max(0)+2.2 < q.min(0)) or np.any(q.max(0)+2.2 < p.min(0)):
        return False
    dist = np.linalg.norm(p[:, None]-q, axis=2)
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    if dist[i, j] > 2.2 or abs(u.normal[i] @ v.normal[j]) > .59:
        return False
    x, y = np.rint(np.linspace(p[i], q[j], 7)).astype(int).T
    if not body[y, x].all():
        return False
    for line, k in ((u, i), (v, j)):
        if min(k, len(line.points)-k-1) < max(9., .02*size):
            return False
        for side in (line.reliable[max(0, k-24):k-2], line.reliable[k+3:k+25]):
            if side.mean() < .55:
                return False
        x, y = np.rint(line.points[k-5:k+6]).astype(int).T
        if not body[y, x].all():
            return False
    return True


def _pair(a, b, size, domain):
    if a.thin != b.thin:
        return False
    u, v = a.line, b.line
    small, large = sorted((len(u.points), len(v.points)))
    if (large < .13*size or min(u.contrast, v.contrast) < .35*max(u.contrast, v.contrast)
            or max(a.vertical, b.vertical) < .46):
        return False
    if a.thin:
        if (abs(u.sigma-v.sigma) > .24 or min(a.near, b.near) > .18 or
                max(u.signal, v.signal) < 4.65):
            return False
        reach = min(.047*size, .55*small)
    else:
        if (max(u.signal, v.signal) < 4.25 or min(a.near, b.near) > .14 or
                max(u.sigma, v.sigma) > 1.53*min(u.sigma, v.sigma)):
            return False
        reach = min(.085*size, .96*small)
    p, q = u.points[::4], v.points[::4]
    if np.any(p.max(0)+reach < q.min(0)) or np.any(q.max(0)+reach < p.min(0)):
        return False
    d = np.linalg.norm(p[:, None]-q, axis=2)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    gap = d[i, j]
    if gap > reach or np.median(d.min(1 if len(p) <= len(q) else 0)) < 5.:
        return False
    # Parallel rails and collinear fragments must not corroborate each
    # other. A bend in either curve also reduces this agreement.
    if abs(u.normal.mean(0) @ v.normal.mean(0)) > .986:
        return False
    xy = np.linspace(p[i], q[j], math.ceil(2*gap)+2)
    x, y = np.rint(xy).astype(int).T
    return domain[y, x].all()


def pairs(rgb, gray, body, shadow, horizontal, vertical, distance, size):
    """A shadow may support a path. Only bare body can receive a stroke."""
    domain = (body | shadow) & (distance < .4)
    if not domain.any():
        return
    x, y, w, h = cv2.boundingRect(np.uint8(domain))
    if max(w, h) < .10*size:
        return
    x0, y0 = max(0, x-12), max(0, y-12)
    box = np.s_[y0:y+h+12, x0:x+w+12]
    minimum = max(25., .057*size)
    runs, faint = [], []
    for xy, sign, _ in stray_lines.measured_traces(gray[box], domain[box], minimum, bends=True):
        if sign < 0 or len(xy) > .63*size:
            continue
        xy += np.float32([x0, y0])
        x, y = np.rint(xy).astype(int).T
        near = distance[y, x].min()
        if near > .28 or body[y, x].mean() < .64:
            continue
        u, v = horizontal[y, x], vertical[y, x]
        if abs(u.mean()) < .24 and v.mean() < .69:
            continue
        direction = abs(v[4:]-v[:-4]).mean()*size/4.
        run = _measure(rgb, gray, xy, u.mean(), direction, near)
        if run is not None:
            if run.crossing_only:
                if len(faint) <= 64 and v.mean() >= .65 and body[y, x].mean() >= .85:
                    faint.append(run)
                continue
            runs.append(run)
            if len(runs) > 64:
                return
    if len(runs)+len(faint) <= 64:
        runs.extend(faint)
    paired = set()
    for i, a in enumerate(runs):
        for j, b in enumerate(runs[:i]):
            if i in paired and j in paired:
                continue
            if a.crossing_only or b.crossing_only:
                if _crossing(a, b, size, body):
                    paired.update((i, j))
            elif _pair(a, b, size, domain):
                paired.update((i, j))
    for i in sorted(paired):
        yield runs[i].line


def _branch(rgb, gray, xy, body, seeds, reach):
    """A broken arm must resemble one of the *original* pair, on bare skin."""
    found = _evidence(rgb, gray, xy)
    if found is None:
        return
    line, turn, height, colour, far = found
    power = line.contrast
    if (turn.max() > .56 or height < .43 or line.signal < 2.8 or power < 6.5
            or line.reliable.mean() < .69 or line.skew > .51*power
            or not .25*power < far < 1.48*power or colour.min() < .35*power):
        return
    p = line.points
    lo, hi = p.min(0)-reach, p.max(0)+reach
    best, match = reach, None
    for seed in seeds:
        q = seed.points
        if np.any(q.max(0) < lo) or np.any(q.min(0) > hi):
            continue
        d = np.linalg.norm(p[:, None]-q, axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] < best:
            best = d[i, j]
            match = seed, i, j, np.median(d.min(1))
    if match is None:
        return
    seed, i, j, separation = match
    if (separation < 2.5 or abs(line.normal[i] @ seed.normal[j]) > .98
            or abs(line.sigma-seed.sigma) > .43
            or not .4*seed.contrast < power < 1.85*seed.contrast):
        return
    x, y = np.rint(np.linspace(p[i], seed.points[j], 19)).astype(int).T
    if not body[y, x].all():
        return
    if np.ptp(colour) > .45*power:
        # The red channel on warm skin can have much less contrast.
        # Verify the same imbalance on the witnessed hair.
        left, mid, right = stray_lines.sample(
            rgb, seed.points, seed.normal, [-3., 0., 3.]).transpose(1, 0, 2)
        reference = np.median(.5*(left+right)-mid, axis=0)*255.
        if abs(reference/seed.contrast-colour/power).max() > .24:
            return
    return line


def _finish(gray, body, line):
    """Avoid leaving a broken end just beyond the common two-scale run."""
    q, reliable = line.points, line.reliable
    limit = min(32, len(q))
    for step, tail, normal, good in stray_follow.follow(gray, body, line, 1., limit):
        if good.mean() < .82:
            continue
        left, core, right = stray_lines.sample(gray, tail, normal, [-3., 0., 3.]).T
        peak = np.median(.5*(left+right)-core)
        if not .38*line.contrast < peak < 1.7*line.contrast:
            continue
        q = np.concatenate((q[::step], tail))[::step]
        reliable = np.concatenate((reliable[::step], good))[::step]
    if len(q) == len(line.points):
        return line
    return replace(line, points=q, reliable=reliable, normal=stray_lines.normals(q, 2.9))


def branches(rgb, gray, body, seeds, size):
    """Re-check direct, unjoined arms beside a verified pair at two scales."""
    if not 2 <= len(seeds) <= 48:
        return
    points = np.concatenate([p.points for p in seeds])
    radius = int(np.clip(.11*size, 32, 82))
    x, y = np.maximum(0, np.floor(points.min(0)-radius-12)).astype(int)
    u, v = np.ceil(points.max(0)+radius+13).astype(int)
    box = np.s_[y:v, x:u]
    origin = np.float32([x, y])
    nearby = np.zeros(gray[box].shape, np.uint8)
    paths = [np.rint(p.points-origin).astype(np.int32) for p in seeds]
    cv2.polylines(nearby, paths, False, 1)
    zone = cv2.dilate(nearby, np.ones((2*radius+1,)*2, np.uint8))
    search = body[box] & (zone > 0)
    confirmed = np.zeros_like(nearby)
    minimum = max(18., .028*size)
    clearance = None
    for scale in (None, 1.):
        curves = stray_lines.measured_traces(gray[box], search, minimum,
                                             fine_sign=scale, fragments=True)
        for xy, sign, _ in curves:
            if sign < 0 or len(xy) > min(110., .19*size):
                continue
            ix, iy = np.rint(xy).astype(int).T
            if scale and confirmed[iy, ix].mean() < .48:
                continue
            line = _branch(rgb, gray, xy+origin, body, seeds, min(8., .017*size))
            if line is None:
                continue
            if scale:
                line = _finish(gray, body, line)
                # Cutting a little piece out of a longer strand touching
                # jewellery can leave a pair of conspicuous loose ends.
                if clearance is not None:
                    x, y = np.rint(line.points-origin).astype(int).T
                    if (x.min() < 0 or y.min() < 0 or x.max() >= clearance.shape[1] or
                            y.max() >= clearance.shape[0] or clearance[y, x].min() < 4.):
                        continue
                yield line
            else:
                cv2.polylines(confirmed, [np.rint(xy).astype(np.int32)], False, 1, 2)
        if not confirmed.any():
            return
        if scale is None:
            n = int(np.clip(round(.012*size), 4, 10))
            clearance = stray_links.distance(rgb[box], gray[box], body[box], n)


def bridge(line, body, shadow, size, reach):
    """Find a brief loss of skin confidence *between* two clear banks.

    Do not grant permission beyond either end or through any third
    material. A low-confidence bank can never supply its own witness.
    """
    if line.signal < 4.7 or line.contrast < 12. or len(line.points) < 48:
        return
    q = line.points
    sure = np.ones(len(q), bool)
    veto = np.zeros(len(q), bool)
    for offset in np.linspace(-reach, reach, math.ceil(2*reach)+1):
        x, y = np.rint(q+offset*line.normal).astype(int).T
        sure &= body[y, x]
        veto |= ~(body[y, x] | shadow[y, x])
    if sure.all():
        return
    at = np.flatnonzero(sure)
    runs = np.split(at, np.flatnonzero(np.diff(at) > 1)+1)
    anchors = [run for run in runs if len(run) >= max(12, .14*len(q))
               and line.reliable[run].sum() >= 6]
    if len(anchors) < 2:
        return
    start, end = anchors[0][-1]+1, anchors[-1][0]
    if (not 0 < end-start <= min(.12*size, .42*len(q)) or
            veto[start:end].any() or line.reliable[start:end].mean() < .76):
        return
    return slice(start, end)


def spots(gray, points, size):
    """Guard compact dark marks beside a filament, including a mole at its tip.

    Remove thin dark features from the *test* using a disk. A spot remains
    dark and recovers in every opposing pair of directions. A linear groove
    has at least one axis without such relief. Only return veto distances.
    """
    r = int(np.clip(round(.005*size), 2, 4))
    x, y = np.maximum(0, np.floor(points.min(0)-12*r)).astype(int)
    u, v = np.ceil(points.max(0)+12*r+1).astype(int)
    crop = gray[y:v, x:u]
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)
    base = cv2.dilate(cv2.GaussianBlur(crop, (5, 5), .87), disk)
    tone = cv2.GaussianBlur(base, (0, 0), 1.3)
    relief = cv2.blur(tone, (8*r+1,)*2)-tone
    yy, xx = np.nonzero(relief > 18.)
    if not len(yy):
        return
    mid = tone[yy, xx]
    ok = np.ones(len(xx), bool)
    for angle in np.arange(8)*math.pi/8:
        dx, dy = np.rint(np.float32([math.cos(angle), math.sin(angle)])*2.7*r).astype(int)
        a = tone[np.clip(yy+dy, 0, tone.shape[0]-1), np.clip(xx+dx, 0, tone.shape[1]-1)]
        b = tone[np.clip(yy-dy, 0, tone.shape[0]-1), np.clip(xx-dx, 0, tone.shape[1]-1)]
        ok &= .5*(a+b) > mid+11.5
        if not ok.any():
            return
    mask = np.ones(tone.shape, np.uint8)
    mask[yy[ok], xx[ok]] = 0
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)/r
    return np.s_[y:y+tone.shape[0], x:x+tone.shape[1]], distance
