"""Follow fine pale ends over dark clothing, without enlarging the face view.

A small context map schedules at most one high-resolution window on each
side. The context itself is never painted. Two independent, exposed roots
must witness a group before a short crossing or tip can be considered.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import hair_view as view, stray_detail, stray_follow, stray_lines, stray_textile

INNER_LIMIT = .215


def _distance(mask, size):
    return cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)/size


def _cloth(fr, stack, hair, *, transition=False):
    fabric, body, accessory, skin, bg = (fr.sample(stack, i) for i in (4, 2, 5, 3, 0))
    solid = ((fabric > 96) & (hair < 147) & (body < 34)
             & (accessory < 18) & (skin < 30) & (bg < 32))
    if not transition:
        return solid
    mixed = ((fabric > 42) & (hair < 180) & (body < 25)
             & (accessory < 14) & (skin < 24) & (bg < 26))
    return solid, mixed


def _patches(source, face, stack):
    fr = view.frame(source, face, extent=(-1.56, .52, 1.56, 2.08), limit=680, minwidth=135)
    if fr is None:
        return
    size = fr.unit
    hair = fr.sample(stack, 1)
    core = hair > 134
    if core.sum() < .025*size**2:
        return
    u, v = fr.grid()
    cloth = _cloth(fr, stack, hair) & (abs(u) > .34) & (abs(u) < 1.55) & (v > .62) & (v < 2.03)
    limit = .005*size**2
    near = _distance(core, size)
    if (cloth & (near < .13)).sum() < limit:
        return
    gray = cv2.cvtColor(fr.photo(source), cv2.COLOR_RGB2GRAY)*255.
    level = cv2.blur(gray, (int(np.clip(round(.025*size), 3, 9)),)*2)
    pale = core & (level > 62.)
    if not pale.any():
        return
    live = cloth & (near < .155) & (_distance(pale, size) < .28) & (level < 113.)
    locks = cv2.blur(np.where(core, gray, 0.), (5, 5))
    for side in (u < 0, u > 0):
        local = live & side
        if local.sum() < limit:
            continue
        base = np.median(level[local])
        close = core & side & (_distance(local, size) < .31)
        if base > 91. or not close.any() or np.percentile(locks[close], 90) < max(74., base+19.):
            continue
        y, x = np.nonzero(local)
        pad = int(.113*size)
        box = np.clip([x.min()-pad, y.min()-pad, x.max()+pad+1, y.max()+pad+1],
                      0, [fr.width, fr.height]*2)
        rows, cols = fr.slices((fr.h, fr.w), box)
        w, h = cols.stop-cols.start, rows.stop-rows.start
        # Reserve context for a tip beyond a crossing. At native resolution
        # this costs no sampling precision and stays inside the same budget.
        border = min(46, (1160-max(w, h))//2)
        if border > 0 and fr.span <= 1100:
            rows = slice(max(0, rows.start-border), min(fr.h, rows.stop+border))
            cols = slice(max(0, cols.start-border), min(fr.w, cols.stop+border))
            w, h = cols.stop-cols.start, rows.stop-rows.start
        scale = min(1., 1160/max(w, h), 1100/fr.span)
        if min(w, h)*scale >= 56:
            yield replace(fr, bounds=(cols.start, rows.start, cols.stop, rows.stop),
                          width=round(w*scale), height=round(h*scale))


def windows(source, face, others, stack, protect):
    for fr in _patches(source, face, stack):
        hair = fr.sample(stack, 1)
        u, v = fr.grid()
        cloth, mixed = _cloth(fr, stack, hair, transition=True)
        allowed = (abs(u) > .23) & (abs(u) < 1.60) & (v > .59) & (v < 2.12)
        allowed &= (view.avoid(fr, source, face, others) | fr.sample(protect)) == 0
        cloth &= allowed
        if not cloth.any():
            continue
        mixed &= allowed & ~cloth
        distance = _distance(hair >= 124, fr.unit)
        rgb = fr.photo(source)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)*255.
        yield fr, rgb, gray, cloth, distance, mixed


def _profile(rgb, gray, domain, distance, size, line):
    if line.grain > 3.4 or len(line.points) > min(300., .34*size):
        return
    q = line.points
    y, x = np.rint(q).astype(int).T[::-1]
    if not domain[y, x].all():
        return
    dist = distance[y, x]
    root, tip = sorted((dist[0], dist[-1]))
    if root > .113:
        return
    banks = stray_lines.sample(rgb, q, line.normal, [-3.1, 0., 3.1])*255.
    base = .5*(banks[:, 0]+banks[:, 2])
    channels = np.median(banks[:, 1]-base, axis=0)/line.contrast
    if (channels.min() < .54 or np.ptp(channels) > .46 or np.median(base) > 104.
            or stray_textile.repeated(gray, q, -1)
            or stray_textile.exposed(rgb, gray, q, -1) is None):
        return
    # A straight silver thread parallel to a seam is a poor anchor.
    rms = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(len(q))
    if len(q) > 32 and rms < .1:
        return
    stable = (line.contrast >= 10. and line.signal > 5. and line.grain < 2.8
              and line.skew < .36*line.contrast and line.reliable.mean() >= .78
              and channels.min() > .65)
    anchor = (stable and len(q) >= max(35., .039*size) and root < .036
              and dist.max() > .027 and tip-root > .014 and rms > .20)
    short = (root < .018 and line.signal > 6.5 and line.contrast > 14.
             and line.reliable.mean() > .74 and channels.min() > .63)
    if anchor or short or (len(q) > 24 and line.signal > 4.4 and rms > .17):
        return line, anchor, short


def _neighbours(line, peers, cloth, reach):
    points = np.concatenate([p.points for p in peers])
    normals = np.concatenate([p.normal for p in peers])
    stride = max(1, len(points)//1500)
    return stray_detail._relation(line, points[::stride], normals[::stride], cloth, reach)


def _needle(rgb, gray, zone, distance, size, line):
    """A very narrow bright thread over dark, possibly noisy cloth."""
    q = line.points
    power = line.contrast
    if (len(q) < 24 or line.sigma > 1. or power < 17. or line.signal < 4.2
            or line.reliable.mean() < .76 or line.skew > .49*power):
        return
    x, y = np.rint(q).astype(int).T
    d = distance[y, x]
    root, tip = sorted((d[0], d[-1]))
    if (not zone[y, x].all() or root > .14 or (tip-root < .008 and d.min() > .017)
            or stray_textile.repeated(gray, q, -1) or stray_textile._embellished(rgb, q)):
        return
    strip = stray_lines.sample(rgb, q, line.normal, [-3.1, 0., 3.1])*255.
    base = .5*(strip[:, 0]+strip[:, 2])
    tint = np.median(strip[:, 1]-base, axis=0)/power
    if tint.min() < .43 or np.ptp(tint) > 1. or np.median(base) > 107.:
        return
    rms = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(len(q))
    anchor = (line.signal > 5.3 and power >= 19. and root < .055 and rms > .21
              and len(q) >= max(42., .044*size) and line.reliable.mean() > .80
              and line.skew < .41*power)
    return line, tint, anchor


def _before_fold(gray, distance, xy):
    """Protect a fold picked up by a ridge at the free end of a strand."""
    x, y = np.rint(xy[[0, -1]]).astype(int).T
    if distance[y[0], x[0]] > distance[y[1], x[1]]:
        xy = xy[::-1]
    n = stray_lines.normals(xy, 3.)
    turn = np.linalg.norm(n[7:]-n[:-7], axis=1)
    # An abrupt turn here can be a jump onto a vertical seam.
    if turn.max() > .49:
        stop = int(np.argmax(turn > .49))-4
        if stop < 42:
            return
        xy = xy[:stop]
        n = n[:stop]
    # A grazing strand may instead come alongside a bright fold with
    # almost no turn. Stop before a sustained imbalance at the tip.
    strip = stray_lines.sample(gray, xy, n, [-8., -7., -6., -5., -4., -3.,
                                            0., 3., 4., 5., 6., 7., 8.])
    left, mid, right = np.median(strip[:, :6], axis=1), strip[:, 6], np.median(strip[:, 7:], axis=1)
    power = np.median(mid-.5*(left+right))
    weak = (abs(left-right) > .34*power) | (mid-np.maximum(left, right) < .31*power)
    support = cv2.blur(np.float32(weak)[:, None], (1, 13), borderType=cv2.BORDER_REPLICATE)
    # A sustained split can occupy much of the curve if the ridge follows
    # the seam itself. Short crossovers inside the strand are harmless.
    start = .55 if weak[-(len(xy)//4):].mean() > .5 else .70
    cut = np.flatnonzero((support.ravel() > .55) & (np.arange(len(xy)) >= start*len(xy)))
    return xy[:cut[0]-4] if len(cut) else xy


def _outer(rgb, gray, zone, distance, size):
    """Longer arcs beside a verified pair. These can never witness a root."""
    for i, (xy, _, _) in enumerate(stray_lines.measured_traces(gray, zone, 21., fine_sign=-1)):
        if i >= 1200:
            return
        if not 42 <= len(xy) <= min(380., .68*size):
            continue
        x, y = np.rint(xy).astype(int).T
        d = distance[y, x]
        if d.max() < INNER_LIMIT or d.min() > .16:
            continue
        xy = _before_fold(gray, distance, xy)
        if xy is None or not 42 <= len(xy) <= min(300., .51*size):
            continue
        line = stray_textile.compact(gray, xy, -1, paired=True)
        if line is None or line.signal < 5.3 or line.contrast < 22.:
            continue
        found = _needle(rgb, gray, zone, distance, size, line)
        if found is not None:
            yield line, found[1], False


def _far_tip(rgb, gray, cloth, line, tint):
    """Reacquire the free end beyond a fold without drawing across it."""
    tail = stray_follow.continuation(line.points, gray, cloth, -1., line.sigma,
                                     line.contrast, line.grain, 56)
    if tail is None:
        return
    points, good = tail
    if not 23 <= len(points) < 56 or good.mean() < .78:
        return
    q = stray_lines._smooth(points, 1.)
    normal = stray_lines.normals(q, 2.7)
    if np.linalg.norm(normal[6:]-normal[:-6], axis=1).max() > .36:
        return
    left, mid, right = stray_lines.sample(gray, q, normal, [-3., 0., 3.]).T
    peak = mid-.5*(left+right)
    active = (peak > .32*line.contrast) & (abs(left-right) < .40*peak)
    # The tracker stops on two-pixel knots. Do not extend a missing last
    # sample into a false second gap with the replicated filter boundary.
    if not active[-3:].any():
        return
    end = np.flatnonzero(active)[-1]+1
    steady = cv2.blur(np.float32(active[:end])[:, None], (1, 9), borderType=cv2.BORDER_REPLICATE)
    gap = np.flatnonzero(steady.ravel() < .67)
    if len(gap) < 5 or gap[0] > 6 or gap[-1] > 25:
        return
    tip = q[gap[-1]+3:end]
    if len(tip) < 16:
        return
    x, y = np.rint(q).astype(int).T
    if not cloth[y, x].all() or stray_textile.repeated(gray, tip, -1):
        return
    extra = stray_textile.compact(gray, tip, -1., paired=True)
    if (extra is None or extra.signal < 5. or abs(extra.sigma-line.sigma) > .25
            or not .48*line.contrast < extra.contrast < 1.6*line.contrast):
        return
    strip = stray_lines.sample(rgb, extra.points, extra.normal, [-3.1, 0., 3.1])*255.
    colour = np.median(strip[:, 1]-.5*(strip[:, 0]+strip[:, 2]), axis=0)
    if abs(colour/extra.contrast-tint).max() < .24:
        return extra


def _needles(rgb, gray, cloth, distance, zone, size, runs):
    """Require two independent, similarly coloured roots at both scales."""
    if not 2 <= sum(anchor for _, _, anchor in runs) <= 28 or len(runs) > 60:
        return
    outer = []
    margin = cloth & (distance >= INNER_LIMIT) & (distance < .29)
    if margin.any():
        zone = zone | (margin & (cv2.blur(gray, (17, 17)) < 135.))
        extra = list(_outer(rgb, gray, zone, distance, size))
        if len(extra) <= 12:
            outer = [line for line, _, _ in extra]
            runs = runs+extra
    # Keep the second graph narrow, even for a full shoulder.
    near = np.zeros_like(gray, np.uint8)
    for line, _, _ in runs:
        cv2.polylines(near, [np.rint(line.points).astype(np.int32)], False, 1, 18)
    joint = np.zeros_like(near)
    for xy, sign, _ in stray_lines.measured_traces(gray, zone & (near > 0), 18.):
        if sign < 0:
            cv2.polylines(joint, [np.rint(xy).astype(np.int32)], False, 1, 2)

    def supported(line):
        x, y = np.rint(line.points).astype(int).T
        return joint[y, x].mean() >= .65

    active = [(p, colour, anchor) for p, colour, anchor in runs if supported(p)]

    def beside(p, tint, roots, reach):
        peers = [other for other, ref in roots if other is not p and abs(ref-tint).max() < .24]
        return peers and _neighbours(p, peers, cloth, reach) is not None

    strong = [(p, c) for p, c, anchor in active if anchor]
    roots = [(p, c) for p, c in strong if beside(p, c, strong, min(135., .19*size))]
    if len(roots) < 2:
        return
    for p, colour, _ in active:
        if any(p is root for root, _ in roots) or beside(p, colour, roots, min(108., .14*size)):
            yield p
            if any(p is line for line in outer):
                tip = _far_tip(rgb, gray, cloth, p, colour)
                if tip is not None:
                    yield tip


def cloth_evidence(rgb, path, *, across=False):
    """Where do both sides have the same, distinct garment colour?

    A dark saturated textile can look like a lock, especially under a
    specular hair. Require both banks to retain their hue and the ridge
    to rise above both, over a sustained part of a verified narrow arc.
    """
    q = path.points
    if len(q) < (20 if across else 36) or path.radius > 2.92:
        return
    n = stray_lines.normals(q, 2.9)
    strip = stray_lines.sample(rgb, q, n, [-5., -4., -3., 0., 3., 4., 5.])*255.
    sides = np.stack((np.median(strip[:, :3], axis=1), np.median(strip[:, 4:], axis=1)), axis=1)
    base = np.median(sides.min(1), axis=0)
    if np.ptp(base) < 16.:
        return
    axis = base-base.mean()
    amp = np.linalg.norm(axis)
    axis /= amp
    tint = sides-sides.mean(axis=2, keepdims=True)
    level = tint @ axis
    shift = np.linalg.norm(tint-level[..., None]*axis, axis=2)
    hue = (level.min(1) > max(6., .45*amp)) & (shift.max(1) < .57*amp)
    left, right = sides.mean(2).T
    peak = strip[:, 3].mean(1)-.5*(left+right)
    contrast = np.median(peak)
    if contrast < 22.:
        return
    steady = hue & (peak > .35*contrast) & (abs(left-right) < .66*contrast)
    if steady.mean() >= (.90 if across else .68):
        support = cv2.blur(np.float32(steady)[:, None], (1, 15), borderType=cv2.BORDER_REPLICATE)
        return support.ravel()


def paired(rgb, gray, cloth, distance, size):
    """Yield each supported line once and indicate two-scale confirmation."""
    zone = cloth & (distance < INNER_LIMIT) & (cv2.blur(gray, (17, 17)) < 135.)
    if not zone.any():
        return
    group, narrow = [], []
    for i, (xy, _, _) in enumerate(stray_lines.measured_traces(gray, zone, 14., fine_sign=-1)):
        if i >= 1200:
            return
        if not 16 <= len(xy) <= min(300., .49*size):
            continue
        line = stray_textile.compact(gray, xy, -1, paired=True)
        if line is None or line.contrast < 8.:
            continue
        found = _profile(rgb, gray, zone, distance, size, line)
        if found is not None:
            group.append(found)
        needle = _needle(rgb, gray, zone, distance, size, line)
        if needle is not None:
            narrow.append(needle)
    confirmed = tuple(_needles(rgb, gray, cloth, distance, zone, size, narrow))
    for line in confirmed:
        yield line, True
    roots = [line for line, anchor, _ in group if anchor]
    if not 2 <= len(roots) <= 28 or len(group) > 96:
        return
    # Only a pair of distinct curves with an unobstructed crossing or
    # similar tangents can witness neighbours. Never draw the connection.
    reach = min(110., .14*size)
    roots = [p for p in roots if _neighbours(p, [q for q in roots if q is not p],
                                             cloth, reach) is not None]
    if len(roots) < 2:
        return
    mask = np.zeros_like(gray, np.uint8)
    for line in roots:
        cv2.polylines(mask, [np.rint(line.points).astype(np.int32)], False, 1)
    nearest = _distance(mask > 0, 1.)
    for line, anchor, short in group:
        if any(p is line for p in confirmed):
            continue
        if any(line is root for root in roots):
            yield line, False
            continue
        y, x = np.rint(line.points).astype(int).T[::-1]
        if nearest[y, x].min() > min(.16*size, 145.):
            continue
        if anchor or short or line.signal > 5.:
            peers = [p for p, _, _ in group if p is not line]
        else:
            peers = roots
        if _neighbours(line, peers, cloth, min(22., .044*size)) is not None:
            yield line, False


def extend(line, rgb, gray, cloth, distance, permitted, size):
    """Trace an exposed tip a short way back toward its mixed root.

    A far bank may encounter a parallel tip. Instead of relying on that
    bank, require a narrow peak with two distinct RGB flanks at close range.
    """
    if (len(line.points) > .11*size or line.signal < 6. or line.contrast < 12.
            or stray_textile._embellished(rgb, line.points)):
        return
    x, y = np.rint(line.points[[0, -1]]).astype(int).T
    near = distance[y, x]
    if near.min() > .012:
        return
    direction = 1 if near[-1] <= near[0] else -1
    seed = line.points[::direction]
    length = min(24, round(.029*size), round(1.25*len(seed)))
    step = stray_follow.continuation(seed, gray, permitted, line.sign, line.sigma,
                                     line.contrast, line.grain, length)
    if step is None:
        return
    tail, reliable = step
    if len(tail) < 8 or reliable.mean() < .80:
        return
    points = stray_lines._smooth(np.concatenate((seed, tail)), 1.)
    normal = stray_lines.normals(points, 2.4)
    p, n = points[len(seed):], normal[len(seed):]
    x, y = np.rint(p).astype(int).T
    if (cloth[y, x].all() or not permitted[y, x].all()
            or np.linalg.norm(n-normal[len(seed)-5], axis=1).max() > .39
            or np.linalg.norm(normal[6:]-normal[:-6], axis=1).max() > .43):
        return
    if not _narrow(rgb, gray, p, n, line.contrast):
        return
    return replace(line, points=points, normal=normal,
                   reliable=np.concatenate((line.reliable[::direction], reliable)))


def _narrow(rgb, gray, q, normal, contrast):
    strip = stray_lines.sample(rgb, q, normal, [-3.2, 0., 3.2])*255.
    peaks = strip[:, 1:2]-strip[:, [0, 2]]
    level = np.median(peaks.mean(1), axis=0)
    high = level.mean()
    if (high < max(8., .48*contrast) or high > 1.75*contrast or np.ptp(level) > .37*high
            or np.median(peaks.min(1), axis=0).min() < .43*high
            or (peaks.min((1, 2)) > 3.).mean() < .72):
        return False
    a, l, mid, r, b = stray_lines.sample(gray, q, normal, [-3., -1., 0., 1., 3.]).T
    return (np.median(mid-.5*(l+r)) > .13*high
            and np.median(abs(a-b)) < .62*np.median(mid-.5*(a+b)))


def locks(rgb):
    """Find broad coloured wisps of a curl underneath a bright fine line.

    A brown lock can be as dark as a blue jacket. Integrate along several
    orientations in the chromatic plane, suppressing peaks that can be
    explained by a bright hair. Require spatially coherent support.
    """
    height, width = rgb.shape[:2]
    # Integrate over roughly 39 by 3 pixels on the source grid.
    size = (round(width/3), round(height/3))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)*255.
    r, g, b = cv2.split(small)
    colour = cv2.merge((.707*(r-b), .408*(r+b-2*g), cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)))
    response = np.zeros((size[1], size[0]), np.float32)
    for theta in np.arange(10)*np.pi/10:
        x, y = np.cos(theta), np.sin(theta)
        u, v = round(6*x), round(6*y)
        kernel = np.zeros((13, 13), np.float32)
        cv2.line(kernel, (6-u, 6-v), (6+u, 6+v), 1.)
        avg = cv2.filter2D(colour, -1, kernel/kernel.sum())
        # A true peak returns towards the same base colour on both sides.
        dx, dy = round(-4.8*y), round(4.8*x)
        banks = cv2.copyMakeBorder(avg, 5, 5, 5, 5, cv2.BORDER_REPLICATE)
        a = avg-banks[5+dy:5+dy+size[1], 5+dx:5+dx+size[0]]
        b = avg-banks[5-dy:5-dy+size[1], 5-dx:5-dx+size[0]]
        power = np.sqrt(np.maximum(0., a[..., 0]*b[..., 0]+a[..., 1]*b[..., 1]))
        light = .5*(a[..., 2]+b[..., 2])
        np.maximum(response, power-np.maximum(light-2., 0.), out=response)
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(np.uint8(response > 7.5))
    if count < 2:
        return
    keep = sizes[:, cv2.CC_STAT_AREA] >= 9
    keep[0] = False
    if keep.any():
        dist = _distance(keep[labels], 1./3.)
        return cv2.resize(dist, (width, height))
