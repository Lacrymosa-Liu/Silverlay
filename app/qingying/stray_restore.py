"""Local, bounded reconstruction for thin flyaway masks on display RGB.

Look for material that continues across the gap. The visible donor band is
provided by the caller. Selected, transparent and protected pixels do not
participate in matching, even for a selection that reaches a tile boundary.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _paired(rgb, selected, donors, radius):
    """Interpolate between compatible banks along local isophotes.

    March out from a selected pixel along both halves of 16 lines. A ray
    stops at the first visible donor or a veto. A second sample measures
    how well the local gradient continues across the missing interval.
    """
    h, w = selected.shape
    steps = max(4, min(30, math.ceil(radius*2.8+4)))
    stride = w+2*steps
    # 0 = inside stroke, 1 = usable donor, 2 = stop without a donor.
    field = np.full((h+2*steps, stride), 2, np.uint8)
    field[steps:steps+h, steps:steps+w] = np.where(selected, 0, np.where(donors, 1, 2))
    field = field.ravel()
    theta = np.arange(16)[:, None]*(np.pi/16)
    c, s = np.cos(theta), np.sin(theta)
    t = np.arange(1, steps+1)/np.maximum(abs(c), abs(s))
    dx, dy = np.rint(t*c).astype(np.int32), np.rint(t*s).astype(np.int32)
    jump = dy*stride+dx
    delta = dy*w+dx
    distance = np.hypot(dx.astype(np.float32), dy.astype(np.float32))
    target = np.flatnonzero(selected)
    flat = rgb.reshape(-1, 3)
    y, x = np.divmod(target, w)
    center = ((y+steps)*stride+x+steps).astype(np.int32)
    restored = np.empty((len(y), 3), np.float32)
    supported = np.empty(len(y), bool)
    directions = np.arange(len(theta))[None, :]

    for start in range(0, len(y), 4096):
        part = slice(start, start+4096)
        p = center[part, None]
        ids = target[part, None].astype(np.int32)

        def flank(side):
            path = field[p[:, :, None]+jump*side]
            first = (path != 0).argmax(axis=2)
            ok = field[p+jump[directions, first]*side] == 1
            index = ids+delta[directions, first]*side
            value = flat[np.where(ok, index, ids)]
            d = distance[directions, first]
            second = np.minimum(first+1, steps-1)
            far = np.minimum(first+2, steps-1)
            available = (ok & (far > first) &
                         (field[p+jump[directions, second]*side] == 1) &
                         (field[p+jump[directions, far]*side] == 1))
            index = ids+delta[directions, far]*side
            extra = flat[np.where(available, index, ids)]
            length = np.maximum(.3, distance[directions, far]-d)
            return value, d, ok, (extra-value)/length[..., None], available

        a, da, left, ga, va = flank(-1)
        b, db, right, gb, vb = flank(1)
        width = da+db
        gradient = (b-a)/width[..., None]
        slope_a = np.mean(abs(ga+gradient), axis=2)*255.
        slope_b = np.mean(abs(gb-gradient), axis=2)*255.
        slope = np.where(va, slope_a, 11.) + np.where(vb, slope_b, 11.)
        mismatch = np.mean(abs(b-a), axis=2)*255.
        cost = .35*mismatch + 1.05*slope + .54*width
        good = left & right
        cost[~good] = np.inf
        best = cost.min(1, keepdims=True)
        best = np.where(np.isfinite(best), best, 0.)
        # In strong grain, similarly implausible directions should share a
        # vote. A single accidental match otherwise creates isolated specks.
        temperature = 2.2 + .22*np.clip(best-12., 0., 22.)
        weights = np.exp((best-cost)/temperature)
        prediction = a+gradient*da[..., None]
        restored[part] = (prediction*weights[..., None]).sum(1)/np.maximum(1., weights.sum(1, keepdims=True))
        supported[part] = good.any(1)

    return restored, supported


def _texture(rgb, selected, donors, radius, reach, estimate):
    """Vote for a local translation only when the visible pattern repeats.

    Opposite banks can have the same tone but the wrong phase on a weave.
    Compare overlapping known patches, discount a small exposure shift and
    require the match to explain most of the variation in the original ring.
    """
    h, w = selected.shape
    size = 2*round(1.9*radius+3)+1
    y, x = np.nonzero(selected)

    def sums(array):
        return cv2.boxFilter(array, -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)*255.
    gray[~donors] = 0.
    stats = sums(np.dstack((donors, gray, gray*gray)))[y, x]
    density = np.maximum(stats[:, 0], 1.)
    std = np.sqrt(np.maximum(0., stats[:, 2]/density-(stats[:, 1]/density)**2))
    if np.count_nonzero(std > 6.) < max(12, .08*len(y)):
        return
    best = np.full(len(y), np.inf, np.float32)
    total = np.zeros_like(best)
    prediction = np.zeros_like(estimate)
    offsets = {(round(math.cos(a)*r), round(math.sin(a)*r))
               for a in np.arange(24)*np.pi/12
               for r in (max(2, radius*.78), radius*1.52, radius*2.4, radius+reach)}
    for dx, dy in sorted(offsets):
        xa, xb = max(0, -dx), min(w, w-dx)
        ya, yb = max(0, -dy), min(h, h-dy)
        rows = np.flatnonzero((x >= xa) & (x < xb) & (y >= ya) & (y < yb) & (std > 4.))
        rows = rows[donors[y[rows]+dy, x[rows]+dx]]
        if not len(rows):
            continue
        region = np.s_[ya:yb, xa:xb]
        source = np.s_[ya+dy:yb+dy, xa+dx:xb+dx]
        overlap = donors[region] & donors[source]
        error = (gray[region]-gray[source])*overlap
        costs = sums(np.dstack((overlap, error, error*error)))
        n, diff, square = costs[y[rows]-ya, x[rows]-xa].T
        support = n/density[rows]
        n = np.maximum(n, 1.)
        bias = diff/n
        loss = np.sqrt(np.maximum(0., square/n-.84*bias*bias))
        loss += .055*math.hypot(dx, dy) + .30/np.maximum(.02, support)
        good = (n > max(6., size*.46)) & (support > .095)
        value = rgb[y[rows]+dy, x[rows]+dx] + (.72/255.)*bias[:, None]
        use = np.flatnonzero(good)
        ids = rows[use]
        low = np.minimum(best[ids], loss[use])
        prior = np.exp((low-best[ids])/.85)
        weight = np.exp((low-loss[use])/.85)
        prediction[ids] = prediction[ids]*prior[:, None]+value[use]*weight[:, None]
        total[ids] = total[ids]*prior+weight
        best[ids] = low

    trust = np.clip((std-4.)/8., 0., 1.) * np.clip((.66-best/(std+1.))/.44, 0., 1.)
    repeated = prediction/np.maximum(1., total[:, None])
    estimate += (repeated-estimate)*trust[:, None]
    return trust


def _detail(rgb, selected, donors, radius, reach, estimate, repeated):
    """Carry a nearby high-frequency residual without borrowing an edge."""
    h, w = selected.shape
    safe = cv2.erode(donors.astype(np.uint8), np.ones((3, 3), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if not safe.any():
        return
    y, x = np.nonzero(selected)
    base = cv2.GaussianBlur(rgb, (3, 3), .77)
    texture = np.zeros_like(estimate)
    cost = np.full(len(x), 14., np.float32)
    shift = max(3., radius+reach*.47)
    for order, angle in enumerate(np.arange(12)*np.pi/6):
        u = np.clip(x+round(shift*math.cos(angle)), 0, w-1)
        v = np.clip(y+round(shift*math.sin(angle)), 0, h-1)
        ids = np.flatnonzero(safe[v, u])
        if not len(ids):
            continue
        pos = v[ids], u[ids]
        level = base[pos]
        detail = rgb[pos]-level
        # Prefer a consistent offset over a different match for each pore.
        penalty = np.max(abs(estimate[ids]-level), axis=1)*255. + order*.77
        use = (penalty < cost[ids]) & (np.max(abs(detail), axis=1) < .045)
        texture[ids[use]] = detail[use]
        cost[ids[use]] = penalty[use]
    if repeated is not None:
        texture *= 1.-repeated[:, None]
    estimate += .62*texture


def estimate(rgb, selected, donors, radius, reach):
    """Return values and support for selected pixels in row-major order.

    The caller keeps the original or its existing fallback for unsupported
    pixels. Dense or very large regions do not trigger unbounded patch search.
    """
    donors = donors & ~selected
    values, supported = _paired(rgb, selected, donors, radius)
    repeated = None
    if radius >= 1.5 and selected.size <= 150_000 and 40 < len(values) <= 16000:
        repeated = _texture(rgb, selected, donors, radius, reach, values)
    if radius >= 1.5:
        _detail(rgb, selected, donors, radius, reach, values, repeated)
    return np.clip(values, 0., 1.), supported


def paint(rgb, allowed, dark, bright, radius, strength):
    """Return row-major sparse corrections for a tile, including its halo.

    Ink is the actual projected footprint, never a semantic selection. An
    overlapping arc of either polarity is unknown to all the other arcs.
    """
    ink = np.maximum(dark, bright)
    selected = (ink > .015) & allowed
    if not selected.any():
        return
    reach = int(np.clip(math.ceil(1.8*radius), 3, 12))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach+1,)*2)
    donors = allowed & (cv2.dilate(selected.astype(np.uint8), disk) > 0) & ~selected
    values, supported = estimate(rgb, selected, donors, radius, reach)
    y, x = np.nonzero(selected)
    # Preserve unrelated strong opposite-polarity edges. Allow a small
    # photographic halo on either side of the true peak to be reconstructed.
    delta = values-rgb[y, x]
    sign = np.where(dark[y, x] >= bright[y, x], 1., -1.).astype(np.float32)
    change = sign*(delta @ np.float32([.299, .587, .114]))
    tolerance = .18
    if (change < -.107).any():
        # Strong in-camera sharpening can leave a broken row of dark dots
        # beside a bright filament (or the inverse). Admit a stronger
        # undershoot only within two pixels of a much taller supported
        # peak, in the same signed footprint. Do not open up the mask.
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        peak = np.zeros_like(ink)
        peak[y, x] = np.maximum(0., change)*ink[y, x]*supported
        a = cv2.dilate(peak*(dark >= bright), disk)
        b = cv2.dilate(peak*(bright > dark), disk)
        near = np.where(sign > 0., a[y, x], b[y, x])
        tolerance = np.clip(.073+.64*near, .18, .28)
    t = np.clip((change+tolerance)/.073, 0., 1.)
    weight = ink[y, x]*(t*t*(3.-2.*t))*(strength*.01)
    use = supported & (weight > 0.)
    if use.any():
        return x[use], y[use], delta[use]*weight[use, None]
