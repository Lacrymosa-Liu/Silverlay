"""Trace isolated subpixel curves on an ungraded luminance plane.

The ridge polarity is +1 for dark and -1 for bright. It is preserved from
the first response through linking. A trace is only evidence, never permission
to edit a pixel. Callers provide the semantic domain and vet the full profile.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def _directions():
    # A short oriented average integrates a faint line along its tangent
    # without mixing the two banks of the line. Bilinear weights sum to one.
    for angle in np.arange(12) * np.pi / 12:
        c, s = math.cos(angle), math.sin(angle)
        u, v = 4 + np.arange(-4, 5) * c, 4 + np.arange(-4, 5) * s
        x, y = np.floor(u).astype(int), np.floor(v).astype(int)
        fx, fy = u - x, v - y
        kernel = np.zeros((10, 10), np.float32)
        for i, wx in enumerate((1 - fx, fx)):
            for j, wy in enumerate((1 - fy, fy)):
                np.add.at(kernel, (y + j, x + i), wx * wy / 9)
        yield kernel[:9, :9].copy(), -s, c


_DIRECTIONS = tuple(_directions())
_PEAK_BATCH = 65_536
_MAX_PEAKS = 200_000


def _peaks(gray, domain, fine_sign=None):
    """One signed response per normal, located by a local parabolic fit.

    A secondary pass near a known strand can use tight banks without the
    initial isotropic blur. Only a true peak with the witnessed polarity
    can then win the orientation, even beside a stronger sloping edge.
    """
    y, x = np.nonzero(domain[6:-6, 6:-6])
    if not len(x):
        return
    # The widest dependency is the noise estimator (3 + 9 pixels).
    # Keep that halo for each bank, then restore full-frame coordinates
    # before linking. Sparse face/edge searches avoid twelve full convolutions.
    x, y = x.astype(np.int32) + 6, y.astype(np.int32) + 6
    left_px = max(0, int(x.min()) - 12)
    top_px = max(0, int(y.min()) - 12)
    gray = gray[top_px:int(y.max()) + 13, left_px:int(x.max()) + 13]
    x -= left_px
    y -= top_px
    width = gray.shape[1]
    sites = y * width + x
    fine = fine_sign is not None
    base = gray if fine else cv2.GaussianBlur(gray, (5, 5), .56)
    bank = 2.25 if fine else 3.2
    noise = cv2.blur(abs(gray - cv2.GaussianBlur(gray, (7, 7), 1.15)), (19, 19))
    best = np.maximum(2., noise[y, x] * 1.83 + .42)
    from . import stray_gpu
    selected = stray_gpu.select(base, sites, best, _DIRECTIONS, bank, fine_sign, _MAX_PEAKS)
    if selected is not None:
        if not selected:
            return
        use, nx, ny, z, sign = selected
        x, y = x[use] + left_px, y[use] + top_px
        return x, y, x.astype(np.float32)+nx*z, y.astype(np.float32)+ny*z, nx, ny, sign
    strength = np.zeros(len(sites), np.float32)
    nx, ny, offset = (np.zeros_like(strength) for _ in range(3))
    # The six-pixel domain inset covers every rounded bank shift (<= 3
    # per axis). Shift views of the filtered image instead of allocating
    # two new full-length index arrays for each orientation.
    margin = 3 * (width + 1)
    samples = (sites - margin).astype(np.intp)
    filtered = np.empty_like(base, order='C')
    for kernel, u, v in _DIRECTIONS:
        avg = cv2.filter2D(base, -1, kernel, dst=filtered).ravel()
        d = round(bank*u) + width*round(bank*v)
        j, k = round(u), round(v)
        step = j + width*k
        # Only the independent site comparisons are batched. Filtering and
        # duplicate suppression still see the whole domain, including seams.
        for start in range(0, len(sites), _PEAK_BATCH):
            block = slice(start, start + _PEAK_BATCH)
            index = samples[block]
            left, right = avg[margin-d:][index], avg[margin+d:][index]
            center = avg[margin:][index]
            contrast = .5*(left+right) - center
            score = (fine_sign*contrast if fine else abs(contrast)) - .25*abs(left-right)
            idx = np.flatnonzero(score > best[block])
            if not len(idx):
                continue
            if not fine:
                best[start+idx] = score[idx]
            p = sites[block][idx]
            sign = np.sign(contrast[idx])
            lo = (avg[p-step] - center[idx])*sign
            hi = (avg[p+step] - center[idx])*sign
            peak = (lo >= 0.) & (hi > 0.)
            chosen = idx[peak]
            target = start + chosen
            if fine:
                best[target] = score[chosen]
            nx[target], ny[target] = u, v
            offset[target] = .5*(lo[peak]-hi[peak])/(lo[peak]+hi[peak])*(j*u+k*v)
            strength[target] = score[chosen]*sign[peak]

    # A nearby orientation may just graze a stronger ridge. Suppress that
    # duplicate before building links, including along diagonals.
    plane = np.zeros(gray.size, np.float32)
    plane[sites] = strength
    candidates = np.flatnonzero(abs(strength) > .77*best)
    step = np.where(abs(nx[candidates]) >= abs(ny[candidates]), 1, width)
    p = sites[candidates]
    sign = np.sign(strength)
    magnitude = abs(strength[candidates])
    polarity = sign[candidates]
    use = candidates[(plane[p-step]*polarity < magnitude) &
                     (plane[p+step]*polarity <= magnitude)]
    # Dense repeating fields are ambiguous. Bound the graph's working set.
    if not 1 < len(use) <= _MAX_PEAKS:
        return
    x, y, nx, ny, z = x[use], y[use], nx[use], ny[use], offset[use]
    x += left_px
    y += top_px
    return x, y, x.astype(np.float32)+nx*z, y.astype(np.float32)+ny*z, nx, ny, sign[use]


def _pair(links, a, b, cost):
    """Keep reciprocal best matches only. Each end may have one neighbour."""
    best = np.full(len(links), np.inf, np.float32)
    np.minimum.at(best, a, cost)
    np.minimum.at(best, b, cost)
    keep = (cost <= best[a]) & (cost <= best[b])
    a, b = a[keep], b[keep]
    links[a], links[b] = b, a
    # Break exact ties symmetrically, including along a flat-topped stripe.
    paired = np.flatnonzero(links >= 0)
    links[paired[links[links[paired]] != paired]] = -1


def _links(peaks, shape):
    """Two oriented ends per point. Never flood-fill across a junction."""
    px, py, x, y, nx, ny, sign = peaks
    index = np.full(shape, -1, np.int32)
    index[py, px] = np.arange(len(x))
    edges = []
    for j, i in ((0, 1), (1, 0), (1, 1), (1, -1), (2, -1), (2, 1),
                 (1, 2), (1, -2), (0, 2), (2, 0)):
        near = index[py+j, px+i]
        a = np.flatnonzero(near >= 0).astype(np.int32)
        b = near[a]
        dx, dy = x[b]-x[a], y[b]-y[a]
        d = np.hypot(dx, dy)
        va, vb = nx[a]*dy-ny[a]*dx, nx[b]*dy-ny[b]*dx
        la, lb = abs(nx[a]*dx+ny[a]*dy), abs(nx[b]*dx+ny[b]*dy)
        aligned = abs(nx[a]*nx[b]+ny[a]*ny[b])
        cost = (la+lb)*.58 + 1.15*(1.-aligned) + d*.31
        good = ((sign[a] == sign[b]) & (aligned > .70) & (d > .3) &
                (np.maximum(la, lb) < .7*d+.15) & (cost < 1.47))
        edges.append(((2*a+(va > 0))[good], (2*b+(vb < 0))[good], cost[good]))
    links = np.full(2*len(x), -1, np.int32)
    a, b, cost = (np.concatenate(z) for z in zip(*edges))
    for _ in range(2):
        free = (links[a] < 0) & (links[b] < 0)
        _pair(links, a[free], b[free], cost[free])
    return links


def _chains(links):
    # Following one link enters its neighbour at one end and leaves it at the
    # opposite end (^ 1). Double the stride to find both ends and point order
    # in logarithmic passes. Closed loops have no free ends and are discarded.
    end = np.arange(len(links), dtype=np.int32)
    active = links >= 0
    end[active] = links[active] ^ 1
    distance = active.astype(np.int32)
    for _ in range(14):
        distance += distance[end]
        longer = end[end]
        if np.array_equal(longer, end):
            break
        end = longer
    first, last = end[::2], end[1::2]
    length = distance[::2]+distance[1::2]+1
    keep = np.flatnonzero((length >= 8) & (length < 16384) &
                          (links[first] < 0) & (links[last] < 0))
    if not len(keep):
        return []
    label = np.maximum(first, last)
    rank = np.where(first > last, distance[::2], distance[1::2])
    order = keep[np.lexsort((rank[keep], label[keep]))]
    return np.split(order, np.flatnonzero(np.diff(label[order]))+1)


def _neighbours(x, y, step, width):
    """Compare only ends in the same or adjacent grid cells."""
    pitch = math.ceil(width / step)+2
    cells = (x//step).astype(np.int32)+pitch*(y//step).astype(np.int32)
    order = np.argsort(cells)
    keys = cells[order]
    target = (cells[:, None]+np.int32([0, 1, pitch-1, pitch, pitch+1])).ravel()
    start = np.searchsorted(keys, target, 'left')
    counts = np.searchsorted(keys, target, 'right')-start
    counts[counts > 44] = 0
    hit = np.repeat(np.arange(len(counts)), counts)
    offset = np.arange(len(hit))-(np.cumsum(counts)-counts)[hit]
    left, right = hit//5, order[start[hit]+offset]
    unique = (left//2 != right//2) & ((left < right) | (hit % 5 != 0))
    return left[unique], right[unique]


def _join(lines, gray, domain, max_gap):
    if len(lines) < 2:
        return lines
    # Project short tangents out from the tips. Curves may meet across a
    # crossing, but the two tips must face one another on the same path.
    tips = np.array([q[[0, -1]] for q in lines]).reshape(-1, 3)
    inner = np.array([q[[min(len(q)-1, 9), max(-len(q), -10)]] for q in lines]).reshape(-1, 3)
    x, y, sign = tips.T
    tx, ty = x-inner[:, 0], y-inner[:, 1]
    size = np.maximum(.001, np.hypot(tx, ty))
    tx, ty = tx/size, ty/size
    length = np.repeat([len(q) for q in lines], 2)
    a, b = _neighbours(x, y, max_gap, gray.shape[1])
    dx, dy = x[b]-x[a], y[b]-y[a]
    d = np.hypot(dx, dy)
    va, vb = tx[a]*dx+ty[a]*dy, -(tx[b]*dx+ty[b]*dy)
    la, lb = tx[a]*dy-ty[a]*dx, -(tx[b]*dy-ty[b]*dx)
    aligned = -(tx[a]*tx[b]+ty[a]*ty[b])
    lateral, turn = abs(la+lb)*.5, abs(la-lb)*.5
    good = ((sign[a] == sign[b]) & (aligned > .78) & (d <= max_gap) &
            (np.minimum(va, vb) > .80*d-.9) & (lateral < 1.18+.073*d) &
            (turn < 1.9+.25*d) & (d < .42*np.maximum(length[a], length[b])+3.))
    cost = lateral + 1.75*(1.-aligned) + d*.168 + turn*.162
    a, b, cost, d = (v[good] for v in (a, b, cost, d))
    # Highly repetitive arrangements can exhaust the signed-short remap
    # grid. Leave these as separate paths, with no speculative bridges.
    if not len(a) or len(a) >= 32767:
        return lines
    # A short interruption can be another hair. Across a longer gap require
    # renewed support in the *same* polarity. A veto always breaks the run.
    u = np.linspace(0., 1., max_gap+1, dtype=np.float32)[1:-1]
    x0 = x[a, None]*(1.-u) + x[b, None]*u
    y0 = y[a, None]*(1.-u) + y[b, None]*u
    valid = np.all(domain[np.rint(y0).astype(int), np.rint(x0).astype(int)], axis=1)
    nx, ny = (ty[b]-ty[a])*1.7, (tx[a]-tx[b])*1.7

    def sample(off):
        return _read(gray, x0+nx[:, None]*off, y0+ny[:, None]*off)

    support = sign[a, None]*(.5*(sample(1.)+sample(-1.))-sample(0.))
    valid &= (d < 6.5) | ((support.mean(1) > 1.15) & ((support > 1.).mean(1) > .39))
    links = np.full(len(x), -1, np.int32)
    _pair(links, a[valid], b[valid], cost[valid])
    merged = []
    seen = set()
    for j in np.flatnonzero(links < 0):
        if j//2 in seen:
            continue
        parts = []
        while j >= 0 and j//2 not in seen:
            line = lines[j//2]
            parts.append(line[::-1] if j % 2 else line)
            seen.add(j//2)
            j = links[j ^ 1]
        merged.append(parts[0] if len(parts) == 1 else np.concatenate(parts))
    return merged


def trace(gray, domain, min_length):
    """Yield ordered (xy, polarity) in a bounded frame, in 0..255 luma."""
    for xy, sign, _ in measured_traces(gray, domain, min_length):
        yield xy, sign


def measured_traces(gray, domain, min_length, *, fine_sign=None, bends=False, fragments=False):
    """Report the largest qualifying length for independent downstream gates.

    A resampled path may contain interpolated gaps. Its length alone cannot
    qualify it for the longer-curve test. Preserve both original sample
    count and chord constraints when sharing a graph between two searches.
    In the paired body search a hook may double back toward its start.
    A chord between two interior points may then supply the span instead.
    Fragments use direct reciprocal links only. A brief sparse fragment
    must be independently verified at a second scale by the caller.
    """
    if min(gray.shape) <= 12:
        return
    if fine_sign is not None and fine_sign not in (-1., 1.):
        raise ValueError("Expected a dark or bright witness")
    peaks = _peaks(gray, domain, fine_sign)
    if peaks is None:
        return
    points = np.column_stack((peaks[2], peaks[3], peaks[6]))
    groups = [points[g] for g in _chains(_links(peaks, gray.shape))]
    if not fragments:
        groups = _join(groups, gray, domain, 22)
    for line in groups:
        if len(line) < .6*min_length:
            continue
        chord = np.linalg.norm(line[-1, :2]-line[0, :2])
        if bends and .30*len(line) <= chord < .63*max(min_length, len(line)):
            chord = max(chord, np.ptp(line[:, :2], axis=0).max())
        if chord < .63*max(min_length, len(line)):
            continue
        # Even a one-pixel protected gap between adjacent sites must not be
        # treated as permission to continue. Validate the resampled path.
        q = line[:, :2]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if distance[-1] < min_length or len(line) < (.60 if fragments else .64)*distance[-1]:
            continue
        along = np.arange(0., distance[-1]+.001)
        xy = np.column_stack([np.interp(along, distance, axis) for axis in q.T]).astype(np.float32)
        y, x = np.rint(xy).astype(int).T[::-1]
        if domain[y, x].all():
            supported = min(len(line)/.6, float(chord)/.63, float(distance[-1]))
            yield xy, float(line[0, 2]), supported


def _smooth(vectors, sigma):
    kernel = (1, round(sigma*2.8)*2+1)
    return cv2.GaussianBlur(vectors[:, None], kernel, sigma,
                            borderType=cv2.BORDER_REPLICATE)[:, 0]


def normals(xy, sigma):
    tangent = np.gradient(xy, axis=0)
    normal = _smooth(np.column_stack((-tangent[:, 1], tangent[:, 0])), sigma)
    return normal/np.maximum(.1, np.linalg.norm(normal, axis=1, keepdims=True))


def _read(image, x, y):
    """Bilinear samples, including very wide and shallow review boxes."""
    h, w = image.shape[:2]
    if max(h, w, *x.shape) < 32767:
        return cv2.remap(image, np.ascontiguousarray(x), np.ascontiguousarray(y),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Both OpenCV's input and sampling grid have a signed-short size limit.
    x, y = np.clip(x, 0., w-1.), np.clip(y, 0., h-1.)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0+1, w-1), np.minimum(y0+1, h-1)
    tx, ty = (x-x0).astype(np.float32), (y-y0).astype(np.float32)
    if image.ndim == 3:
        tx, ty = tx[..., None], ty[..., None]
    a = image[y0, x0]*(1.-tx)+image[y0, x1]*tx
    b = image[y1, x0]*(1.-tx)+image[y1, x1]*tx
    return a*(1.-ty)+b*ty


def sample(image, points, normal, offsets):
    """Rectify a narrow strip following the local normal of a curve."""
    z = np.asarray(offsets, dtype=np.float32)
    coords = points[:, None, :] + normal[:, None, :]*z[None, :, None]
    if max(*image.shape[:2], *coords.shape[:2]) < 32767:
        return cv2.remap(image, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _read(image, coords[..., 0], coords[..., 1])


@dataclass(frozen=True)
class Profile:
    points: np.ndarray
    normal: np.ndarray
    sign: float
    contrast: float
    sigma: float
    signal: float
    grain: float
    variation: float
    skew: float
    halo: float
    reliable: np.ndarray


def profile(gray, xy, sign):
    """Require a persistent, isolated, narrow peak with two quiet flanks.

    A bright filament often has two apparent dark ridges on its sides (or the
    reverse). Test the signed response at multiple distances and compare with
    the texture *outside* the ridge. One-sided contrast must never suffice.
    """
    if len(xy) < 20:
        return
    normal = normals(xy, 4.)
    turn = np.linalg.norm(normal[8:] - normal[:-8], axis=1)
    # Tangents at the ends are one-sided. They can rotate quickly at a
    # taper, unlike an abrupt turn in the middle of a proposed path.
    if turn[5:-5].max() > .54 or np.mean(turn > .24) > .16:
        return
    q = _smooth(xy, 1.5)
    strip = sample(gray, q, normal, [-12, -9, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 9, 12])
    left, right = strip[:, 6::-1], strip[:, 8:]
    excess = sign*(.5*(left+right)-strip[:, 7:8])
    p1, p2, p3, p4, p6 = np.median(excess[:, :5], axis=0)
    power = max(p3, p4)
    if power < 3.6 or p1 < .10*power or p2 < .40*power or p6 > 1.30*power:
        return
    slope = abs(left-right)
    clear = ((excess[:, 3] > .23*power) & (excess[:, 3]-.35*slope[:, 3] > 1.))
    far = (excess[:, 4] > 1.1) & (slope[:, 4] < max(9., 1.37*power))
    if (clear.mean() < .80 or far.mean() < .78 or
            np.mean(excess[:, 3] < .37*power) > .21):
        return
    banks = np.stack((left[:, 3:], right[:, 3:]), axis=2)
    variation = np.median(abs(banks-banks.mean(axis=1, keepdims=True)))
    grain = np.median(abs(np.diff(banks, axis=0)))
    signal = np.median(np.minimum(excess[:, 3], excess[:, 4])) / max(1., grain+variation)
    if signal < 1.95:
        return
    sigma = math.sqrt(-.5/math.log(1.-min(.82, p1/power)))
    # A sharpening undershoot outside a narrow peak has opposite polarity.
    # Measure it explicitly so a repaired bright strand leaves no dark rails.
    halo = float(np.clip((max(p2, p3)-p6)/max(3., .12*power), 0., 1.))
    return Profile(q, normal, sign, power, sigma, signal, grain, variation,
                   np.median(slope[:, 3]), halo, clear & far)


def profiles(gray, xy, sign):
    """Keep a supported portion of a line entering a lock or an occlusion.

    A complete trace is preferred. If its two-sided profile fails, remove
    the buried ends and split at long interruptions. Recheck every remaining
    run against the same profile test before offering it to a caller.
    """
    whole = profile(gray, xy, sign)
    if whole is not None:
        yield whole
        return
    if len(xy) < 33:
        return
    normal = normals(xy, 4.)
    turn = np.linalg.norm(normal[8:] - normal[:-8], axis=1)
    strip = sample(gray, xy, normal, [-6, -4, -2, 0, 2, 4, 6])
    left, right = strip[:, 2::-1], strip[:, 4:]
    p2, p4, p6 = (sign*(.5*(left+right)-strip[:, 3:4])).T
    both = p4-.35*abs(left[:, 1]-right[:, 1])
    keep = ((p4 > 2.5) & (both > 1.) & (p2 > .33*p4) &
            (p6 < 1.64*p4) & (p6 > .22*p4))
    keep[4:-4] &= turn < .32
    count = cv2.blur(keep.astype(np.float32)[:, None], (1, 11), borderType=cv2.BORDER_REPLICATE)
    hit = np.flatnonzero(count > .56)
    if len(hit) < 19:
        return
    for run in np.split(hit, np.flatnonzero(np.diff(hit) > 11)+1):
        if len(run) >= 19:
            valid = profile(gray, xy[run[0]:run[-1]+1], sign)
            if valid is not None:
                yield valid
