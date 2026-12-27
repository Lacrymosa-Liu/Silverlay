"""Remove isolated flyaways against a background, before any geometry.

Only the untouched photograph determines the edit. Each accepted pixel owns
two donor coordinates and a weight, not output colours. Both samples come
from the current render at its actual resolution. The cached instructions
therefore contain neither a previous grade nor a retained Document.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

import cv2
import numpy as np

from . import model_runtime, segmentation
from .hairline_auto import _frame
from .portrait import _OVAL

_EDGE = 2560
_MAX_CACHE = 32 * 1024**2
_cache = OrderedDict()
_pending = {}
_lock = threading.Lock()
# The largest index stored here is on the analysis grid, not in a panorama.
_FIELDS = np.dtype([('t', 'i4'), ('l', 'i4'), ('r', 'i4'),
                    ('a', 'f4'), ('w', 'f4'), ('score', 'f4')])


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


def _support(stack, face, neighbours, alpha):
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
    valid = (~guard & region & (stack[..., 0] > 49) & (hair < 198) &
             (distance <= max(15., width*.44)) & (margin < max(2., .014*width)))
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


def _peaks(gray, domain):
    """Principal curvature normal and subpixel peak on both ridge polarities."""
    g = cv2.GaussianBlur(gray, (5, 5), .79)
    xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=1)
    yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=1)
    lap = xx+yy
    permitted = cv2.erode(domain, np.ones((5, 5), np.uint8)) > 0
    permitted[:6] = permitted[-6:] = False
    permitted[:, :6] = permitted[:, -6:] = False
    sites = np.nonzero((abs(lap) > .61) & permitted)
    if not len(sites[0]):
        return None
    # An essentially solid texture field is neither evidence nor a reason
    # to allocate millions of point descriptors. Treat this level as busy.
    if len(sites[0]) > 870000:
        return None
    trace = lap[sites]
    a = xx[sites]-yy[sites]
    del xx, yy, lap
    b = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3, scale=.5)[sites]
    root = np.sqrt(a*a+b*b)
    ridge = (abs(trace)+root)*.5
    local = (ridge > 1.85*abs(abs(trace)-root)*.5) & (ridge > .71)
    if not local.any():
        return None
    y = sites[0][local].astype(np.float32)
    x = sites[1][local].astype(np.float32)
    sign = np.sign(trace[local])
    angle = .5*np.arctan2(b[local]*sign, a[local]*sign)
    nx, ny = np.cos(angle), np.sin(angle)
    c = g[y.astype(int), x.astype(int)]
    l = _sample(g, x-nx, y-ny)
    r = _sample(g, x+nx, y+ny)
    outer = .5*(l+r)-c
    peak = ((l-c)*sign > 0) & ((r-c)*sign >= 0) & (abs(outer) > .19)
    if not peak.any():
        return None
    offset = .25*(l[peak]-r[peak])/outer[peak]
    center = c[peak]+.25*offset*(r[peak]-l[peak])
    xi, yi = x[peak], y[peak]
    nx, ny = nx[peak], ny[peak]
    return (g, xi.astype(np.int32), yi.astype(np.int32), xi+offset*nx,
            yi+offset*ny, nx, ny, sign[peak], center)


def _groups(mask, ax, ay, span):
    """Join short gaps, discarding isolated points and crowded crossings."""
    mask.fill(0)
    mask[ay, ax] = 1
    density = cv2.boxFilter(mask, cv2.CV_16U, (9, 9), normalize=False)[ay, ax]
    use = (density >= 4) & (density <= 25)
    mask.fill(0)
    mask[ay[use], ax[use]] = 1
    joined = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    label = labels[ay, ax]
    length = np.maximum(stats[label, 2], stats[label, 3])
    use &= (length >= max(8, min(27, span*.023))) & (label > 0)
    cols = np.flatnonzero(use)
    order = cols[np.argsort(label[cols], kind='stable')]
    return np.split(order, np.flatnonzero(np.diff(label[order]))+1)


def _taper(points, mask):
    """Weaken the end of a trace rather than cutting through a thicker root."""
    x, y, nx, ny = points[:, :4].T
    confidence = np.ones(len(points), np.float32)
    for sign in (1, -1):
        use = points[:, 6] == sign
        if not use.any():
            continue
        mask.fill(0)
        mask[np.rint(y[use]).astype(int), np.rint(x[use]).astype(int)] = 1
        near = cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(np.float32)
        evidence = np.ones(np.count_nonzero(use), np.float32)
        for direction in (1, -1):
            vote = np.zeros_like(evidence)
            for step, weight in ((2, .19), (4, .24), (7, .31), (10, .26)):
                vote += weight*_sample(near, x[use]+direction*step*ny[use],
                                        y[use]-direction*step*nx[use])
            evidence = np.minimum(evidence, vote)
        confidence[use] = .11+.89*np.clip(evidence/.60, 0., 1.)
    edge = np.minimum.reduce((x, y, mask.shape[1]-x-1., mask.shape[0]-y-1.))
    confidence = np.maximum(confidence, np.clip((12.-edge)/5., 0., 1.))
    attenuation = np.clip((1.14-points[:, 10])/.49, 0., 1.)
    background = (points[:, 7]+points[:, 8])*.5
    polarity = np.where(points[:, 6] > 0, background, 255.-background)
    opacity = points[:, 4]/np.maximum(43., polarity)
    points[:, 10] = confidence*np.maximum(attenuation, np.clip((.143-opacity)/.05, 0., 1.))
    return points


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


def _ridges(gray, domain, distance, span, scale, checkpoint):
    peaks = _peaks(gray, domain)
    if peaks is None:
        return None
    checkpoint()
    g, xi, yi, x, y, nx, ny, sign, center = peaks

    def column(d, image=g):
        return _sample(image, x+nx*d, y+ny*d)

    left, right = column(-3.7), column(3.7)
    bg = (left+right)*.5
    height = sign*(bg-center)
    mid = (.5*(column(-1.5)+column(1.5))-center)*sign
    balance = abs(left-right)
    broad = abs(column(-5.4)-left)+abs(column(5.4)-right)
    ratio = mid/np.maximum(1., height)
    texture = cv2.boxFilter(abs(gray-g), cv2.CV_32F, (3, 3))
    noise = .5*(column(-4.6, texture)+column(4.6, texture))
    both = np.minimum(sign*(left-center), sign*(right-center))
    polarity = (bg < 136.) | (sign > 0)
    seed = ((height > np.maximum(2.2, 1.75*noise+1.2)) & (both > .61*height) &
            (ratio > .24) & (ratio < .97) & (balance < np.minimum(17., 3.+height*.50)) &
            (broad < np.minimum(24., 3.+height*.68)) & polarity)
    if not seed.any():
        return None
    loose = ((height > np.maximum(1.9, 1.27*noise+.66)) & (both > .42*height) &
             (ratio > .18) & (ratio < .98) & (balance < np.minimum(23., 4.+height*.74)) &
             (broad < np.minimum(30., 5.+height*.86)) & polarity)
    # Integrate the approximate Gaussian profile across its normal. A weak,
    # defocused strand may be several pixels wide. A solid tuft of the same
    # width has much larger integrated contrast and must stay in the image.
    sigma = 1.5/np.sqrt(-2*np.log(np.clip(1.-ratio, .02, .94)))
    opacity = height/np.maximum(43., np.where(sign > 0, bg, 255.-bg))
    limit = max(.74/scale, .00086*span)*(1.+.91*np.clip((.194-opacity)/.117, 0., 1.))
    if scale == 1:
        # A subpixel dark fibre may have high contrast after sharpening.
        limit = np.maximum(limit, .74+.43*_ramp(sigma, 1.29, 1.01))
    mass = 2.5*sigma*opacity/np.minimum(limit, 2.35/scale)
    mask = np.zeros(gray.shape, np.uint8)
    accepted, detached = [], []
    for color in (1, -1):
        loc = np.flatnonzero(loose & (mass < 1.18) & (sign == color))
        if not len(loc):
            continue
        groups = _groups(mask, xi[loc], yi[loc], span)
        checkpoint()
        for i, group in enumerate(groups):
            if i % 64 == 63:
                checkpoint()
            if len(group) < max(7, min(23, span*.020)):
                continue
            m = loc[group]
            strong = seed[m] & (mass[m] < .95)
            if strong.mean() < .33 or strong.sum() < 5 or np.percentile(mass[m], 80) > .94:
                continue
            extent = np.hypot(np.ptp(x[m]), np.ptp(y[m]))
            if extent < max(8., min(24., span*.02)) or len(m) > 2.50*extent:
                continue
            # Use the double angle: unit normals n and -n describe the same line.
            cos2 = (nx[m]**2-ny[m]**2).mean()
            sin2 = (2*nx[m]*ny[m]).mean()
            coherence = np.hypot(cos2, sin2)
            if coherence < .66 and (extent < 34 or coherence < .38):
                continue
            if coherence < .56 and np.median(height[m]) < 6.3:
                continue
            width = 2.35*np.sqrt(max(.16, np.median(sigma[m])**2-.71))
            if extent < max(9., 4.6*width):
                continue
            if width > max(2.45, span*.012) and (coherence < .84 or extent < width*9.5):
                continue
            if width > span*.029 and extent < width*11.:
                continue
            # A long, perfectly straight feature with uniform contrast is
            # more likely a cable, window frame or backdrop seam.
            dx, dy = x[m]-x[m].mean(), y[m]-y[m].mean()
            xx, yy, xy = (dx*dx).mean(), (dy*dy).mean(), (dx*dy).mean()
            minor = .5*(xx+yy-np.hypot(xx-yy, 2*xy))
            if minor < .47**2 and extent > max(9., min(19., span*.06)):
                lo, hi = np.percentile(height[m], (15, 85))
                if hi-lo < .22*hi or height[m].std() < .20*height[m].mean():
                    continue
            target = accepted if (distance[yi[m], xi[m]].min() <= max(10., .070*span)+extent*.28) else detached
            target.append(np.stack((x[m], y[m], nx[m], ny[m], height[m], ratio[m],
                                    sign[m], left[m], right[m], noise[m], mass[m]), axis=1))
    if not accepted:
        return None
    anchors = np.concatenate(accepted)
    if detached:
        reach = np.clip(.04*span, 8., 21.)
        accepted.extend(trace for trace in detached if _connected_tail(trace, anchors, reach))
        anchors = np.concatenate(accepted)
    return _taper(anchors, mask)


def _best(records):
    """One write per pixel even where the same strand appears at two scales."""
    order = np.lexsort((-records['score'], records['t']))
    first = np.r_[True, np.diff(records['t'][order]) != 0]
    return records[order[first]]


def _instructions(points, scale, span, domain, gray, rgb, checkpoint):
    """Validate actual two-sided samples for a short length of each tangent."""
    h, w = domain.shape
    step = np.array([w/round(w/scale), h/round(h/scale)], np.float32)
    m = int(np.ceil(6.4*scale))
    axis = np.arange(-m, m+1, dtype=np.int32)
    dy, dx = np.repeat(axis, len(axis)), np.tile(axis, len(axis))
    batch = max(1, 250000//len(dx))
    valid = domain.ravel()
    for start in range(0, len(points), batch):
        checkpoint()
        q = points[start:start+batch]
        xy = (q[:, :2]+.5)*step-.5
        nx, ny, height, ratio = q[:, 2:6].T
        center = np.rint(xy).astype(np.int32)
        offset = (center-xy).astype(np.float32)
        sig = 1.5/np.sqrt(-2*np.log(np.clip(1.-ratio, .025, .96)))
        sigma = np.sqrt(np.maximum(.15, sig*sig-.71))
        # Include the narrow dark halo of a sharpened, backlit hair.
        radius = np.clip(.68+sigma*3.08, 2.75, 4.96)*scale
        width = np.maximum(2.4, span*(.011+.013*np.clip((44.-height)/30., 0., 1.)))
        thin = 2.35*sigma*scale < width
        cx = dx[None, :].astype(np.float32)+offset[:, 0, None]
        cy = dy[None, :].astype(np.float32)+offset[:, 1, None]
        normal = cx*nx[:, None]+cy*ny[:, None]
        tangent = cx*ny[:, None]-cy*nx[:, None]
        rows, cols = np.nonzero(thin[:, None] & (abs(normal) < radius[:, None]) &
                                (abs(tangent) < 4.8*scale))
        if not len(rows):
            continue
        x, y = center[rows, 0]+dx[cols], center[rows, 1]+dy[cols]
        v, t, r = normal[rows, cols], tangent[rows, cols], radius[rows]
        left_shift, right_shift = -(v+r)*1.22, (r-v)*1.22
        lx = x+np.rint(left_shift*nx[rows]).astype(np.int32)
        rx = x+np.rint(right_shift*nx[rows]).astype(np.int32)
        ly = y+np.rint(left_shift*ny[rows]).astype(np.int32)
        ry = y+np.rint(right_shift*ny[rows]).astype(np.int32)
        inside = np.flatnonzero((lx >= 0) & (rx >= 0) & (lx < w) & (rx < w) &
                                (ly >= 0) & (ry >= 0) & (ly < h) & (ry < h) &
                                (x >= 0) & (y >= 0) & (x < w) & (y < h))
        target, left, right = y*w+x, ly*w+lx, ry*w+rx
        inside = inside[valid[target[inside]] & valid[left[inside]] & valid[right[inside]]]
        if not len(inside):
            continue
        target, left, right = target[inside], left[inside], right[inside]
        cross, length = (v/r)[inside], abs(t[inside])
        ids = rows[inside]
        blend = .5+.5*cross
        he, sign, ref_l, ref_r, noise = (q[ids, j] for j in (4, 6, 7, 8, 9))
        lum_l, lum_r = gray[left], gray[right]
        error = np.maximum(abs(lum_l-ref_l), abs(lum_r-ref_r))
        limit = np.clip(8.+noise*3.8+.13*he, 10., 29.)
        shift = sign*((1.-blend)*lum_l+blend*lum_r-gray[target])
        gap = abs(rgb[left]-rgb[right]).max(1)*255.
        allow = ((error < limit*1.35) & (gap < np.minimum(39., 19.+he*.30+2.*noise)) &
                 (shift > -9.-np.minimum(24., he*.56)) & (shift < 4.4*he+10.))
        envelope = _ramp(abs(cross), 1., .67)*_ramp(length, 4.8*scale, 1.48*scale)
        core = _ramp(abs(cross), 1., .68)*_ramp(length, 4.7*scale, 2.2*scale)
        weight = q[ids, 10]*envelope*np.maximum(core, _ramp(shift, -.5, 1.2+noise*.68))
        weight *= _ramp(error/limit, 1.35, .83)
        keep = allow & (weight > .015)
        if not keep.any():
            continue
        # Prefer the full flanks of a defocused strand over its narrower
        # internal ridges, which would copy the dark core back into the sky.
        score = weight*(1.-.22*np.minimum(1., error/limit))*(.82+.18*_ramp(shift, 0., he*.50+2.))
        score *= .62+.38*_ramp(shift, 3., 20.)+.32*_ramp(he, 4., 17.)
        records = np.empty(np.count_nonzero(keep), dtype=_FIELDS)
        for name, values in zip(_FIELDS.names, (target, left, right, blend, weight, score)):
            records[name] = values[keep]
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
    support = _support(stack, face, neighbours, source.alpha)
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
    for scale in (1, 2, 4, 8):
        checkpoint()
        if (scale > 1 and span/scale < 80) or min(h, w) < 16*scale:
            break
        size = round(w/scale), round(h/scale)
        d = cv2.resize(distance, size, interpolation=cv2.INTER_LINEAR)/scale
        branch = cv2.resize(domain, size, interpolation=cv2.INTER_NEAREST)
        g = gray if scale == 1 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        candidates = _ridges(g, branch, d, span/scale, scale, checkpoint)
        if candidates is None:
            continue
        for selected in _instructions(candidates, scale, span, valid, gray.ravel(),
                                      image.reshape(-1, 3), checkpoint):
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
    if (not isinstance(expected, int) or expected > len(neighbours)+1 or
            None in neighbours):
        return _Plan('overlap', '无法确认其他人物的位置，已保留原图')
    token = getattr(source, 'source_hash', '')
    if len(token) != 64 or (source.alpha is not None and source.alpha.flags.writeable):
        return _measure(source, face, neighbours, checkpoint)
    points = np.asarray(face['landmarks'], np.float32)
    key = (token, source.width, source.height, bool(source.metadata.get('preview_only')),
           source.alpha is not None, points.tobytes(), tuple(sorted(neighbours)))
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
    current = rgb.reshape(-1, 3)
    output = None
    mh, mw = plan.domain.shape
    for batch in _project(plan, w, h, checkpoint):
        checkpoint()
        valid = np.ones(len(batch), bool)
        for field in ('t', 'l', 'r'):
            idx = batch[field]
            if doc.alpha is not None:
                valid &= doc.alpha.flat[idx] >= 1.
            if (w, h) != plan.size:
                # A preview pixel can cover part of the protected outline.
                x = ((idx % w)*(mw/w)).astype(np.int32)
                y = ((idx // w)*(mh/h)).astype(np.int32)
                valid &= plan.domain[y, x] > 0
        if not valid.any():
            continue
        e = batch if valid.all() else batch[valid]
        target = e['t']
        left, right = current[e['l']], current[e['r']]
        # Reject a newly introduced edge, e.g. a narrow local adjustment
        # or a detail visible only at full resolution.
        agreement = _ramp(np.max(abs(left-right), axis=1), .275, .145)
        weight = e['w']*agreement*min(amount, 1.)
        active = weight > 0
        if not active.any():
            continue
        a = e['a'][:, None]
        value = left*(1.-a)+right*a
        mixed = current[target]+(value-current[target])*weight[:, None]
        if output is None:
            output = np.array(rgb, dtype=np.float32, order='C', copy=True)
        output.reshape(-1, 3)[target[active]] = mixed[active]
    checkpoint()
    return rgb if output is None else output
