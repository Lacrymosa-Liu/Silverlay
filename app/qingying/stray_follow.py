"""Continue a signed strand across a short, ambiguous junction.

The local coordinate system is tangent to an already measured tip. The
search cannot start from a new peak in the strip. Its first position and
heading are fixed, but its end is free to stop where evidence runs out.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import stray_lines


def _path(gain):
    """Best stopped path on a half-pixel lattice, penalising changes of slope."""
    width = gain.shape[1]
    slopes = np.arange(-2, 3)
    origin = width//2
    previous = np.full((width, len(slopes)), -1.e7, np.float32)
    previous[origin, 2] = 0.
    cost = .32*(slopes[:, None]-slopes[None, :])**2 + .09*slopes[:, None]**2
    prior = np.arange(width)[:, None]-slopes[None, :]
    valid = prior.clip(0, width-1)
    best, end = 2., None
    parents = []
    # Two pixels per knot. Keep both intervening samples in the score.
    for i in range(1, len(gain), 2):
        scores = previous[valid]-cost
        parents.append(scores.argmax(2))
        previous = scores.max(2)+gain[i, :, None]+.5*(gain[i-1, valid]+gain[i-1, :, None])
        previous[prior != valid] = -1.e6
        peak = previous.max()
        if peak > best:
            best = peak
            end = i, np.unravel_index(previous.argmax(), previous.shape)
        if peak < best-4.3:
            break
    if end is None:
        return
    i, (position, slope) = end
    knots = [position]
    for parent in reversed(parents[:i//2+1]):
        last = slope
        slope = parent[position, last]
        position -= slopes[last]
        knots.append(position)
    return np.interp(np.arange(1, i+2), np.arange(0, i+2, 2), knots[::-1]), best


def _isolated(gray, q, sign):
    """Recheck the recovered path along its own normals, before painting.

    A crease continues to deepen with increasing sample radius. A step
    provides almost no contrast on one bank. Aligned weave returns to its
    starting tone on both sides at the next repeat.
    """
    normal = stray_lines._smooth(np.column_stack((-np.gradient(q[:, 1]), np.gradient(q[:, 0]))), 2.)
    normal /= np.maximum(.1, np.linalg.norm(normal, axis=1, keepdims=True))
    z = np.float32([1., 2., 3.4, 5.6, 8., 10., 12.])
    strip = stray_lines.sample(gray, q, normal, np.r_[-z[::-1], 0, z])
    left = sign*(strip[:, 6::-1]-strip[:, 7:8])
    right = sign*(strip[:, 8:]-strip[:, 7:8])
    height = .5*(left+right)
    p1, p2, p3, p6 = np.median(height[:, :4], axis=0)
    peak = max(1., p3, p2*.77)
    if p1 < .14*peak or p2 < .42*peak or p6 > 1.48*peak:
        return False
    if (np.median(np.minimum(left[:, 2], right[:, 2])) < .30*peak
            or np.median(abs(left[:, 2]-right[:, 2])) > 1.3*peak
            or np.median(height[:6, 2]) < .18*peak):
        return False
    outer = np.maximum(np.median(left[:, 3:], axis=0), np.median(right[:, 3:], axis=0))
    return outer.min() > .40*peak


def continuation(q, gray, domain, sign, sigma, contrast, grain, length):
    """Measure one tentative continuation. Callers must verify the banks."""
    t = q[-1]-q[-min(len(q), 13)]
    norm = np.linalg.norm(t)
    if norm < 4.:
        return
    t /= norm
    normal = np.float32([-t[1], t[0]])
    offsets = np.arange(-36, 37, dtype=np.float32)*.5
    central = np.arange(12, len(offsets)-12)
    along = np.arange(1, length+1, dtype=np.float32)
    base = q[-1]+along[:, None]*t
    z = base[:, None]+offsets[None, :, None]*normal
    x, y = np.moveaxis(np.rint(z[:, central]).astype(np.int32), -1, 0)
    h, w = gray.shape
    usable = (x >= 2) & (x < w-2) & (y >= 2) & (y < h-2)
    usable[usable] &= domain[y[usable], x[usable]]
    samples = sign*cv2.remap(gray, z, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    samples = cv2.GaussianBlur(samples, (3, 3), .70, borderType=cv2.BORDER_REPLICATE)
    center = samples[:, central]

    def flanks(k):
        left = samples[:, central-k]-center
        right = samples[:, central+k]-center
        return .5*(left+right), abs(left-right)

    tight, tilt = flanks(int(np.clip(round(4.*sigma), 3, 6)))
    broad, step = flanks(int(np.clip(round(7.*sigma), 6, 10)))
    response = .55*tight+.45*broad
    scale = max(3., min(33., .75*contrast), grain*2.)
    # Saturate a strong competing ridge. Crossing it should never be worth
    # taking a sharp turn just to follow its stronger response.
    energy = (response-.0875*(tilt+step))/scale
    gain = np.clip(energy, -.4, 1.)-.29
    gain[~usable] = -1.e4
    result = _path(gain)
    if result is None:
        return
    drift, score = result
    if len(drift) < 6:
        return
    k = np.arange(len(drift))
    index = k, np.rint(drift).astype(int)
    good = ((energy[index] > .30) & (tight[index] > .25*broad[index])
            & (response[index] > max(1.75, 1.4*grain)))
    half = broad[index]-.28*step[index]
    if (good.mean() < .60 or good[:8].mean() < .5 or np.median(half) < max(.27*scale, 1.4*grain)
            or (score < 3. and (len(good) > 16 or good.mean() < .90))):
        return
    lateral = (drift-len(central)//2)*.5
    tail = base[k]+normal*lateral[:, None].astype(np.float32)
    return tail, good


def follow(gray, domain, line, pixel, maximum):
    """Yield only supported continuations on the same semantic material."""
    if line.sigma*pixel > 1.6:
        return
    for direction in (1, -1):
        seed = line.points[::direction]
        q = seed
        sections, reliable = [], []
        for left in range(0, maximum, 44):
            length = min(44, maximum-left)
            result = continuation(q, gray, domain, line.sign, line.sigma*pixel,
                                  line.contrast, line.grain, length)
            if result is None:
                break
            q, good = result
            if not _isolated(gray, q, line.sign):
                break
            sections.append(q)
            reliable.append(good)
            if len(q) < length:
                break
        if not sections:
            continue
        q = np.concatenate([seed[-8:], *sections])
        normal = stray_lines._smooth(np.column_stack((-np.gradient(q[:, 1]), np.gradient(q[:, 0]))), 3.)
        normal /= np.maximum(.1, np.linalg.norm(normal, axis=1, keepdims=True))
        q = stray_lines._smooth(q, 1.)[8:]
        y, x = np.rint(q).astype(int).T[::-1]
        if domain[y, x].all():
            yield direction, q, normal[8:], np.concatenate(reliable)
