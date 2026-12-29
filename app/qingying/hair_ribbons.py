"""Source-space light relief for hair. Inputs and output are single-channel."""
from __future__ import annotations

import cv2
import numpy as np


def _smooth(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


def relief(y, mask, tx, ty, coherence, highlight, sparse, unit):
    """Return signed Lab L* relief at full strength, before RGB gamut checks.

    Follow light already supported by several fibres. Estimate both elongated
    crests and the broader band of reflected light across a bending lock.
    The direction is an axis, so reversing any tangent is immaterial.
    """
    if not np.any(highlight) or min(y.shape) < 5:
        return np.zeros_like(y)
    scale = min(1., 240. / max(unit, 1.), 680. / max(y.shape))
    span = max(70., scale * unit)
    size = tuple(max(1, round(n * scale)) for n in y.shape[::-1])

    def reduce(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA) if scale < 1. else a

    # Weight before reducing. A bright wall, another sitter or a hole in the
    # support cannot supply highlight energy to the current person's hair.
    valid = _smooth((mask - .40) / .44) * (1. - sparse)
    if not np.any((valid > .25) & (highlight > .01)):
        return np.zeros_like(y)
    coverage = reduce(valid)
    sigma = max(1., .010 * span)

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    mass = blur(coverage)
    denom = np.maximum(mass, 1.e-5)
    light = reduce(y * valid)
    centre = blur(light) / denom
    seed = blur(reduce(highlight * valid)) / denom
    # Double angles survive changes of tangent sign at verticals and curls.
    votes = valid * coherence
    u = blur(reduce((tx * tx - ty * ty) * votes))
    v = blur(reduce((2. * tx * ty) * votes))
    confidence = cv2.magnitude(u, v) / denom
    angle = .5 * cv2.phase(u, v)
    ax, ay = np.cos(angle), np.sin(angle)
    del u, v, votes, angle

    # Two box averages approximate a broad surround without a large
    # convolution on every preview. Normalize at the same support scale.
    width = 2 * max(3, round(.082 * span)) + 1

    def surround(a):
        return cv2.blur(cv2.blur(a, (width, width)), (width, width))

    ambient = surround(light) / np.maximum(surround(coverage), 1.e-5)
    yy, xx = np.ogrid[:size[1], :size[0]]
    xx, yy = xx.astype(np.float32), yy.astype(np.float32)
    source = cv2.merge((centre * mass, seed * mass, mass))

    def follow(dx, dy, distance):
        samples = cv2.remap(source, xx + dx * distance, yy + dy * distance,
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        value, strength, support = cv2.split(samples)
        weight = np.maximum(support, 1.e-5)
        value /= weight
        strength /= weight
        # Fall back to the centre rather than treating missing samples as
        # dark shoulders. Missing neighbours provide no evidence of shine.
        trust = _smooth((support - .45) / .42)
        return centre + (value - centre) * trust, strength * trust

    near = max(2., .021 * span)
    a, left = follow(ax, ay, -near)
    b, right = follow(ax, ay, near)
    # Keep a coherent ribbon across a small interruption, but require
    # neighbouring evidence so a single glint cannot become a stripe.
    lock = .42 * centre + .29 * (a + b)
    reflected = .46 * seed + .27 * (left + right)
    reflected *= _smooth((left + right) / .52)
    del a, b, left, right

    radius = .064 * span
    a, left = follow(-ay, ax, -radius)
    b, right = follow(-ay, ax, radius)
    transverse = np.maximum(a, b)
    neighbour = np.maximum(left, right)
    c, _ = follow(ax, ay, -radius)
    d, _ = follow(ax, ay, radius)
    # Look for a crest that turns down on both sides of either axis.
    crown = lock - np.minimum(transverse, np.maximum(c, d))
    ridge = lock - ambient
    crest = _smooth((crown - .12) / 2.6)
    # A broad band can have a rising flank rather than a strict maximum.
    # Retain continuity there, but reject one-sided steps and clipped rims.
    balance = 1. - _smooth((np.maximum(abs(a - b), abs(c - d)) - 12.) / 23.)
    # A backlit edge can illuminate the broad surround beyond the sampling
    # radius. In that case insist on a crest before adding a second rim.
    window = np.ones((2 * round(.115 * span) + 1,) * 2, np.uint8)
    low = cv2.erode(np.where(mass > .6, centre, 100.), window)
    high = cv2.dilate(np.where(mass > .6, centre, 0.), window)
    balance *= 1. - _smooth((high - low - 34.) / 15.)
    local = np.maximum(np.maximum(abs(a - centre), abs(b - centre)),
                       np.maximum(abs(c - centre), abs(d - centre)))
    shoulder = .80 * balance * _smooth((local - .45) / 2.)
    shape = (crest + (1. - crest) * shoulder) * _smooth((ridge - .15) / 2.4)
    gain = 13. * reflected * (1.65 - .65 * reflected) * shape
    # Add depth only in a real local trough beside a lit bundle.
    recess = 3.8 * neighbour * _smooth((-ridge - .25) / 4.) * _smooth((transverse - lock) / 5.) * balance
    signed = (gain - recess) * _smooth((confidence - .015) / .25) * _smooth((mass - .48) / .4)
    if scale < 1.:
        signed = cv2.resize(signed, y.shape[::-1], interpolation=cv2.INTER_LINEAR)
    # Preserve deep roots and clipped rims. RGB headroom is checked at
    # compositing time against the actual edited colour.
    signed *= valid * _smooth((y - 3.) / 10.) * _smooth((97. - y) / 20.)
    return signed
