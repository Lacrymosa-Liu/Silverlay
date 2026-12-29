"""Locate small specular links which semantic masks often miss."""
from __future__ import annotations

import cv2
import numpy as np


def _warm(rgb, tone, level, glint, n):
    # On black velvet a chain casts no visible shadow. Look for separated
    # gold peaks with a dimmer, partly reflective bridge. The *evidence*
    # can be on a different material from the proposed stroke.
    hot = (tone > 145.) & (level < 112.) & (tone > level+63.) & (glint > 54.)
    y, x = np.nonzero(hot)
    if len(y) < 9:
        return
    r, g, b = rgb[y, x].T*255.
    hot[y, x] = (r > g+4.) & (g > b+3.) & (b > .35*r) & (g > .61*r)
    if hot.sum() < 9:
        return
    peaks = hot & (tone >= cv2.dilate(tone, np.ones((7, 7), np.uint8)))
    peaks &= cv2.boxFilter(np.uint8(hot), cv2.CV_32F, (7, 7), normalize=False) >= 3
    count, labels, _, points = cv2.connectedComponentsWithStats(np.uint8(peaks))
    if not 4 <= count <= 2000:
        return
    points = np.rint(points[1:]).astype(np.int32)
    y, x = points.T[::-1]
    out = np.zeros_like(tone, np.uint8)
    core = (tone > level+28.) & (glint > 17.)
    ridge = cv2.dilate(np.uint8(core), np.ones((3, 3), np.uint8))
    strip = cv2.dilate(tone, np.ones((3, 3), np.uint8))
    t = np.linspace(0., 1., 17, dtype=np.float32)
    reach = 5*n
    for i, (u, v) in enumerate(points):
        area = labels[max(0, v-reach):v+reach+1, max(0, u-reach):u+reach+1]
        j = np.unique(area)-1
        j = j[(j >= 0) & (j != i)]
        if not 2 <= len(j) <= 64:
            continue
        # Require two other peaks on opposite sides of this one. A single
        # hair highlight or a flat white seam cannot establish a chain.
        delta = points[j]-points[i]
        d = np.hypot(*delta.T)
        axis = delta/np.maximum(1., d[:, None])
        ok = (d >= max(5., .55*n)) & (d < 4.9*n)
        pair = (axis@axis.T < -.93) & (d[:, None]+d >= 2*n) & ok[:, None] & ok
        if not pair.any():
            continue
        both = np.flatnonzero(pair.any(1))
        mid = np.rint(points[i]+delta[both, None]*t[None, :, None]).astype(np.int32)
        xx, yy = mid.transpose(2, 0, 1)
        low = strip[yy, xx].min(1)
        trough = np.minimum(tone[v, u], tone[y[j[both]], x[j[both]]])-low
        good = both[(ridge[yy, xx].mean(1) > .63) & (trough > 12.)]
        if len(good):
            for end in j[np.union1d(good, np.flatnonzero(pair[good].any(0)))]:
                cv2.line(out, points[i], points[end], 1)
    if out.any():
        return out > 0


def distance(rgb, tone, allowed, n):
    """Return clearance in units of the local halo, or None for no links."""
    if tone.max() <= 145.:
        return
    field = (4*n+1,)*2
    level = cv2.boxFilter(tone, -1, field)
    glint = cv2.morphologyEx(tone, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8))
    warm = _warm(rgb, tone, level, glint, n)
    # On skin, look instead for a substantial shadow beside a cluster
    # of near-neutral peaks. A narrow sharpening halo is insufficient.
    bright = (tone > 174.) & (tone > level+33.) & allowed & (glint > 44.)
    clearance = None
    if bright.any():
        broad = cv2.blur(tone, (3, 3))
        shadow = cv2.boxFilter(np.uint8((tone < level-43.) & (broad < level-24.)),
                               cv2.CV_32F, (2*n+1,)*2)
        bright &= shadow > .07
        y, x = np.nonzero(bright)
        bright[y, x] &= np.ptp(rgb[y, x], axis=1) < .17
        count = cv2.boxFilter(bright.astype(np.uint8), cv2.CV_32F, field, normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
        links = bright & (count >= 5)
        if links.any():
            clearance = cv2.distanceTransform(np.uint8(~links), cv2.DIST_L2, 5)/n
    if warm is None:
        return clearance
    # The warm centreline is localised to the bridge. Its surrounding
    # dark fabric, including adjacent hairs, needs much less clearance.
    d = cv2.distanceTransform(np.uint8(~warm), cv2.DIST_L2, 5)*(1.8/n)
    return d if clearance is None else np.minimum(clearance, d)
