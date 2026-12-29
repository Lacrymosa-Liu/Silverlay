"""Isolated, narrow secondary filaments on skin, in a camera window."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import stray_lines


def _profile(gray, xy, sign):
    """Reject slopes, folds and grain at the *unblurred* camera pitch."""
    normal = stray_lines.normals(xy, 2.65)
    turn = np.linalg.norm(normal[8:]-normal[:-8], axis=1)
    q = stray_lines._smooth(xy, 1.)
    if (turn.max() > .49 or np.mean(turn > .26) > .18 or
            np.linalg.norm(q[-1]-q[0]) < .84*len(q)):
        return
    z = np.float32([1., 1.8, 2.5, 3.3, 4., 5., 6., 8., 10., 12., 15., 18.])
    strip = sign*stray_lines.sample(gray, q, normal, np.r_[-z[::-1], 0., z])
    banks = np.stack((strip[:, len(z)-1::-1], strip[:, len(z)+1:]), axis=2)
    delta = banks-strip[:, len(z):len(z)+1, None]
    height = np.median(delta[:, :3].mean(2), axis=0)
    peak = height[1:].mean()
    if peak < 5. or height[0] < .30*peak:
        return
    close = delta[:, 1:4].mean(1)
    reliable = (close.min(1) > .10*peak) & (close.mean(1) > .30*peak)
    skew = np.median(abs(close[:, 0]-close[:, 1]))
    if (reliable.mean() < .76 or np.median(close.min(1)) < .47*peak or
            skew > .58*peak or np.median(abs(np.diff(strip[:, len(z)]))) > .67*peak):
        return
    # One side may be near a lock. Both have to return to skin just
    # outside the line and at least one must stay open all the way out.
    mid = delta[:, 3:6].mean(1)
    if (np.median(mid.min(1)) < .25*peak or np.median(mid.max(1)) > 1.45*peak or
            np.median(delta[:, 4:], axis=0).min(0).max() < .42*peak):
        return
    sides = banks[:, 2:6]
    grain = np.median(abs(np.diff(sides, axis=0)))
    variation = np.median(abs(sides-sides.mean(1, keepdims=True)))
    signal = peak/max(.75, grain+variation)
    if signal < 2.45:
        return
    sigma = math.sqrt(-.5/math.log(1.-min(.82, height[0]/peak)))
    return stray_lines.Profile(q, normal, sign, peak, sigma, signal, grain,
                               variation, skew, 0., reliable)


def nearby(window, domain):
    """Only camera pixels near an existing strand can propose a new line."""
    if not window.native:
        return
    # Seeds can be disconnected. Dilate the sampled sites individually,
    # without creating imaginary paths between them.
    area = np.zeros(domain.shape, np.uint8)
    x, y = np.rint(window.points).astype(int).T
    area[y, x] = 1
    r = round(min(89., .12*window.size))
    area = cv2.dilate(area, np.ones((2*r+1,)*2, np.uint8))
    search = domain & (area > 0)
    minimum = max(19., .022*window.size)
    curves = stray_lines.measured_traces(window.gray, search, minimum, fine_sign=window.sign)
    for xy, sign, _ in curves:
        if len(xy) > .24*window.size:
            continue
        line = _profile(window.gray, xy, sign)
        if line is not None and window.relation(line, domain) is not None:
            yield window.mapped(line)
