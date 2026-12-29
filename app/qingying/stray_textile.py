"""Short filaments leaving a lock over a garment."""
from __future__ import annotations

import cv2
import numpy as np

from . import stray_lines


def compact(gray, xy, sign):
    """Measure within the gap between strands instead of on the next one.

    A nearby parallel hair corrupts the usual six-pixel bank on one side.
    Measure the narrow peak against both near banks, then look for a clear
    side all the way out to 16 pixels. A weave usually repeats on both.
    """
    normal = stray_lines.normals(xy, 3.)
    if np.linalg.norm(normal[7:]-normal[:-7], axis=1).max() > .55:
        return
    q = stray_lines._smooth(xy, 1.5)
    offsets = np.float32([1., 1.75, 2.5, 3.25, 4., 6., 7., 8., 10., 12., 14., 16.])
    strip = sign*stray_lines.sample(gray, q, normal, np.r_[-offsets[::-1], 0., offsets])
    n = len(offsets)
    sides = np.stack((strip[:, n-1::-1], strip[:, n+1:]), axis=2)
    depth = sides-strip[:, n:n+1, None]
    peak = np.median(depth[:, :6].mean(2), axis=0)
    power = peak[2:5].max()
    if power < 7.5 or peak[1] < .37*power:
        return
    sigma = np.sqrt(-.5/np.log(1.-np.clip(peak[0]/power, .01, .82)))
    if not .42 < sigma < 1.57:
        return
    near = depth[:, 2:5]
    banks = near.mean(1)
    skew = np.median(abs(banks[:, 0]-banks[:, 1]))
    both = banks.min(1)
    reliable = (both > .15*power) & (banks.mean(1) > .32*power)
    if reliable.mean() < .80 or np.median(both) < .50*power or skew > .43*power:
        return
    outer = np.median(depth[:, 5:], axis=0)/power
    bottom = outer.min(0)
    if bottom.max() < .55 or bottom.min() < -2.5 or outer.max(0).min() > 1.45:
        return
    variation = np.median(np.median(abs(near-banks[:, None]), axis=(1, 2)))
    grain = np.median(abs(np.diff(sides[:, 2:5], axis=0)))
    signal = power/max(1., grain+variation)
    if grain > 2.55 or signal < 4.:
        return
    return stray_lines.Profile(q, normal, sign, power, sigma, signal,
                               grain, variation, skew, 0., reliable)


def rooted(rgb, gray, domain, vertical, distance, size, xy, sign):
    """An independently visible short tip needs a close root and a free end."""
    if not max(20., .028*size) <= len(xy) < .16*size:
        return
    y, x = np.rint(xy).astype(int).T[::-1]
    if not domain[y, x].all():
        return
    d = distance[y, x]
    root, tip = sorted((d[0], d[-1]))
    if root > .018 or d.max() < .01 or tip-root < .006:
        return
    v = vertical[y, x]
    if abs(v[5:]-v[:-5]).sum()*size < .38*5*len(v):
        return
    line = compact(gray, xy, sign)
    if line is None:
        return
    # A long straight stitch can also meet a lock at one end.
    q = line.points
    rms = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(len(q))
    if rms < .16:
        return
    # Suppress coloured piping even if its luminance peaks symmetrically.
    colors = stray_lines.sample(rgb, q, line.normal, [-4., 0., 4.])
    change = sign*(.5*(colors[:, 0]+colors[:, 2])-colors[:, 1])
    channels = np.median(change, axis=0)*255.
    if channels.min() > .38*line.contrast and np.ptp(channels) < .72*line.contrast:
        return line
