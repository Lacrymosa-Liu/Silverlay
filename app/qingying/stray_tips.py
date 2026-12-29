"""Small exposed filaments at the finest exterior analysis scale.

Use near flanks for short runs over graded light or a defocused background.
The less support a trace has, the more it needs a narrow, stable peak and a
credible exit from the silhouette. It cannot authorise any other segment.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import stray_backdrop, stray_lines


def exposed(gray, distance, background, span, xy, sign):
    n = len(xy)
    if not 18 <= n <= 320:
        return
    y, x = np.rint(xy).astype(int).T[::-1]
    d = distance[y, x]/span
    near, far = d.min(), d.max()
    root = min(d[0], d[-1])
    if root >= .15 or far-near < .026 or root > near+.024:
        return
    bg = np.mean(background[y, x] > 197)
    if bg < .68:
        return
    # An offset between the contour model and the last visible hair can
    # exceed the normal root tolerance. Require a smooth open flank and a
    # longer, quieter trace in that case.
    close = root < .08 and far > .056
    if not close and (bg <= .9 or n < 27):
        return
    normal = stray_lines.normals(xy, 3.)
    if np.linalg.norm(normal[8:]-normal[:-8], axis=1).max() > .68:
        return
    q = stray_lines._smooth(xy, 1.15)
    chord = np.linalg.norm(q[-1]-q[0])/n
    if chord < .69:
        return
    # Perpendicular RMS around the fitted axis, in pixels. Use the
    # singular value directly for a nearly straight line.
    rms = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(n)
    if rms < (.31 if n > 52 else .24):
        return

    offsets = np.float32([1, 2, 3, 4, 5, 6, 8, 22])
    strip = stray_lines.sample(gray, q, normal, np.r_[-offsets[::-1], 0., offsets])
    left, right = strip[:, 7::-1], strip[:, 9:]
    peak = sign*(.5*(left+right)-strip[:, 8:9])
    p1, p2, p3, p4, _, p6 = np.median(peak[:, :6], axis=0)
    power = max(p3, p4)
    if power < 3.2 or p2 < .44*power or not .57*power < p6 < 1.32*power:
        return
    skew = abs(left[:, 3]-right[:, 3])
    reliable = ((peak[:, 3]-.32*skew > max(1., .17*power)) &
                (peak[:, 3] > .25*power) & (peak[:, 1] > .26*peak[:, 3]))
    if reliable.mean() < .83 or np.median(skew) > .53*power:
        return
    sigma = np.sqrt(-.5/np.log(1.-np.clip(p1/power, .025, .85)))
    if sigma > 1.62:
        return
    banks = np.stack((left[:, 3:7], right[:, 3:7]), axis=2)
    level = np.median(banks)
    mass = 2.5*sigma*power/max(43., level if sign > 0 else 255.-level)
    # A returning curl should survive even a very clean background.
    if mass > .60 or (chord < .77 and (n < 48 or mass > (.23 if chord < .73 else .40))):
        return
    grain = np.median(abs(np.diff(banks, axis=0)))
    noise = np.median(abs(banks-np.median(banks, axis=1, keepdims=True)))
    signal = np.median(np.minimum(peak[:, 3], peak[:, 4]))/max(.9, grain+noise)
    drift = np.median(np.minimum(abs(left[:, -1]-left[:, 3]), abs(right[:, -1]-right[:, 3])))
    if (grain > 1.14+.038*power or noise > .87+.045*power or signal < 3.65 or
            drift > max(4., .46*power)):
        return
    if not close and (grain >= .59 or noise >= .60 or drift >= 2. or signal <= 5.):
        return
    if stray_backdrop.continues(gray, distance, background, span, q, sign, power):
        return
    halo = float(np.clip((max(p2, p3)-p6)/max(3., .12*power), 0., 1.))
    return stray_lines.Profile(q, normal, sign, power, sigma, signal, grain,
                               noise, np.median(skew), halo, reliable)
