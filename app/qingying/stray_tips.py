"""Small exposed filaments at the finest exterior analysis scale.

Use near flanks for short runs over graded light or a defocused background.
The less support a trace has, the more it needs a narrow, stable peak and a
credible exit from the silhouette. It cannot authorise any other segment.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import hair_view, stray_backdrop, stray_detail, stray_follow, stray_lines


def tapered(gray, distance, background, span, xy, sign):
    """Test a fading arc relative to its own local contrast.

    A single contrast threshold across a whole trace rejects a translucent
    tip. Require independent sharp profiles at both ends, a substantial
    taper and a continuous narrow ridge in between. The backwards probe is
    evidence only: it must point into a lock, never extend the repair.
    """
    n = len(xy)
    if not max(76., .12*span) <= n <= 320:
        return
    x, y = np.rint(xy).astype(int).T
    d = distance[y, x]/span
    if abs(d[0]-d[-1]) < .09 or np.mean(background[y, x] > 202) < .95:
        return
    if d[0] > d[-1]:
        xy, d = xy[::-1], d[::-1]
    if d[0] > .20 or d[0] > d.min()+.01 or np.mean(np.diff(d) < -.001) > .1:
        return
    if np.linalg.norm(xy[-1]-xy[0]) < .82*n:
        return
    rms = cv2.SVDecomp(xy-xy.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(n)
    if rms < 1.4:
        return
    k = min(32, n//3)
    root = stray_lines.profile(gray, xy[:k], sign)
    if (root is None or root.contrast < 10. or root.signal < 8. or
            root.grain > .85 or root.sigma > 1.5):
        return
    trim = k//2
    tip = stray_lines.profile(gray, xy[-k-trim:-trim], sign)
    if (tip is None or tip.contrast > .50*root.contrast or tip.signal < 3. or
            tip.sigma > 1.55 or tip.grain > .85):
        return
    normal = stray_lines.normals(xy, 4.)
    if np.linalg.norm(normal[8:]-normal[:-8], axis=1).max() > .48:
        return
    q = stray_lines._smooth(xy, 1.15)
    strip = stray_lines.sample(gray, q, normal, [-6, -4, -2, 0, 2, 4, 6])
    left, right = strip[:, 2::-1], strip[:, 4:]
    p2, p4, p6 = (sign*(.5*(left+right)-strip[:, 3:4])).T
    both = p4-.35*abs(left[:, 1]-right[:, 1])
    good = (both > 1.) & (p2 > .23*p4) & (p4 > 2.) & (p6 > .45*p4)
    if good.mean() < .85 or cv2.blur(good.astype(np.float32)[:, None], (1, 13)).min() < .5:
        return
    level = np.median(strip[:k, [0, -1]])
    room = level if sign > 0 else 255.-level
    if 2.5*root.sigma*root.contrast > .55*room:
        return
    step = np.linspace(.04, .08, 8, dtype=np.float32)[:, None]*min(span, 640.)
    probe = q[0]+step*(q[0]-q[10])/10.
    h, w = gray.shape
    if (probe < 8.).any() or (probe > [w-9, h-9]).any():
        return
    behind = stray_lines.sample(gray, probe, normal[:len(probe)], [-7, 0, 7])
    if np.mean(sign*(level-behind) > max(25., 1.5*root.contrast)) < .75:
        return
    if stray_backdrop.continues(gray, distance, background, span, q, sign, root.contrast):
        return
    return replace(root, points=q, normal=normal, reliable=good,
                   sigma=max(root.sigma, tip.sigma), contrast=np.median(p4))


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


def crossings(source, gray, domain, distance, background, span, anchors, checkpoint):
    """Recheck the other arm of a junction in higher resolution source crops.

    A loop can have just one observable arm on the reduced grid. Count the
    intersection in crop pixels, then verify both flanks and the distance
    from the silhouette again in analysis pixels. No transitive links.
    """
    h, w = gray.shape
    if source.width < 1.1*w or not anchors:
        return
    bounds = (0, 0, source.width, source.height)
    frame = hair_view.Frame(source.width, source.height, bounds, w, h,
                            np.zeros(2), np.float32([1., 0.]), span*source.width/w)
    witnesses = [(anchor, 1) for anchor in anchors]
    candidates = stray_detail.companions(source, frame, domain, witnesses, gray,
                                         finer_only=True, checkpoint=checkpoint)
    for _, line, pixel, gap in candidates:
        q, power = line.points, line.contrast
        if (gap > 3. or line.signal < 3.6 or line.skew > .45*power or
                line.reliable.mean() < .74 or len(q)*pixel > .62*span):
            continue
        y, x = np.rint(q).astype(int).T[::-1]
        if not domain[y, x].all() or np.mean(background[y, x] > 151) < .74:
            continue
        d = distance[y, x]/span
        if d.min() > .16 or np.ptp(d) < .02:
            continue
        if d.max() < .05 and (gap >= 1.5 or line.signal <= 5.):
            continue
        if np.linalg.norm(q[-1]-q[0]) < .78*len(q)*pixel:
            continue
        rms = cv2.SVDecomp(q-q.mean(0), flags=cv2.SVD_NO_UV)[0][1, 0]/np.sqrt(len(q))
        if rms < .23:
            continue
        lo, a, b, hi = stray_lines.sample(gray, q, line.normal, [-22, -4, 4, 22]).T
        level = np.median(.5*(a+b))
        headroom = max(43., level if line.sign > 0 else 255.-level)
        if (2.5*line.sigma*power*pixel > .52*headroom or
                np.median(np.minimum(abs(lo-a), abs(hi-b))) > max(4., .45*power)):
            continue
        if stray_backdrop.continues(gray, distance, background, span, q, line.sign, power):
            continue
        yield line, np.clip((.64+line.sigma*2.85+1.18*line.halo)*pixel, 1.55, 4.5)


def tails(gray, domain, background, span, anchors, checkpoint):
    """Continue fading ends in open space without walking back into a curl."""
    if not 1 <= len(anchors) <= 64:
        return
    occupied = np.zeros(gray.shape, np.uint8)
    curves = [np.rint(line.points).astype(np.int32) for line in anchors]
    cv2.polylines(occupied, curves, False, 1, 4)
    for line in anchors:
        checkpoint()
        limit = int(min(95., .2*span, len(line.points)+17))
        paths = stray_follow.follow(gray, domain, line, 1., limit)
        for direction, q, normal, reliable in paths:
            if reliable.mean() < .68 or np.linalg.norm(normal[-1]-normal[0]) > .66:
                continue
            x, y = np.rint(q).astype(int).T
            if occupied[y, x].mean() > .58 or np.mean(background[y, x] > 186) < .78:
                continue
            seed = line.points[::direction]
            if np.linalg.norm(q[-1]-seed[0]) < .76*(len(seed)+len(q)):
                continue
            strip = stray_lines.sample(gray, q, normal, [-22, -8, -4, 0, 4, 8, 22])
            lo, _, a, mid, b, _, hi = strip.T
            level = .5*(a+b)
            power = np.median(line.sign*(level-mid))
            room = np.median(level if line.sign > 0 else 255.-level)
            if (not .42*line.contrast < power < 1.65*line.contrast or
                    2.5*line.sigma*power > .40*max(43., room)):
                continue
            banks = strip[:, [1, 2, 4, 5]]
            if (np.median(abs(a-b)) > power or
                    np.median(np.minimum(abs(lo-a), abs(hi-b))) > max(4., .45*power) or
                    np.median(abs(np.diff(banks, axis=0))) > power/2.2):
                continue
            # Overlap one taper length so the common end has no dip.
            points = np.concatenate([seed[-6:], q])
            normals = np.concatenate([line.normal[::direction][-6:]*direction, normal])
            valid = np.r_[line.reliable[::direction][-6:], reliable]
            yield replace(line, points=points, normal=normals, reliable=valid)
