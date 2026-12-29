"""Short filaments leaving a lock over a garment."""
from __future__ import annotations

import cv2
import numpy as np

from . import stray_lines


def _embellished(rgb, q):
    """A dark, reflective weave can curve or change pitch at the shoulder.

    A line by itself should not create enough support. Look for fine
    texture and broad relief together over a substantial area around it.
    """
    x, y = np.rint(.5*(q.min(0)+q.max(0))).astype(int)
    patch = rgb[max(0, y-136):y+136, max(0, x-136):x+136]
    if min(patch.shape[:2]) < 32:
        return False
    small = cv2.resize(patch, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    tone = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)*255.
    dark = cv2.blur(np.float32(tone < 19.), (11, 11)) > .18
    limit = max(512, .045*tone.size)
    if dark.sum() < limit:
        return False
    r, g, b = cv2.split(small)
    colour = np.maximum(np.maximum(r, g), b)-np.minimum(np.minimum(r, g), b)
    dark &= cv2.blur(colour, (11, 11)) < 8.4/255.
    if dark.sum() < limit:
        return False
    soft = cv2.GaussianBlur(tone, (5, 5), .91)
    fine = cv2.blur(abs(tone-soft), (11, 11))
    kernel = np.ones((3, 3), np.uint8)
    change = cv2.morphologyEx(soft, cv2.MORPH_GRADIENT, kernel)
    relief = cv2.blur(change, (11, 11))
    return (dark & (fine > 2.9) & (relief > 9.5)).sum() >= limit


def exposed(rgb, gray, q, sign):
    """Return one safe stretch of a crossing, or veto an ambiguous thread."""
    if sign > 0:
        return slice(None)
    x, y = np.rint(q).astype(int).T
    if np.median(gray[y, x]) > 155.:
        # Pale ends interleave with the highlights of a light weave. The
        # individual ridges can be thin and well measured, but none stands
        # out from both banks. A single parallel hair is insufficient.
        normal = stray_lines.normals(q, 4.)
        strip = stray_lines.sample(gray, q, normal, np.arange(-16, 17))
        banks = np.stack((strip[:, :13], strip[:, 20:]), axis=1)
        level = np.median(banks)
        if level > 140. and np.median(strip[:, 16])-level < .5*(255.-level):
            wide = .5*(banks[:, :, 1:]+banks[:, :, :-1])
            bright = wide.max(2) > strip[:, 16:17]-3.
            if bright.all(1).mean() > .20 and bright.any(1).mean() > .72:
                return
    if not _embellished(rgb, q):
        return slice(None)
    if len(q) < 80:
        return
    normal = stray_lines.normals(q, 4.)
    strip = stray_lines.sample(gray, q, normal, np.arange(-16, 17))
    banks = strip[:, np.r_[0:12, 21:33]].reshape(len(q), 2, -1)
    base = np.median(banks, axis=2).mean(1)
    peak = np.median(strip[:, 16]-base)
    other = np.percentile(banks, 84, axis=2).max(1)
    if (np.median(strip[:, 16]-other) < max(7., .42*peak)
            or np.median(abs(np.diff(banks, axis=2))) > 3.):
        return
    # Stop before a sustained change in both banks, e.g. shiny piping at
    # the sleeve edge. Do not start a second patch beyond the garment.
    level = cv2.blur(base[:, None], (1, 17), borderType=cv2.BORDER_REPLICATE).ravel()
    safe = np.flatnonzero(abs(level-np.median(level)) < max(13., .4*peak))
    keep = max(np.split(safe, np.flatnonzero(np.diff(safe) > 1)+1), key=len)
    if len(keep) >= .65*len(q):
        # Leave room for the radius of the reconstructed stroke itself.
        return slice(keep[0]+6 if keep[0] else 0, keep[-1]-5 if keep[-1] < len(q)-1 else None)


def repeated(gray, q, sign):
    """Veto a pinstripe, including one that happens to meet a lock.

    Look for two similarly strong, persistent ridges at a common pitch
    in a straightened strip. A second hair or a transverse stripe alone
    cannot establish a repeat. Allow modest foreshortening around folds.
    """
    normal = stray_lines.normals(q, 4.)
    strip = sign*stray_lines.sample(gray, q, normal, np.arange(-100, 101))
    center = strip[:, 4:-4]
    power = np.minimum(strip[:, 8:], strip[:, :-8])-center
    peaks = np.median(power, axis=0)
    mid = len(peaks)//2
    height = peaks[mid]
    if height < 2.:
        return False
    similar = (peaks > max(2., .46*height)) & (peaks < 1.70*height)
    strong = (power > max(1., .21*height)).mean(0) > .72
    top = (peaks[1:-1] > peaks[:-2]) & (peaks[1:-1] >= peaks[2:])
    offsets = np.flatnonzero(top & (similar & strong)[1:-1])+1-mid
    offsets = offsets[abs(offsets) > 8]
    if len(offsets) < 2:
        return False
    pitch = offsets[:, None]
    # The tested stripe can be an outer member or the middle of the three.
    error = np.minimum(abs(pitch+offsets), abs(2*pitch-offsets))
    return bool(np.any(error < .22*abs(pitch)))


def compact(gray, xy, sign, *, paired=False):
    """Measure within the gap between strands instead of on the next one.

    A nearby parallel hair corrupts the usual six-pixel bank on one side.
    Measure the narrow peak against both near banks, then look for a clear
    side all the way out to 16 pixels. A weave usually repeats on both.
    """
    normal = stray_lines.normals(xy, 3.)
    if np.linalg.norm(normal[7:]-normal[:-7], axis=1).max() > (.64 if paired else .55):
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
    outer = np.median(depth[:, 5:], axis=0)/power
    bottom = outer.min(0)
    variation = np.median(np.median(abs(near-banks[:, None]), axis=(1, 2)))
    grain = np.median(abs(np.diff(sides[:, 2:5], axis=0)))
    signal = power/max(1., grain+variation)
    if paired:
        # Crossings break the response on both banks for a short interval.
        # Only for the paired shoulder search, which separately verifies
        # two roots, chromaticity, shape and proximity to the other tips.
        if (reliable.mean() < .65 or np.median(both) < .43*power or skew > .56*power
                or bottom.max() < .53 or bottom.min() < -1.25 or outer.max(0).min() > 1.7
                or signal < 3.6):
            return
        # A high-contrast, subpixel peak over knit texture can have
        # appreciable bank noise. A pair at a second scale is mandatory
        # for these runs. They cannot enter the ordinary compact group.
        if grain > 3.4 and (sigma > 1. or power < 22. or grain > .15*power):
            return
    elif (reliable.mean() < .80 or np.median(both) < .50*power or skew > .43*power
          or bottom.max() < .55 or bottom.min() < -2.5 or outer.max(0).min() > 1.45
          or grain > 2.55 or signal < 4.):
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


def _arm(rgb, gray, residual, xy, sign):
    """Test a narrow signed peak over a sloping or striped substrate.

    Remove the broad edge response before measuring the two flanks, but
    demand contrast of the same polarity in the original RGB as well.
    """
    normal = stray_lines.normals(xy, 2.75)
    q = stray_lines._smooth(xy, 1.)
    if (np.linalg.norm(q[0]-q[-1]) < .81*len(q) or
            np.linalg.norm(normal[7:]-normal[:-7], axis=1).max() > .48):
        return
    z = np.float32([1., 1.75, 2.5, 3.25, 4., 5., 6., 8., 10., 12., 14.])
    strip = sign*stray_lines.sample(residual, q, normal, np.r_[-z[::-1], 0., z])
    outer = np.stack((strip[:, len(z)-1::-1], strip[:, len(z)+1:]), axis=2)
    depth = outer-strip[:, len(z):len(z)+1, None]
    peak = np.median(depth[:, :4].mean(2), axis=0)
    high = peak[1:].max()
    if high < 3.2 or peak[0] < .28*high:
        return
    grain = np.median(abs(np.diff(outer[:, 3:], axis=0)))
    noise = np.median(abs(outer[:, 3:]))
    signal = high/max(.40, grain+noise)
    if signal < 3. or grain > 1.52:
        return
    close = depth[:, 1:4].mean(1)
    skew = np.median(abs(close[:, 0]-close[:, 1]))
    reliable = (close.min(1) > .1*high) & (close.mean(1) > .28*high)
    if (reliable.mean() < .73 or skew > .35*high or np.median(close.min(1)) < .53*high
            or np.median(np.median(depth[:, 4:], axis=1), axis=0).min() < .38*high):
        return
    colors = stray_lines.sample(rgb, q, normal, [-2.35, 0., 2.35])
    diff = sign*(.5*(colors[:, 0]+colors[:, 2])-colors[:, 1])*255.
    channels = np.median(diff, axis=0)
    strength = channels.mean()
    if strength < 6. or strength > 4.5*high or np.ptp(channels) > .47*strength:
        return
    left, a, mid, b, right = sign*stray_lines.sample(gray, q, normal, [-1.75, -1., 0., 1., 1.75]).T
    narrow = .5*(left+right)-mid
    if (np.median(.5*(a+b)-mid) < .5*high or np.median(narrow) < .95*high or
            np.mean(narrow > .58*high) < .69):
        return
    sigma = np.sqrt(-.5/np.log(1.-min(.82, peak[0]/high)))
    return stray_lines.Profile(q, normal, sign, strength, sigma, signal,
                               grain, noise, skew, 0., reliable)


def _crosses(gray, q, sign):
    # A dark filament becomes less distinct on a dark stripe. Both banks
    # must enter and leave that stripe together. A single lapel edge or an
    # in-camera halo on a seam is not enough.
    normal = stray_lines.normals(q, 3.)
    samples = sign*stray_lines.sample(gray, q, normal, [-6., -4., -3., 3., 4., 6.])
    banks = stray_lines._smooth(samples.reshape(len(q), 2, 3).mean(2), 1.8)
    before = np.maximum.accumulate(banks, axis=0)
    after = np.maximum.accumulate(banks[::-1], axis=0)[::-1]
    return (np.minimum(before, after)-banks).min(1).max() > 24.


def _pair(a, b, domain, gray, size):
    if a.sign != b.sign or min(a.signal, b.signal) < 4.2:
        return False
    q, p = a.points, b.points
    ends = np.linalg.norm(q[[0, -1], None]-p[None, [0, -1]], axis=2)
    gap = ends.min()
    if not 3. < gap < min(36., .06*size, len(p)+len(q)):
        return False
    i, j = np.unravel_index(ends.argmin(), ends.shape)
    left, right = q[::1 if i else -1], p[::-1 if j else 1]
    together = np.concatenate((left, right))
    if np.linalg.norm(together[-1]-together[0]) < .85*(len(together)+gap):
        return False
    axis = cv2.SVDecomp(together-together.mean(0), flags=cv2.SVD_NO_UV)[0]
    if axis[1, 0] > .66*np.sqrt(len(together)):
        return False
    bridge = np.linspace(left[-1], right[0], round(gap)+1, dtype=np.float32)
    x, y = np.rint(bridge).astype(int).T
    if not domain[y, x].all():
        return False
    whole = np.concatenate((left[:-1], bridge, right[1:]))
    return _crosses(gray, whole, a.sign)


def patterned(rgb, gray, cloth, vertical, distance, size, traces):
    """Return observed pieces only. An occluded stretch is never filled in."""
    def potential(q):
        if not max(17., .024*size) <= len(q) <= .25*size:
            return
        y, x = np.rint(q).astype(int).T[::-1]
        if not cloth[y, x].all():
            return
        d, v = distance[y, x], vertical[y, x]
        root = min(d[0], d[-1])
        if (root < .10 and d.max()-root >= .008 and
                abs(v[5:]-v[:-5]).sum()*size > .50*5*len(q)):
            return root

    raw = [(q, s, root) for q, s in traces if (root := potential(q)) is not None]
    if not 1 <= len(raw) <= 128:
        return
    # A difference of two high-pass responses suppresses broad edges. The
    # second graph is confined to the vicinity of plausible original runs.
    mid = cv2.GaussianBlur(gray, (0, 0), 1.2)
    residual = (gray-mid)-.30*(mid-cv2.GaussianBlur(gray, (0, 0), 2.6))
    arms = []
    nearby = np.zeros_like(cloth)
    for q, s, root in raw:
        arm = _arm(rgb, gray, residual, q, s)
        if arm is None:
            continue
        arms.append((arm, root))
        margin = int(min(.18*size, 140.))
        x, y = np.maximum(0, np.floor(q.min(0)-margin)).astype(int)
        r, b = np.ceil(q.max(0)+margin+1).astype(int)
        nearby[y:b, x:r] = True
    if not arms:
        return
    nearby &= cloth & (distance < .17)
    x, y, w, h = cv2.boundingRect(nearby.astype(np.uint8))
    box = np.s_[y:y+h, x:x+w]
    for q, s in stray_lines.trace(2.5*residual[box], nearby[box], 16.):
        q = q+np.float32([x, y])
        root = potential(q)
        if root is None:
            continue
        arm = _arm(rgb, gray, residual, q, s)
        if arm is not None:
            arms.append((arm, root))
    if len(arms) > 32:
        return
    selected = set()
    for i, (a, d) in enumerate(arms):
        # At a garment edge the nearest usable sample may be several
        # pixels past the root. The oriented filter spans nine pixels.
        if (d < min(.042, .025+3./size) and len(a.points) >= .055*size and
                _crosses(gray, a.points, a.sign)):
            selected.add(i)
        for j, (b, e) in enumerate(arms[:i]):
            if min(d, e) < .042 and _pair(a, b, cloth, gray, size):
                selected.update((i, j))
    for i in sorted(selected):
        yield arms[i][0]
