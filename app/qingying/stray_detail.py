"""A bounded second look around confirmed strands, at camera resolution.

Only the first pass supplies witnesses. A newly proposed companion cannot
lead the search out of a material or start a chain into a nearby texture.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import stray_lines, stray_textile


def _windows(fr, anchors):
    """Merge neighbouring windows on the same surface before reading pixels."""
    x0, y0, x1, y1 = fr.bounds
    gain = np.float32([(x1-x0)/fr.width, (y1-y0)/fr.height])
    margin = np.clip(.18*fr.span, 48., 196.)
    windows = []
    for line, kind in anchors:
        points = (line.points+.5)*gain-.5
        low = np.maximum(0, np.floor(points.min(0)-margin)).astype(int)
        high = np.minimum([x1-x0, y1-y0], np.ceil(points.max(0)+margin+1)).astype(int)
        for key, left, right, seeds in windows:
            if key != (kind, line.sign) or np.any(left >= high) or np.any(right <= low):
                continue
            combined = np.maximum(right, high)-np.minimum(left, low)
            if combined.max() > 1500:
                continue
            np.minimum(left, low, out=left)
            np.maximum(right, high, out=right)
            seeds.append(line)
            break
        else:
            windows.append(((kind, line.sign), low, high, [line]))
    for (kind, sign), low, high, seeds in windows:
        w, h = high-low
        scale = min(1., 1050/max(w, h), 1.9/gain.max())
        rw, rh = round(w*scale), round(h*scale)
        if min(rw, rh) < 26:
            continue
        origin = low.astype(np.float32)/gain
        step = np.float32([w/rw, h/rh])/gain
        bounds = (x0+low[0], y0+low[1], x0+high[0], y0+high[1])
        local = replace(fr, width=rw, height=rh, bounds=bounds)
        yield local, origin, step, kind, sign, seeds


def _relation(line, points, normals, domain, reach):
    # Approximate nearest tangents at a bounded number of points. A neighbour
    # may either keep pace with a seed or cross it with definite support.
    idx = np.linspace(0, len(line.points)-1, min(64, len(line.points))).astype(int)
    q = line.points[idx]
    delta = q[:, None]-points[None]
    distance = (delta*delta).sum(axis=2)
    near = distance.argmin(axis=1)
    d = np.sqrt(distance[np.arange(len(q)), near])
    if d.min() > reach or (d < 2.).mean() > .35:
        return
    aligned = abs((line.normal[idx]*normals[near]).sum(axis=1))
    adjacent = (d < reach) & (aligned > .86)
    if d.min() <= 3.:
        i = int(d.argmin())
    elif adjacent.sum() >= .18*len(q):
        i = int(np.argmin(np.where(adjacent, d, np.inf)))
    else:
        return
    # Even a disjoint secondary stroke must not be authorised across a veto.
    bridge = np.linspace(q[i], points[near[i]], int(np.ceil(d[i]*2))+2)
    x, y = np.rint(bridge).astype(int).T
    if domain[y, x].all():
        return float(d[i])


@dataclass(frozen=True)
class Window:
    gray: np.ndarray
    classes: np.ndarray
    origin: np.ndarray
    step: np.ndarray
    size: float
    kind: int
    sign: float
    points: np.ndarray
    normals: np.ndarray
    native: bool

    def mapped(self, line):
        return replace(line, points=(line.points+.5)*self.step+self.origin-.5)

    def relation(self, line, domain):
        reach = float(np.clip(.060*self.size, 15., 48.))
        return _relation(line, self.points, self.normals, domain, reach)


def _scales(source, fr, gray, anchors):
    remaining = 2_400_000
    for local, origin, step, kind, sign, seeds in _windows(fr, anchors):
        if local.width*local.height > remaining:
            continue
        remaining -= local.width*local.height
        raw = cv2.cvtColor(local.photo(source), cv2.COLOR_RGB2GRAY)*255.
        yield raw, origin, step, local.unit, kind, sign, seeds, True
        if step.mean() < .94:
            # Integrate over a slightly wider support, on the *same* grid
            # used by the main analysis, for weak ridges broken by noise.
            a, b = np.floor(origin).astype(int)
            c, d = np.ceil(origin+step*[local.width, local.height]).astype(int)
            yield (gray[b:d, a:c], np.float32([a, b]), np.ones(2, np.float32),
                   fr.unit, kind, sign, seeds, False)


def _profiles(raw, xy, sign, textile):
    covered = False
    for line in stray_lines.profiles(raw, xy, sign):
        covered |= len(line.points) >= .85*len(xy)
        yield line
    if textile and not covered and 20 <= len(xy) <= 180:
        compact = stray_textile.compact(raw, xy, sign)
        if compact is not None:
            yield compact


def windows(source, fr, material, anchors, gray, *, finer_only=False, checkpoint=lambda: None):
    """Read and map each camera window once for all supported scales."""
    if not 1 <= len(anchors) <= 24:
        return
    for raw, origin, step, size, kind, sign, seeds, native in _scales(source, fr, gray, anchors):
        if finer_only and step.mean() >= .94:
            continue
        checkpoint()
        x, y = (np.minimum(bound-1, ((np.arange(n)+.5)*s+a).astype(int))
                for n, bound, s, a in zip(raw.shape[::-1], material.shape[::-1], step, origin))
        classes = material[np.ix_(y, x)]
        points = (np.concatenate([p.points for p in seeds])+.5-origin)/step-.5
        normals = np.concatenate([p.normal for p in seeds])
        stride = max(1, len(points)//900)
        yield Window(raw, classes, origin, step, size, kind, sign,
                     points[::stride], normals[::stride], native)


def neighbours(window, *, garment=None):
    domain = window.classes == window.kind
    for xy, polarity in stray_lines.trace(window.gray, domain, 19.):
        if window.sign != polarity:
            continue
        for line in _profiles(window.gray, xy, polarity, garment == window.kind):
            if (line.contrast < 4.8 or line.sigma > 1.5 or
                    line.skew > .56*line.contrast or line.grain > 3.5):
                continue
            distance = window.relation(line, domain)
            if distance is not None:
                yield window.kind, window.mapped(line), float(window.step.mean()), distance


def companions(source, fr, material, anchors, gray, *, finer_only=False, garment=None,
               checkpoint=lambda: None):
    """Yield the original profile and its mapping to the analysis frame."""
    for window in windows(source, fr, material, anchors, gray,
                          finer_only=finer_only, checkpoint=checkpoint):
        yield from neighbours(window, garment=garment)


def distinct(paths, shape, *, existing=()):
    """Keep earlier confirmed paths, then prefer the longer observation."""
    if not paths:
        return
    if len(paths) < 2 and not existing:
        yield from paths
        return
    drawn = np.zeros(shape, np.uint8)
    planes = {}
    ordered = sorted(paths, key=lambda p: np.ptp(p.points, axis=0).max(), reverse=True)
    for i, path in enumerate((*existing, *ordered)):
        key = path.material, path.sign
        flag = planes.setdefault(key, 1 << len(planes))
        q = np.rint(path.points).astype(np.int32)
        if i >= len(existing) and np.mean((drawn[q[:, 1], q[:, 0]] & flag) > 0) > .70:
            continue
        x, y = q.min(0)-2
        a, b = q.max(0)+3
        region = drawn[max(0, y):b, max(0, x):a]
        mark = np.zeros_like(region)
        local = q-np.int32([max(0, x), max(0, y)])
        cv2.polylines(mark, [local], False, flag, 2)
        region |= mark
        if i >= len(existing):
            yield path
