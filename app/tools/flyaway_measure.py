"""Measurements on independently marked paths. Do not import the detector."""
from __future__ import annotations

import cv2
import numpy as np


def _resample(points):
    t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if t[-1] <= 1. or not np.all(np.diff(t) > 0):
        raise ValueError('An annotation needs at least two distinct, ordered points')
    u = np.linspace(0., t[-1], max(3, round(t[-1])+1))
    q = np.column_stack([np.interp(u, t, a) for a in points.T]).astype(np.float32)
    tangent = np.gradient(q, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(.001, np.linalg.norm(normal, axis=1, keepdims=True))
    return float(t[-1]), q, normal


def _luma(rgb, coords):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.remap(gray, coords, None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)*255.


def _half_width(profile):
    """First half-height crossing from the marked centre, in quarter-pixel steps."""
    hit = np.flatnonzero(profile <= .5*profile[0])
    if not len(hit):
        return (len(profile)-1)*.25
    i = int(hit[0])
    return .25*(i-1+(profile[i-1]-.5*profile[0])/(profile[i-1]-profile[i]))


def describe(rgb, points, polarity):
    """Observed width includes sensor blur, resizing and subpixel interpolation."""
    length, q, normal = _resample(points)
    # Use the same independent geometry for the width, contrast and result.
    # No recentering on the output or on a candidate of either implementation.
    offsets = np.arange(-24, 25, dtype=np.float32)*.25
    samples = _luma(rgb, q[:, None]+normal[:, None]*offsets[None, :, None])
    banks = .5*(np.median(samples[:, :9], axis=1)+np.median(samples[:, -9:], axis=1))
    sign = 1. if polarity == 'dark' else -1.
    response = np.median(sign*(banks[:, None]-samples), axis=0)
    amplitude = float(response[24])
    width = None
    if amplitude > 1.:
        width = round(float(_half_width(response[24:])+_half_width(response[24::-1])), 2)
    return dict(length=round(length, 2), contrast=round(amplitude, 2), fwhm=width)


def recovery(original, automatic, reference, points, polarity):
    """How much of the marked centreline has moved close to the fixed manual edit?"""
    _, q, _ = _resample(points)
    a, b, c = (_luma(rgb, q[:, None])[:, 0] for rgb in (original, automatic, reference))
    direction = 1. if polarity == 'dark' else -1.
    gap = direction*(c-a)
    active = gap > 1.
    n = int(active.sum())
    # Unverifiable sites (a protected brush, weak or opposite-signed change)
    # cannot inflate recall. Report such marks and count them as unrecovered.
    if n < max(5, .33*len(q)):
        return dict(eligible=n, samples=len(q), recovered=None)
    good = abs(b[active]-c[active]) <= .5*gap[active]
    return dict(eligible=n, samples=len(q), recovered=round(float(good.mean()), 4))


def _bin(key, value):
    if value is None:
        return 'unknown'
    if key == 'length':
        return '<40' if value < 40 else '40..79' if value < 80 else '>=80'
    if key == 'fwhm':
        return '<2' if value < 2 else '2..<3' if value < 3 else '>=3'
    if key == 'contrast':
        return '<10' if value < 10 else '10..<20' if value < 20 else '>=20'
    return value


def by_group(rows):
    """Count targets and protected controls as instances, not area or pixels."""
    result = {}
    for key in ('all', 'length', 'fwhm', 'contrast', 'polarity', 'region'):
        groups = {}
        for row in rows:
            for role in ('remove', 'protect'):
                for path in row.get(role, {}).values():
                    name = 'all' if key == 'all' else _bin(key, path[key])
                    stats = groups.setdefault(name, dict(targets=0, hit=0, unresolved=0,
                                                         controls=0, retained=0))
                    if role == 'remove':
                        value = path['recovered']
                        stats['targets'] += 1
                        stats['unresolved'] += int(value is None)
                        stats['hit'] += int(value is not None and value >= .5)
                    else:
                        stats['controls'] += 1
                        stats['retained'] += int(path['changed'] == 0)
        result[key] = groups
    return result
