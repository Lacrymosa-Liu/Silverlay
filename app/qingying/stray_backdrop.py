"""Veto structural lines that outlive the apparent end of a flyaway."""
from __future__ import annotations

import cv2
import numpy as np


def _crossbars(strip, clear):
    """Look for transverse joints around a short upright in a regular grid."""
    clear = cv2.erode(clear.astype(np.uint8), np.ones((11, 11), np.uint8)) != 0
    mid = len(strip)//2
    clear[mid-10:mid+11] = False
    blurred = cv2.GaussianBlur(strip, (7, 7), 1.1)
    u, v = (cv2.Sobel(blurred, -1, i, 1-i, scale=.125)[clear] for i in (1, 0))
    power = u*u+v*v
    if np.count_nonzero(power > 1.) < .06*strip.size:
        return False
    # In the fitted frame, cos(2 theta) is positive across the candidate.
    # cos(4 theta) favours a grid and cancels oblique or random texture.
    denom = np.maximum(1., power)
    c = (u*u-v*v)/denom
    s = 2.*u*v/denom
    total = np.sum(power/denom)
    return c.sum() > .16*total and np.sum(c*c-s*s) > .1*total


def continues(gray, distance, background, span, points, sign, contrast):
    """Extrapolate both tips beyond the hair search area for evidence only.

    Mortar can be irregular, bend around a corner at one end and appear to
    grow out of the head. A wire can have gaps where the light changes.
    Neither should be cut off at an arbitrary distance from the hair mask.
    """
    trim = len(points)//6
    u, v, x, y = cv2.fitLine(points[trim:-trim], cv2.DIST_HUBER, 1.8, .02, .01).ravel()
    dx, dy = (points-[x, y]).T
    if np.mean(abs(dx*v-dy*u) < 3.) < .80:
        return False
    t = dx*u+dy*v
    center = .5*(t.max()+t.min())
    reach = int(np.clip(.7*span, 105., 192.))
    width = int(.5*np.ptp(t))+reach
    height = 96 if len(points) < 60 else 12
    matrix = np.float32([[u, -v, x+u*(center-width)+v*height],
                         [v, u, y+v*(center-width)-u*height]])

    def read(image, fill=0):
        return cv2.warpAffine(image, matrix, (2*width+1, 2*height+1),
                              flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

    # A continuation inside the silhouette is usually a lock or another
    # strand. Count only the part in high-confidence open background.
    strip = read(gray, -1024.)
    clear = (read(background) > 217) & (read(distance) > .15*span)
    band = cv2.blur(strip[height-12:height+13], (7, 1))
    lo, mid, hi = band[:-8], band[4:-4], band[8:]
    peak = sign*(.5*(lo+hi)-mid)
    hit = ((peak-.38*abs(lo-hi) > max(1.42, .14*contrast)) &
           (peak < 2.5*contrast) & (np.minimum(np.minimum(lo, mid), hi) >= 0) &
           clear[height-8:height+9])
    # Allow two pixels of transverse jitter along each straight ray.
    # Random texture cannot vote at a new offset every column.
    votes = cv2.dilate(hit.astype(np.uint8), np.ones((5, 1), np.uint8))
    extent = reach-4
    # Allow a ray to exit the image, but a tiny visible fragment cannot
    # supply evidence for an entire line.
    def support(tip):
        visible = np.count_nonzero(mid[8, tip] >= 0)
        rows = votes[:, tip]
        best = rows.sum(1).max()
        if len(points) < 60:
            # A subpixel change at a short tip can move the projected
            # end several pixels. Test the two neighbouring directions.
            j = np.arange(extent)
            shift = np.rint((j-.5*extent)*.024).astype(int)
            offsets = np.arange(2, 15)[:, None]
            for positions in (offsets+shift, offsets-shift):
                best = max(best, rows[positions, j].sum(1).max())
        return best/max(.67*extent, visible)

    persistence = max(support(slice(extent)), support(slice(-extent, None)))
    if persistence > .5:
        return True
    return len(points) < 60 and persistence > .18 and _crossbars(strip, clear)
