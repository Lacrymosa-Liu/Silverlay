"""Face-local removal of isolated dark or bright hairs on a person.

Find paths on a bounded, ungraded source view. Only their narrow footprints
are reconstructed on the current render, using donors of the same material.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from . import (hair_masks, hair_view as view, stray_detail, stray_follow, stray_links,
               stray_lines, stray_restore, stray_shoulder, stray_tangle, stray_textile, stray_wisp)
from .portrait import _LEFT_BROW, _RIGHT_BROW, _LEFT_EYE, _RIGHT_EYE, _LIPS, _LOWER_NOSE, _OVAL

_FACE, _BODY, _CLOTH, _POSSIBLE_BODY = 1, 2, 3, 4
_TEMPLE, _TEMPLE_BANK = 5, 6


class _NoSegmentation(Exception):
    """Transient failures must not be cached as a finished inspection."""


@dataclass(frozen=True)
class _Path:
    points: np.ndarray
    strength: np.ndarray
    radius: float
    sign: float
    material: int
    anchored: bool = True
    fabric: np.ndarray | None = None


def _allowed(source, fr, face, others):
    try:
        stack = view.segmentation_map(source)
    except (OSError, ImportError, RuntimeError, ValueError, cv2.error) as error:
        raise _NoSegmentation from error
    hair = fr.sample(stack, 1)
    skin = fr.sample(stack, 3)
    body = fr.sample(stack, 2)
    fabric = fr.sample(stack, 4)
    accessory = fr.sample(stack, 5)
    xx, yy = fr.grid()
    ax = abs(xx)
    size = fr.unit
    if np.count_nonzero((hair > 127) & (ax < .85) & (yy < .4)) < .003*size**2:
        return
    # Compute the standard union guard at a bounded scale as well as the
    # wider, roll-aware exclusion around this sitter's eyes and expression.
    scale = min(1., 1280/max(fr.h, fr.w))
    shape = (max(1, round(fr.h*scale)), max(1, round(fr.w*scale)))
    protected, status = hair_masks.face_protect_mask(shape, [face, *others])
    if status != 'ok':
        return
    guard = fr.sample(protected) | view.avoid(fr, source, face, others)
    xy = fr.local(face['landmarks'])
    oval = np.zeros_like(guard)
    cv2.fillPoly(oval, [np.rint(xy[_OVAL]).astype(np.int32)], 1)
    for ids, margin in ((_LEFT_EYE, .056), (_RIGHT_EYE, .056),
                        (_LEFT_BROW, .024), (_RIGHT_BROW, .024),
                        (_LIPS, .054), (_LOWER_NOSE, .053)):
        hull = cv2.convexHull(np.rint(xy[ids]).astype(np.int32))
        if cv2.contourArea(hull) < size**2*.0001:
            return
        cv2.fillConvexPoly(guard, hull, 255)
        cv2.polylines(guard, [hull], True, 255, max(3, round(2*margin*size)))

    dist = cv2.distanceTransform(np.uint8(hair <= 113), cv2.DIST_L2, 3)/size
    top = ((yy < -.066) | ((ax < .091) & (yy < .012))) & (yy > -.73) & (ax < .46)
    cheek = ((oval > 0) & (yy > .075) & (yy < .56) &
             (ax > .145+np.maximum(0., yy-.23)*.43))
    below = (oval == 0) & (yy > .55) & (yy < 2.16) & (ax < 1.14)
    bare = (hair < 68) & (accessory < 30) & (fabric < 16)
    material = np.zeros_like(guard)
    material[bare & (skin > 145) & (top | cheek)] = _FACE
    # A weak boundary sample may corroborate the colour of a bank, never
    # start a trace or receive ink. The outer temple needs a nearby,
    # independent forehead strand before any new centre is usable.
    temple = ((ax >= .46) & (ax < .55) & (yy < -.16) & (yy > -.64) &
              (dist < .13) & (accessory < 30) & (fabric < 16))
    material[temple & (skin > 120) & (hair < 86)] = _TEMPLE_BANK
    material[temple & bare & (skin > 145)] = _TEMPLE
    # A shadow can briefly lower skin probability. This band cannot start
    # a trace. Only a verified two-ended bridge can authorise edits in it.
    material[bare & below & (body > 150) & (body > hair*2.5)] = _POSSIBLE_BODY
    material[bare & below & (body > 187)] = _BODY
    # A thin blond tip is often mixed with a dark garment in the low
    # resolution segmentation. Require evidence of that garment and exclude
    # jewellery, lapels against skin and gaps exposing the backdrop.
    # Search far enough to see the end of a tip. A valid *path* must still
    # begin very close to the hair, as checked separately in _candidate.
    cloth = (below & (dist < .52) & (fabric > 96) & (hair < 147) &
             (body < 34) & (skin < 30) & (accessory < 18) & (fr.sample(stack, 0) < 32))
    material[cloth] = _CLOTH
    material[guard > 0] = 0
    material[:6] = material[-6:] = 0
    material[:, :6] = material[:, -6:] = 0
    return (material, xx, yy, dist), stack, protected


def _within_fringe(gray, line, size):
    """Look for other strands running down both sides of the same lock.

    Straighten the surrounding strip and integrate *along* the proposed
    strand. Skin grain loses coherence while adjacent filaments survive.
    A single crossing or a lock on one side can still leave an open bank.
    """
    reach = int(np.clip(round(.08*size), 50, 64))
    z = np.arange(reach+1)
    strip = stray_lines.sample(gray, line.points, line.normal, np.r_[-z, z])
    banks = cv2.GaussianBlur(strip, (1, 17), 3., borderType=cv2.BORDER_REPLICATE)
    full = banks.reshape(len(line.points), 2, -1)
    banks = full[:, :, 5:]
    across = np.median(abs(np.diff(banks, axis=2)).mean(2), axis=0)
    along = np.median(abs(np.diff(banks, axis=0)).mean(2), axis=0)
    relief = line.sign*(np.median(banks, axis=2, keepdims=True)-banks)
    neighbour = np.median(relief.max(axis=2), axis=0)
    if np.all((across > 1.55) & (across > 1.7*(along+.2)) &
              (neighbour > max(9., .27*line.contrast))):
        return True
    # Preserve the outermost strand too if several narrow companions
    # persist on one side for at least half the run.
    center = full[:, :, 4:-4]
    response = np.minimum(line.sign*(full[:, :, 8:]-center),
                          line.sign*(full[:, :, :-8]-center))
    mid = response[:, :, 1:-1]
    peaks = (mid >= response[:, :, :-2]) & (mid > response[:, :, 2:])
    peers = peaks & (mid > max(4., .25*line.contrast))
    close = peers[:, :, :11].any(axis=2).mean(axis=0)
    return np.any((np.median(peers.sum(2), axis=0) >= 3) & (close > .5))


def _crosses_eye(gray, line, vertical, eyes, size):
    """Do not leave the eye half of a styled strand dangling on a cheek.

    Test the measured trajectory *past* the cheek limit. This probe can
    only reject a stroke. Never use an eye pixel to reconstruct the cheek.
    """
    q = line.points
    x, y = np.rint(q[[0, -1]]).astype(int).T
    v = vertical[y, x]
    if v.min() < .05 or v.min() > .2:
        return False
    if v[1] < v[0]:
        q = q[::-1]
    direction = q[0]-q[min(15, len(q)-1)]
    span = np.linalg.norm(direction)
    if span < 4.:
        return False
    direction /= span
    normal = np.float32([-direction[1], direction[0]])
    eye = eyes[np.argmin(np.linalg.norm(eyes.mean(1)-q[0], axis=1))]-q[0]
    along = np.median(eye@direction)
    cross = eye@normal
    if (not .035*size < along < .165*size
            or cross.min() > .026*size or cross.max() < -.026*size):
        return False
    t = np.arange(1, max(10, round(along)), dtype=np.float32)
    base = q[0]+t[:, None]*direction
    offsets = np.arange(-14, 15, dtype=np.float32)
    strip = line.sign*stray_lines.sample(gray, base, np.broadcast_to(normal, base.shape), offsets)
    power = np.minimum(strip[:, 6:], strip[:, :-6])-strip[:, 3:-3]
    # Permit mild curvature but require evidence right from the endpoint,
    # so a nearby eyelash cannot veto an unrelated isolated cheek hair.
    corridor = abs(offsets[3:-3]) <= 2.+.125*t[:, None]
    supported = ((power > 2.) & corridor).any(1)
    return supported[:max(6, round(.044*size))].mean() > .65 and supported.mean() > .63


def _candidate(line, masks, size, rgb, gray):
    """Test location, hair attachment and both flanks over an entire arc."""
    material, xx, yy, dist = masks
    q = line.points
    y, x = np.rint(q).astype(int).T[::-1]
    kind = int(material[y[len(y)//2], x[len(x)//2]])
    if kind not in (_FACE, _BODY, _CLOTH) or not np.all(material[y, x] == kind):
        return
    u, v = xx[y, x], yy[y, x]
    cx, cy = float(u.mean()), float(v.mean())
    length = len(q)/size
    near = float(dist[y, x].min())
    vertical = float(np.abs(np.diff(v)).sum()/length)
    contrast = line.contrast
    anchored = True
    if (line.skew > max(5., .45*contrast) or line.variation > max(2.8, .24*contrast)
            or line.sigma > 2.06 or line.signal < 2.05):
        return
    if kind == _FACE and cy < .05:
        # Suppress horizontal forehead creases and short paths within
        # bangs. A longer isolated filament may enter from outside the crop.
        if (vertical < .45 or length < .085 or (near < .03 and length < .13)
                or (near > .14 and length < .19)
                or (length < .18 and line.signal < 3.)
                or (length < .20 and near < .03 and line.variation > 3.6)
                or _within_fringe(gray, line, size)):
            return
    elif kind == _FACE:
        if (near > .15 or length < .12 or cy < .145 or line.signal < 2.65
                or (vertical > .77 and cy > .33) or (cy < .24 and vertical < .56)):
            return
    elif kind == _BODY:
        # Avoid neck folds, necklaces and the shadow under the chin.
        if (length < .105 or line.signal < 2.65
                or (line.sigma > 1.45 and line.signal < 4.)
                or (abs(cx) < .34 and vertical < .45 and length < .24)):
            return
        anchored = near <= .12 or length >= .36
    else:
        # Loose tips lying on a garment have the strongest anchor requirement.
        root = min(dist[y[0], x[0]], dist[y[-1], x[-1]])
        if (root > .046 or line.signal < 3.5 or line.grain > 2.6 or
                line.sigma > 1.65 or contrast < 7. or vertical < .50 or
                (line.sigma > 1.35 and line.signal < 4.5) or
                (line.sign > 0 and (length < .11 or near > .034))):
            return
    return _stroke(line, material, size, rgb, gray, kind, anchored)


def _companion(line, masks, size, rgb, gray, kind, pixel, distance):
    """Use local agreement in place of length only for close, thin neighbours."""
    material, _, yy, dist = masks
    y, x = np.rint(line.points).astype(int).T[::-1]
    if not np.all(material[y, x] == kind):
        return
    v = yy[y, x]
    length = len(v)*pixel/size
    near = float(dist[y, x].min())
    vertical = abs(v[5:]-v[:-5]).sum()/(5*length)
    if line.skew > max(3., .5*line.contrast) or line.variation > max(2.4, .24*line.contrast):
        return
    if kind == _CLOTH:
        root = min(dist[y[0], x[0]], dist[y[-1], x[-1]])
        if (length < .03 or root > .05 or vertical < .5 or line.grain > 2.6
                or line.signal < 2.6 or line.contrast < 7.
                or distance*pixel > .034*size
                or (line.sign > 0 and (line.signal < 4. or length < .085))):
            return
    elif kind == _BODY:
        if (length < .032 or near > .12 or line.signal < 2.5 or line.sigma > 1.4
                or line.contrast < 5.1 or (vertical < .45 and line.signal < 4.)
                or (distance > .75*len(v) and (line.sigma > 1.05 or line.skew > .4*line.contrast))):
            return
    elif v.mean() < .05:
        if (length < .025 or near > .15 or line.signal < 2. or line.sigma > 1.14
                or vertical < .55 or distance*pixel > .045*size
                or _within_fringe(gray, line, size)):
            return
    elif (length < .038 or near > .16 or v.mean() < .145
          or (line.signal < 2. and (length < .12 or line.sigma > 1. or line.skew > .4*line.contrast))
          or line.sigma > 1.18 or vertical < .47):
        return
    return _stroke(line, material, size, rgb, gray, kind, True, pixel)


def _cheek_crossing(window, line, masks, size, eyes):
    """Distinguish an oblique strand on the outer cheek from an eyelid fold.

    Only a narrow, dark, native-resolution ridge can qualify. It must cross
    an independently established strand well below the eyes. A nearby or
    nearly parallel segment, the temple corridor and fringes do not count.
    """
    if (eyes is None or line.sign <= 0 or line.sigma > 1. or line.signal < 2.8 or
            line.contrast < 7. or line.reliable.mean() < .85 or
            len(line.points) < max(40., .10*window.size)):
        return False
    q = line.points
    material, xx, yy, _ = masks
    x, y = np.rint(q).astype(int).T
    v = yy[y, x]
    if (not (material[y, x] == _FACE).all() or v.min() < .065 or v.max() < .16 or
            abs(xx[y, x].mean()) < .27 or np.ptp(v) < .075):
        return False
    eye = eyes.reshape(-1, 2)
    if np.linalg.norm(q[:, None]-eye[None], axis=2).min() < .11*size:
        return False
    # Only measure the interior of the candidate. The anchor list is
    # sampled at the camera pitch, before mapping back to the face frame.
    t = len(q)//5
    ids = np.flatnonzero(v[t:-t] >= .145)+t
    if not len(ids):
        return False
    ids = ids[::max(1, len(ids)//64)]
    local = (q[ids]+.5-window.origin)/window.step-.5
    delta = local[:, None]-window.points[None]
    d2 = (delta*delta).sum(2)
    i, j = np.unravel_index(d2.argmin(), d2.shape)
    return d2[i, j] <= 2.25 and abs(line.normal[ids[i]] @ window.normals[j]) < .75


def _wisps(window, masks, size, rgb, gray, eyes=None):
    kind = window.kind
    if kind not in (_FACE, _BODY) or not window.native:
        return
    material, xx, yy, dist = masks
    pixel = float(window.step.mean())
    permit = window.classes == kind
    # A shadow can be evidence of a line continuing, but the body stroke
    # will be trimmed back to an uninterrupted stretch of certain skin.
    permit |= window.classes == (_TEMPLE if kind == _FACE else _POSSIBLE_BODY)
    for line in stray_wisp.nearby(window, permit):
        q = line.points
        y, x = np.rint(q).astype(int).T[::-1]
        if dist[y, x].min() > .15:
            continue
        v = yy[y, x]
        vertical = np.mean(abs(v[5:]-v[:-5]))*size/(5*pixel)
        if kind == _FACE:
            if v.mean() < .05:
                if vertical < .58 or _within_fringe(gray, line, size):
                    continue
            elif vertical < .50:
                continue
            elif v.mean() < .16 and not _cheek_crossing(window, line, masks, size, eyes):
                continue
        elif (abs(xx[y, x].mean()) < .30 and vertical < .50) or (
                vertical < .45 and line.contrast < 9.):
            continue
        colors = stray_lines.sample(rgb, q, line.normal, [-2.15*pixel, 0., 2.15*pixel])
        change = line.sign*(.5*(colors[:, 0]+colors[:, 2])-colors[:, 1])*255.
        channels = np.median(change, axis=0)
        if channels.min() < .35*line.contrast or np.ptp(channels) > .38*line.contrast:
            continue
        path = _stroke(line, material, size, rgb, gray, kind, True, pixel, trim=True, wisp=True)
        if path is not None:
            yield path


def _stroke(line, material, size, rgb, gray, kind, anchored, pixel=1., *,
            trim=False, wisp=False, extended=False):
    q, contrast = line.points, line.contrast
    radius = float(np.clip(2.7*line.sigma+.40+1.2*line.halo, 2.1, 6.))*pixel
    temple = wisp and kind == _FACE
    if wisp:
        # A full-size brush on a thin, low-contrast peak removes adjacent
        # pores. Reserve more space for halos on high-contrast filaments.
        visible = np.clip((contrast-20.)/30., 0., 1.)
        radius = float(max(1.85, 2.4*line.sigma+.5*visible))*pixel
    step = max(3.8*pixel, radius+pixel)
    if extended:
        # Match the verified inner banks at the mixed root, outside the
        # brush radius. A more distant sample may be on the next strand.
        step = max(3.2, radius+.5)
    limit = np.array(material.shape[::-1])-1
    left = np.clip(np.rint(q+step*line.normal).astype(int), 0, limit)
    right = np.clip(np.rint(q-step*line.normal).astype(int), 0, limit)

    def valid(points):
        codes = material[points[:, 1], points[:, 0]]
        if temple:
            return (codes == kind) | (codes == _TEMPLE) | (codes == _TEMPLE_BANK)
        return codes == kind

    banks = valid(left) & valid(right)
    reliable = line.reliable
    if trim:
        # A bundle can cover one bank at the root. Require an uninterrupted
        # exposed part and taper inside it, never into the obscured region.
        x, y = np.rint(q).astype(int).T
        same = material[y, x] == kind
        if temple:
            same |= material[y, x] == _TEMPLE
        ok = np.flatnonzero(banks & same)
        ok = max(np.split(ok, np.flatnonzero(np.diff(ok) > 1)+1), key=len)
        minimum = max(16, .64*len(q))
        if wisp and kind == _CLOTH and len(q) < 32 and line.signal > 6.5:
            # Only the visible part of a witnessed tip. Its hidden base
            # cannot supply a donor or receive a dab.
            minimum = max(9, .49*len(q))
        if len(ok) < minimum:
            return
        q, left, right, reliable, banks = (a[ok] for a in (q, left, right, reliable, banks))
    if kind == _CLOTH:
        # Paired tips were checked along their entire measured length before
        # trimming. A 9-pixel crop alone cannot establish a persistent pattern.
        if not wisp and stray_textile.repeated(gray, q, line.sign):
            return
        part = stray_textile.exposed(rgb, gray, q, line.sign)
        if part is None:
            return
        q, left, right, reliable, banks = (a[part] for a in (q, left, right, reliable, banks))
    if banks.mean() < .78:
        return
    delta = (rgb[left[:, 1], left[:, 0]]-rgb[right[:, 1], right[:, 0]])*255.
    # Luminance alone misses a colour boundary with equal brightness.
    if (np.median(np.ptp(delta, axis=1)) > max(11., contrast*.44) and
            np.ptp(np.median(delta, axis=0)) > max(7., contrast*.32)):
        if (not extended or np.ptp(np.median(delta, axis=0)) > .65*contrast
                or not stray_shoulder._narrow(rgb, gray, q, stray_lines.normals(q, 2.4), contrast)):
            return
    # Taper at a bundle or a veto. A short crossing can be bridged only
    # inside the same material. Never use the coarse segmentation as ink.
    trust = cv2.GaussianBlur(reliable.astype(np.float32)[:, None], (1, 17), 3.).ravel()
    distance = np.minimum(np.arange(len(q)), np.arange(len(q))[::-1])
    taper = max(4., min(.15*len(q), .017*size/pixel))
    if wisp:
        taper = max(2.6, min(taper, .105*len(q)))
    fade = view.smooth((distance+1.)/taper)
    weight = (fade*banks*(.83+.17*trust)).astype(np.float32)
    return _Path(q, weight, radius, line.sign, kind, anchored)


def _connect(paths, material, gray, size):
    """Continue two established runs across a smooth lighting transition."""
    # Long gaps are particularly unsafe in dense hair. Limit them to two
    # independently accepted curves with compatible directions and widths.
    chosen = {i for i, p in enumerate(paths) if p.anchored}
    if not chosen or len(paths) > 32:
        return tuple(p for p in paths if p.anchored), len(chosen)
    links = []
    for i, a in enumerate(paths):
        for j, b in enumerate(paths[:i]):
            if (not (a.anchored or b.anchored) or a.sign != b.sign or a.material != b.material or
                    max(a.radius, b.radius) > 1.5*min(a.radius, b.radius)):
                continue
            for start in (1, -1):
                for end in (1, -1):
                    u, v = a.points[::start], b.points[::end]
                    d = np.linalg.norm(u[0]-v[0])
                    if not 3. < d < min(66., .10*size, .58*min(len(u), len(v))):
                        continue
                    ta, tb = u[0]-u[12], v[0]-v[12]
                    ta = ta/max(1., np.linalg.norm(ta))
                    tb = tb/max(1., np.linalg.norm(tb))
                    direction = (v[0]-u[0])/d
                    if min(ta @ direction, -tb @ direction) < .97:
                        continue
                    t = np.linspace(0., 1., math.ceil(d)+1, dtype=np.float32)[:, None]
                    q = (u[0]+(v[0]-u[0])*t*t*(3.-2.*t) +
                         d*(ta*(1.-t)+tb*t)*t*(1.-t))
                    normal = np.column_stack((-np.gradient(q[:, 1]), np.gradient(q[:, 0])))
                    normal /= np.maximum(.1, np.linalg.norm(normal, axis=1, keepdims=True))
                    r = .5*(a.radius+b.radius)
                    margin = math.ceil(2.*r+2.)
                    x, y = np.maximum(0, np.floor(q.min(0)-margin)).astype(int)
                    w, h = np.ceil(q.max(0)+margin+1).astype(int)
                    zone = material[y:h, x:w]
                    strip = np.zeros_like(zone)
                    path = np.rint(q-[x, y]).astype(np.int32)
                    cv2.polylines(strip, [path], False, 1, math.ceil(2.*r+2.))
                    same = zone == a.material
                    if a.material == _BODY:
                        same |= zone == _POSSIBLE_BODY
                    if not np.all(same[strip > 0]):
                        continue
                    left, center, right = stray_lines.sample(gray, q, normal, [-r, 0., r]).T
                    signed = a.sign*(.5*(left+right)-center)
                    if (np.mean(signed > 2.) < .82 or
                            np.mean(signed-.5*abs(left-right) > 1.) < .58):
                        continue
                    links.append((d, (i, start), (j, end), q, r, zone, path))
    used = set()
    bridges = []
    for _, left, right, q, r, zone, pixels in sorted(links, key=lambda pair: pair[0]):
        if left in used or right in used:
            continue
        for i, step in (left, right):
            used.add((i, step))
            chosen.add(i)
            path = paths[i]
            n = max(4, math.ceil(.017*size))
            path.strength[::step][:n] = .98
        if path.material == _BODY:
            corridor = np.zeros_like(zone)
            cv2.polylines(corridor, [pixels], False, 1, math.ceil(4.*r))
            zone[(zone == _POSSIBLE_BODY) & (corridor > 0)] = _BODY
        bridges.append(_Path(q, np.full(len(q), .98, np.float32), r, path.sign, path.material))
    return tuple([paths[i] for i in sorted(chosen)] + bridges), max(1, len(chosen)-len(bridges))


def _follow(active, evidence, masks, size, rgb, gray):
    material, _, yy, _ = masks
    if len(active) > 36:
        return
    areas = {}
    for path in active:
        found = evidence.get(id(path))
        if found is None:
            continue
        line, pixel = found
        kind = path.material
        if kind not in areas:
            areas[kind] = material == kind
        limit = int(min(132, .18*size, 36+len(line.points)*pixel))
        for direction, q, normal, good in stray_follow.follow(gray, areas[kind], line, pixel, limit):
            new = replace(line, points=q, normal=normal, reliable=good)
            y, x = np.rint(q).astype(int).T[::-1]
            if kind == _FACE and yy[y, x].mean() < .05 and _within_fringe(gray, new, size):
                continue
            tail = _stroke(new, material, size, rgb, gray, kind, True, pixel)
            if tail is None or not tail.strength[0]:
                continue
            for weights in (path.strength[::-direction], tail.strength):
                n = max(4, math.ceil(min(.15*len(weights), .017*size/pixel)))
                head = weights[:n]
                head[head > 0.] = .96
            yield tail


def _shield_glints(rgb, gray, material, paths, size, stable=None):
    """Protect glinting chains, retaining both exposed sides of a hair."""
    nearby = [p.points for p in paths if p.material in (_BODY, _CLOTH)]
    if not nearby:
        return
    n = int(np.clip(round(.012*size), 4, 10))
    low = np.min([q.min(0) for q in nearby], axis=0)
    high = np.max([q.max(0) for q in nearby], axis=0)
    left, top = np.maximum(0, np.floor(low-11*n)).astype(int)
    right, bottom = np.ceil(high+11*n+1).astype(int)
    box = np.s_[top:bottom, left:right]
    tone, labels = gray[box], material[box]
    distance = stray_links.distance(rgb[box], tone, (labels == _BODY) | (labels == _CLOTH), n)
    if distance is None:
        return
    # Exclude links on the common source grid for all output sizes, both
    # from the ink and the donor set. Fade whole transverse sections.
    if stable is not None:
        # A colour-verified donor corridor still stops at least one
        # local halo unit away from the estimated highlight centre.
        labels[(distance < 1.8) & ((stable[box] == 0) | (distance < 1.))] = 0
    else:
        labels[distance < 1.8] = 0
    for path in paths:
        if path.material in (_BODY, _CLOTH):
            x, y = np.rint(path.points).astype(int).T
            d = distance[y-top, x-left]
            fade = view.smooth((d-2.)/1.45)
            if stable is not None and path.fabric is not None:
                support = view.smooth((path.fabric-.54)/.22)
                fade = np.maximum(fade, support*view.smooth((d-1.)/.53))
            path.strength[:] *= fade


def _tangles(rgb, gray, masks, size):
    material, xx, yy, distance = masks
    body, shadow = material == _BODY, material == _POSSIBLE_BODY
    seeds = []
    for line in stray_tangle.pairs(rgb, gray, body, shadow, xx, yy, distance, size):
        local, pixels = material, None
        reach = max(3.8, 2.4*line.sigma+1.5)
        gap = stray_tangle.bridge(line, body, shadow, size, reach)
        if gap is not None:
            local = material.copy()
            q = np.rint(line.points[gap]).astype(np.int32)
            corridor = np.zeros_like(material)
            cv2.polylines(corridor, [q], False, 1, math.ceil(4*reach))
            pixels = np.nonzero((corridor > 0) & shadow)
            local[pixels] = _BODY
        path = _stroke(line, local, size, rgb, gray, _BODY, True, trim=True, wisp=True)
        if path is not None:
            start = np.argmin(np.linalg.norm(line.points-path.points[0], axis=1))
            section = slice(start, start+len(path.points))
            seeds.append(replace(line, points=path.points, normal=line.normal[section],
                                 reliable=line.reliable[section]))
            yield path, pixels
    for line in stray_tangle.branches(rgb, gray, body, seeds, size):
        path = _stroke(line, material, size, rgb, gray, _BODY, True, trim=True, wisp=True)
        if path is not None:
            yield path, None


def _additional(tangles, active, material, gray, size):
    """Neither re-ink a primary path nor erase a neighbouring skin mark."""
    paired = tuple(stray_detail.distinct([p for p, _ in tangles], material.shape, existing=active))
    if not paired:
        return ()
    found = stray_tangle.spots(gray, np.concatenate([p.points for p in paired]), size)
    if found is not None:
        box, clearance = found
        for path in paired:
            x, y = np.rint(path.points).astype(int).T
            d = clearance[y-box[0].start, x-box[1].start]
            path.strength[:] *= view.smooth((d-2.6)/1.3)
        paired = tuple(p for p in paired if p.strength.any())
    for p, pixels in tangles:
        if pixels is not None and any(path is p for path in paired):
            material[pixels] = _BODY
    return paired


def _central(source, fr, masks, face):
    material = masks[0]
    if not material.any():
        return
    rgb = fr.photo(source)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)*255.
    eyes = fr.local(face['landmarks'])[[_LEFT_EYE, _RIGHT_EYE]]
    paths, anchors, evidence, tips = [], [], {}, []
    domain = (material >= _FACE) & (material <= _CLOTH)
    cloth = material == _CLOTH
    textile = []
    main = max(31., fr.unit*.05)
    short = max(19., fr.unit*.026) if cloth.any() else main
    for xy, sign, supported in stray_lines.measured_traces(gray, domain, short):
        profile = stray_lines.profile(gray, xy, sign) if supported >= main else None
        if profile is not None:
            path = _candidate(profile, masks, fr.unit, rgb, gray)
            if path is not None:
                if path.material == _FACE and _crosses_eye(gray, profile, masks[2], eyes, fr.unit):
                    continue
                if len(path.points) != len(profile.points):
                    # A bank transition cut this run. Neither connect to
                    # another run nor follow it back across the boundary.
                    tips.append(path)
                    continue
                paths.append(path)
                if path.anchored:
                    anchors.append((profile, path.material))
                    evidence[id(path)] = profile, 1.
                continue
        # This shorter branch cannot start a bridge, trigger a second
        # search window or change the minimum on skin.
        x, y = np.rint(xy[0]).astype(int)
        if not cloth[y, x]:
            continue
        textile.append((xy, sign))
        tip = stray_textile.rooted(rgb, gray, cloth, masks[2], masks[3], fr.unit, xy, sign)
        if tip is not None:
            path = _stroke(tip, material, fr.unit, rgb, gray, _CLOTH, True, trim=True)
            if path is not None:
                tips.append(path)
    for line in stray_textile.patterned(rgb, gray, cloth, masks[2], masks[3], fr.unit, textile):
        path = _stroke(line, material, fr.unit, rgb, gray, _CLOTH, True, trim=True)
        if path is not None:
            tips.append(path)
    active, count = _connect(paths, material, gray, fr.unit)
    extra = tips if len(tips) <= 24 else []
    tangles = list(_tangles(rgb, gray, masks, fr.unit))
    if not active and not extra and not tangles:
        return
    wisps = []
    for window in stray_detail.windows(source, fr, material, anchors, gray):
        for kind, line, pixel, distance in stray_detail.neighbours(window, garment=_CLOTH):
            path = _companion(line, masks, fr.unit, rgb, gray, kind, pixel, distance)
            if path is not None:
                if kind == _FACE and _crosses_eye(gray, line, masks[2], eyes, fr.unit):
                    continue
                extra.append(path)
                if len(path.points) == len(line.points):
                    evidence[id(path)] = line, pixel
        for path in _wisps(window, masks, fr.unit, rgb, gray, eyes):
            if path.material != _FACE or not _crosses_eye(gray, path, masks[2], eyes, fr.unit):
                wisps.append(path)
    if extra:
        distinct = tuple(stray_detail.distinct(extra, material.shape))
        active += distinct
        count += len(distinct)
    active += tuple(_follow(active, evidence, masks, fr.unit, rgb, gray))
    if len(wisps) > 24:
        wisps.clear()
    additions = tuple(stray_detail.distinct(wisps, material.shape, existing=active))
    active += additions
    count += len(additions)
    paired = _additional(tangles, active, material, gray, fr.unit)
    active += paired
    count += len(paired)
    if not active:
        return
    # Open only a donor corridor around verified temple runs, after all
    # tracking. A bank alone never grants permission to edit or to extend.
    for path in additions:
        if path.material != _FACE:
            continue
        q = np.rint(path.points).astype(np.int32)
        x, y = q.T
        if not np.any(material[y, x] == _TEMPLE):
            continue
        corridor = np.zeros_like(material)
        cv2.polylines(corridor, [q], False, 1, math.ceil(path.radius*5.))
        material[(material == _TEMPLE) & (corridor > 0)] = _FACE
    _shield_glints(rgb, gray, material, active, fr.unit)
    material.flags.writeable = False
    return fr, material, active, count


def _exposed_tip(path, material):
    """Do not punch isolated holes in a largely protected strand."""
    x, y = np.rint(path.points).astype(int).T
    core = np.flatnonzero((material[y, x] == _CLOTH) & (path.strength > .35))
    spans = np.split(core, np.flatnonzero(np.diff(core) > 1)+1)
    return max(map(len, spans)) >= min(34., len(x)/3.)


def _shoulder(fr, rgb, gray, cloth, distance, mixed, existing):
    material = np.uint8(cloth)*_CLOTH
    tips = []
    permitted = mixed_material = corridor = None
    for line, confirmed in stray_shoulder.paired(rgb, gray, cloth, distance, fr.unit):
        if permitted is None:
            edge = cv2.distanceTransform(np.uint8(~cloth), cv2.DIST_L2, 5)
            permitted = cloth | (mixed & (edge < .022*fr.unit))
            mixed_material = np.uint8(permitted)*_CLOTH
            corridor = np.zeros_like(material)
        longer = stray_shoulder.extend(line, rgb, gray, cloth, distance, permitted, fr.unit)
        if longer is not None:
            path = _stroke(longer, mixed_material, fr.unit, rgb, gray, _CLOTH, True,
                           trim=True, wisp=True, extended=True)
            if path is not None and len(path.points) > len(line.points):
                q = np.rint(path.points).astype(np.int32)
                cv2.polylines(corridor, [q], False, 1, math.ceil(path.radius*5.))
                tips.append(path)
                continue
        path = _stroke(line, material, fr.unit, rgb, gray, _CLOTH, True, trim=True, wisp=True)
        if path is not None:
            if confirmed and line.signal >= 5.3:
                # Only a reacquired tip can lie entirely beyond the
                # original search band. Both banks must remain clear.
                x, y = np.rint(line.points).astype(int).T
                across = distance[y, x].min() >= stray_shoulder.INNER_LIMIT
                fabric = stray_shoulder.cloth_evidence(rgb, path, across=across)
                path = replace(path, fabric=fabric)
            tips.append(path)
    if not tips:
        return
    material[(corridor > 0) & permitted] = _CLOTH
    # The main pass has precedence. Exclude its centres and donor edges
    # from this search on the original (not a previously retouched) shot.
    for region, _, paths, _ in existing:
        x, y, u, v = region.bounds
        px = np.float32([(u-x)/region.width, (v-y)/region.height])
        for p in paths:
            if p.material == _CLOTH:
                q = (p.points+.5)*px+np.float32([x, y])-.5
                q = fr.local(q/np.float32([fr.w-1, fr.h-1]))
                radius = p.radius*fr.unit/region.unit
                cv2.polylines(material, [np.rint(q).astype(np.int32)], False, 0, math.ceil(2*radius+2))
    unique = []
    for p in stray_detail.distinct(tips, material.shape):
        x, y = np.rint(p.points).astype(int).T
        if (material[y, x] == _CLOTH).mean() >= .55:
            unique.append(p)
    if not unique:
        return
    stable = None
    if any(p.fabric is not None for p in unique):
        stable = np.zeros_like(material)
        for path in unique:
            if path.fabric is not None:
                x, y = np.rint(path.points[path.fabric > .54]).astype(int).T
                stable[y, x] = 1
        stable = cv2.dilate(stable, np.ones((9, 9), np.uint8))
    clearance = stray_shoulder.locks(rgb)
    if clearance is not None:
        for path in unique:
            x, y = np.rint(path.points).astype(int).T
            fade = view.smooth((clearance[y, x]-9.)/5.)
            if path.fabric is not None:
                fade = np.maximum(fade, view.smooth((path.fabric-.54)/.22))
            path.strength[:] *= fade
        blocked = clearance < 9.
        if stable is not None:
            blocked &= stable == 0
        material[blocked] = 0
    _shield_glints(rgb, gray, material, unique, fr.unit, stable)
    unique = tuple(p for p in unique if _exposed_tip(p, material))
    if not unique:
        return
    material.flags.writeable = False
    return fr, material, unique, len(unique)


def _measure(source, face, others):
    fr = view.frame(source, face, extent=(-1.14, -.76, 1.14, 2.18), limit=2240, minwidth=135)
    if not fr:
        return
    allowed = _allowed(source, fr, face, others)
    if allowed is None:
        return
    masks, stack, protect = allowed
    central = _central(source, fr, masks, face)
    layers = [central] if central else []
    for window in stray_shoulder.windows(source, face, others, stack, protect):
        layer = _shoulder(*window, layers)
        if layer:
            layers.append(layer)
    return tuple(layers)


_cached = view.memo(capacity=5)(_measure)


def _plan(doc, face, others):
    if doc is None or not isinstance(face, dict):
        return
    others = tuple(others or ())
    expected = face.get('face_count', 1)
    if (type(expected) is not int or not 1 <= expected <= len(others)+1 or
            any(not isinstance(p, dict) for p in others)):
        return
    try:
        for p in (face, *others):
            points = np.asarray(p.get('landmarks', ()), np.float32)
            if points.shape != (478, 2) or not np.isfinite(points).all():
                return
    except (TypeError, ValueError, OverflowError):
        return
    source = view.original(doc)
    # The shared view cache key describes source and landmarks only. Never
    # reuse it across different alpha data or incomplete sets of neighbours.
    try:
        if source.alpha is not None:
            return _measure(source, face, others)
        return _cached(source, face, others)
    except _NoSegmentation:
        return


def inspect(doc, face, others=()):
    plan = _plan(doc, face, others)
    if not plan:
        return {'status': 'skip', 'message': '未找到能安全分离的人物区域碎发'}
    return {'status': 'ok', 'message': '已找到跨过人物区域的细丝', 'traces': sum(p[3] for p in plan)}


def _project(fr, paths, shape):
    """Preserve pixel centres at native and preview resolution."""
    h, w = shape
    x0, y0, x1, y1 = fr.bounds
    ratio = np.float32([w/fr.w, h/fr.h])
    scale = np.float32([(x1-x0)/fr.width, (y1-y0)/fr.height])*ratio
    origin = np.float32([x0, y0])*ratio-.5
    for path in paths:
        q = (path.points+.5)*scale+origin
        weight = path.strength
        if max(scale) > 1.:
            # Dense enough that the rasteriser need only splat disks.
            t = np.linspace(0., len(q)-1, math.ceil((len(q)-1)*max(scale)*1.25)+1)
            index = np.arange(len(q))
            q = np.column_stack([np.interp(t, index, axis) for axis in q.T]).astype(np.float32)
            weight = np.interp(t, index, weight).astype(np.float32)
        radius = float(np.clip(path.radius*scale.mean(), 1.4, 15.))
        yield _Path(q, weight, radius, path.sign, path.material)


def _stamp(field, path, left, top):
    """Rasterise feather and end taper on the output grid, only near this line."""
    r = path.radius
    distance = math.ceil(r+.5)
    h, w = field.shape
    q = path.points - np.float32([left, top])
    x, y = q.T
    keep = (x >= -distance) & (x < w+distance) & (y >= -distance) & (y < h+distance)
    if not keep.any():
        return
    x, y, weight = x[keep], y[keep], path.strength[keep]
    u, v = np.mgrid[-distance:distance+1, -distance:distance+1].reshape(2, -1).astype(np.int32)
    for i in range(0, len(x), 512):
        part = np.s_[i:i+512, None]
        xs = np.rint(x[part]).astype(np.int32)+u
        ys = np.rint(y[part]).astype(np.int32)+v
        radial = np.hypot(xs-x[part], ys-y[part])
        alpha = weight[part]*view.smooth((r+.5-radial)/max(.85, .45*r))
        valid = (alpha > 0.) & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        np.maximum.at(field, (ys[valid], xs[valid]), alpha[valid])


def _windows(paths, w, h):
    """Gather intersecting traces in bounded tiles with a shared donor halo."""
    groups = {}
    side = 288
    for path in paths:
        margin = path.radius+1
        x0, y0 = np.maximum(0, np.floor(path.points.min(0)-margin)).astype(int)
        x1, y1 = np.minimum([w, h], np.ceil(path.points.max(0)+margin+1)).astype(int)
        for y in range(y0//side*side, y1, side):
            for x in range(x0//side*side, x1, side):
                groups.setdefault((x, y, path.material), []).append((x0, y0, x1, y1))
    for (x, y, kind), boxes in groups.items():
        a, b = np.maximum(np.min(boxes, axis=0)[:2], [x, y])
        c, d = np.minimum(np.max(boxes, axis=0)[2:], [x+side, y+side])
        yield kind, (a, b, c, d)


def _rebuild(doc, rgb, plan, strength, checkpoint, result=None):
    fr, material, curves, _ = plan
    h, w = rgb.shape[:2]
    paths = tuple(_project(fr, curves, (h, w)))
    margin = math.ceil(4.6*max(p.radius for p in paths)+10)
    x0, y0, x1, y1 = fr.bounds
    sx, sy = fr.width/(x1-x0), fr.height/(y1-y0)
    for kind, (a, b, c, d) in _windows(paths, w, h):
        checkpoint()
        # Use the original render as input for every tile. Crossings are
        # unknown on both paths, never borrowed as colour from the first one.
        local = [p for p in paths if p.material == kind and
                 np.all(p.points.max(0) >= [a-margin, b-margin]) and
                 np.all(p.points.min(0) <= [c+margin, d+margin])]
        radius = max(p.radius for p in local)
        halo = math.ceil(3.6*radius+8)
        left, top = max(0, a-halo), max(0, b-halo)
        right, bottom = min(w, c+halo), min(h, d+halo)
        box = np.s_[top:bottom, left:right]
        shape = (bottom-top, right-left)
        dark, bright = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        for path in local:
            _stamp(dark if path.sign > 0 else bright, path, left, top)
        ink = np.maximum(dark, bright)
        if not ink.any():
            continue
        mat = np.float64([[sx*fr.w/w, 0., ((left+.5)*fr.w/w-x0)*sx-.5],
                          [0., sy*fr.h/h, ((top+.5)*fr.h/h-y0)*sy-.5]])
        classes = cv2.warpAffine(material, mat, shape[::-1],
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        allowed = classes == kind
        if doc.alpha is not None:
            allowed &= doc.alpha[box] >= .999999
        patch = stray_restore.paint(rgb[box], allowed, dark, bright, radius, strength)
        if patch is None:
            continue
        u, v, delta = patch
        x, y = u+left, v+top
        use = (x >= a) & (x < c) & (y >= b) & (y < d)
        if use.any():
            if result is None or result is rgb:
                result = rgb.copy()
            # No second dose where preview rounding brings two protected
            # source footprints onto the same output pixel.
            use &= np.all(result[y, x] == rgb[y, x], axis=1)
            result[y[use], x[use]] += delta[use]
    return rgb if result is None else result


def apply(doc, rgb, face, strength, others=(), checkpoint=lambda: None):
    if not 0. <= strength <= 100. or isinstance(strength, bool):
        raise ValueError("人物区域去碎发需在 0 到 100 之间")
    if not strength or not face:
        return rgb
    checkpoint()
    plan = _plan(doc, face, others)
    checkpoint()
    result = rgb
    for layer in plan or ():
        result = _rebuild(doc, rgb, layer, strength, checkpoint, result)
    return result
