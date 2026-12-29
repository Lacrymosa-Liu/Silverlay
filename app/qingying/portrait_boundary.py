"""Source-anchored clearance for automatic face and body deformation.

The local segmenter is deliberately coarse. Use distances, rather than
multiplying by an upsampled foreground probability at a moving silhouette.
Leave the photographer's push/restore strokes outside this constraint.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

import cv2
import numpy as np

from . import segmentation

_cache = OrderedDict()
_lock = RLock()


def _distance(mask):
    """Approximate signed distance to pixel edges, positive inside."""
    binary = np.uint8(mask)
    inside = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    d = (inside - outside) + (.5 - binary.astype(np.float32))
    # Ignore isolated classification jitter. Keep a unit slope on long edges.
    return cv2.GaussianBlur(np.clip(d, -max(d.shape), max(d.shape)), (0, 0), 1.05)


def _line_clearance(guide, background):
    """Pin long scene edges with background evidence on both flanks.

    A high-contrast jaw, eyelid or lapel is not by itself a scene anchor.
    Sample across each line as well as along it to reject silhouettes.
    """
    h, w = guide.shape
    if min(w, h) < 32 or background.max() < 128:
        return None
    # Many photographed walls contain regular lines with contrast of
    # only a few code values. Boost this band without clipping bright paint
    # or magnifying noise near an already strong edge.
    fine = guide - cv2.GaussianBlur(guide, (0, 0), 3.)
    # Box-filter roundoff can produce a tiny negative sum on a flat wall.
    rms = np.sqrt(np.maximum(0., cv2.blur(fine * fine, (15, 15))))
    enhanced = .5 * guide + .25 + fine * (.105 / np.maximum(.013, rms))
    mono = np.rint(np.clip(enhanced, 0., 1.) * 255).astype(np.uint8)
    # Mortar joints, rails and small lettering break into short segments.
    # Keep confident textured background fixed even where no single line
    # is long enough. Exclude uncertain contour pixels from this hard stop.
    # Estimate variance from the background side alone. Unmasked contrast
    # would classify every dark jaw against a white wall as wall texture.
    weight = np.clip((background.astype(np.float32) - 178.) / 50., 0., 1.)
    mass = cv2.blur(weight, (11, 11))
    average = cv2.blur(weight * guide, (11, 11)) / np.maximum(mass, 1e-5)
    second = cv2.blur(weight * guide * guide, (11, 11)) / np.maximum(mass, 1e-5)
    variance = second - average**2
    fixed = (mass > .4) & (background >= 211) & (variance > .011**2)
    # A narrow gap between sleeve and torso can contain strong scene
    # detail but have only a modest background score throughout. Restrict
    # short-edge support to the side away from the foreground boundary.
    soft = cv2.blur(background, (9, 9))
    fixed |= (soft > 127) & (background > 121) & (rms > .05)
    free = np.uint8(~fixed)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(mono)[0]
    if segments is None:
        segments = np.empty((0, 4), dtype=np.float32)
    pairs = segments.reshape(-1, 2, 2)
    delta = pairs[:, 1] - pairs[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    long = lengths > max(18., max(w, h) * .038)
    pairs, delta, lengths = pairs[long], delta[long], lengths[long]
    axis = np.linspace(.03, .97, 21, dtype=np.float32)
    points = pairs[:, :1] + axis[None, :, None] * delta[:, None, :]
    normal = np.column_stack((-delta[:, 1], delta[:, 0])) / lengths[:, None]

    def confidence(offset):
        samples = np.rint(points + offset * normal[:, None, :]).astype(np.int32)
        return background[samples[..., 1].clip(0, h-1), samples[..., 0].clip(0, w-1)]

    core = confidence(0.)
    sides = np.minimum(confidence(3.), confidence(-3.))
    stable = (core.mean(axis=1) > 128) & (sides.mean(axis=1) > 78)
    # A line detector often stops just short of the moving silhouette.
    # Continue along the observed tangent only on plausible background.
    length = lengths[stable, None]
    step = delta[stable] * np.minimum(.55, .025 * max(w, h) / length)
    edges = pairs[stable].copy()
    edges[:, 0] -= step
    edges[:, 1] += step
    for a, b in np.rint(edges).astype(np.int32):
        cv2.line(free, tuple(a), tuple(b), 0, 3)
    free[background < 80] = 1
    if free.all():
        return None
    d = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    return np.maximum(d - 1.5, 0.)


@dataclass(frozen=True)
class _Scene:
    shape: tuple[int, int]
    subject: np.ndarray | None = None
    skin: np.ndarray | None = None
    lines: np.ndarray | None = None
    covering: np.ndarray | None = None
    backdrop: np.ndarray | None = None


def _scene(stack, guide):
    bg = stack[..., 0]
    # The face mesh provides high confidence in the interior. Give the
    # semantic boundary progressively more authority towards the outside.
    non_skin = np.maximum(bg, np.maximum(stack[..., 1], stack[..., 4]))
    covering = np.maximum(np.maximum(stack[..., 1], stack[..., 2]),
                          np.maximum(stack[..., 4], stack[..., 5]))
    return _Scene(bg.shape, _distance(bg < 144), _distance(non_skin < 153),
                  _line_clearance(guide, bg), covering, _distance(bg < 204))


def _source(doc):
    key = (doc.source_hash, bool(doc.metadata.get("preview_only")))
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    try:
        stack, guide = segmentation._semantic(doc)
    except (ImportError, RuntimeError, ValueError, OSError, cv2.error):
        # Old installations may lack the optional segmentation model.
        # Still restrict face edits to a continuous mesh envelope.
        factor = min(1., segmentation.EDGE / max(doc.width, doc.height))
        return _Scene((max(2, round(factor * doc.height)), max(2, round(factor * doc.width))))
    result = _scene(stack, guide)
    for data in (result.subject, result.skin, result.lines, result.covering, result.backdrop):
        if data is not None:
            data.flags.writeable = False
    with _lock:
        _cache[key] = result
        while len(_cache) > 4:
            _cache.popitem(last=False)
    return result


def _oval(face, shape):
    from .geometry import _OVAL
    h, w = shape
    points = np.asarray(face["landmarks"], np.float32) * np.float32([w-1, h-1])
    span = max(8., float(np.linalg.norm(points[234] - points[454])))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(points[list(_OVAL)]).astype(np.int32)], 1)
    return _distance(mask), span


@dataclass(frozen=True)
class Boundary:
    scene: _Scene
    faces: tuple
    paint: np.ndarray | None = None

    def with_protection(self, strokes):
        """Prepare room around painted stops. Full-resolution paint stays authoritative."""
        from .geometry import _protection_mask
        h, w = self.scene.shape
        fixed = _protection_mask(strokes, w, h) > .05
        if not fixed.any():
            return self
        distance = cv2.distanceTransform(np.uint8(~fixed), cv2.DIST_L2, 5)
        return Boundary(self.scene, self.faces, distance)

    def for_face(self, face, pose=None):
        scene = self.scene
        if pose is not None:
            if scene.subject is None:
                return None
            pose = np.asarray(pose)
            span = max(8., float(np.linalg.norm((pose[11, :2] - pose[12, :2])
                                                * np.array(scene.shape[::-1]))))
            clearance = scene.subject + .056 * span
            if scene.backdrop is not None:
                # A textured outline may already have a pinned scene edge.
                # End the field before it can start again on a flat wall on
                # the far side. Retain a soft transition at confident pixels.
                np.minimum(clearance, scene.backdrop + .002 * span, out=clearance)
            if scene.lines is not None:
                # Contrast along a sleeve can itself look like wall texture.
                # Allow a small continuation only at a resolved silhouette.
                # Subtract one cell of the 256-wide segmentation source from
                # the two-sided band. Tiny distant bodies retain every stop.
                rim = .009 * span
                rim = min(rim, max(0., 2 * rim - max(scene.shape) / 256.))
                stops = scene.lines
                if rim:
                    mobile = np.minimum(rim, rim + scene.subject)
                    np.minimum(mobile, 2 * rim - scene.subject, out=mobile)
                    stops = np.maximum(stops, mobile)
                np.minimum(clearance, stops, out=clearance)
        else:
            outline, span = _oval(face, scene.shape)
            clearance = outline + .105 * span
            if scene.skin is not None:
                # A narrow continuation past the edge keeps the silhouette
                # mobile. A mistaken background prediction cannot erase
                # features in the confident mesh interior.
                outer = np.maximum(scene.skin + .060 * span, outline + .026 * span)
                np.minimum(clearance, outer, out=clearance)
            if scene.lines is not None:
                # If a distant face was labelled background, a textured
                # cheek cannot become a wall anchor across the entire mesh.
                stops = scene.lines
                if scene.backdrop is not None:
                    # Behind a pinned strip, distance to the nearest stop
                    # can increase again. On the background side subtract
                    # distance to the subject. Across a diagonal these two
                    # slopes can add. Budget about 4/3 for the combined
                    # slope before the .4 travel taper and final fold test.
                    stops = np.minimum(stops, (2./3.) * (stops + scene.backdrop))
                stops = np.maximum(stops, outline + .017 * span)
                np.minimum(clearance, stops, out=clearance)
            if scene.covering is not None:
                # Hair over an eye, a hand or a face covering can be well
                # inside the mesh. Only anchor material supported inside
                # this person's oval. Keep normal sideburns mobile.
                inside = (outline > .04 * span) & (scene.covering > 174)
                if np.count_nonzero(inside) > max(4., span*span*.001):
                    radius = max(2, round(.045 * span))
                    near = cv2.dilate(np.uint8(inside), np.ones((2*radius+1,)*2, np.uint8))
                    stop = (scene.covering > 160) & (near != 0)
                    distance = _distance(~stop)
                    np.minimum(clearance, distance - 1., out=clearance)
            for other in self.faces:
                if other is face or (face.get("bbox") is not None and
                                     np.array_equal(other.get("bbox"), face["bbox"])):
                    continue
                neighbor, width = _oval(other, scene.shape)
                np.minimum(clearance, -neighbor - .012 * width, out=clearance)
        if self.paint is not None:
            np.minimum(clearance, self.paint, out=clearance)
        # Pose fields can touch the frame with large travel still requested.
        # Reach the fixed border gradually before the historical border taper,
        # or one cropped sleeve can throttle the eyes of the same portrait.
        h, w = scene.shape
        ys, xs = np.ogrid[:h, :w]
        np.minimum(clearance, .62 * np.minimum(xs, w-1-xs), out=clearance)
        np.minimum(clearance, .62 * np.minimum(ys, h-1-ys), out=clearance)
        return _Room(np.maximum(clearance, 0., out=clearance), span)


def for_document(doc, state):
    """Only loaded sources have a stable identity across proxy and export."""
    if len(getattr(doc, "source_hash", "") or "") != 64:
        return None
    faces = [state.get("face")] + [row["face"] for row in state.get("people", ())]
    return Boundary(_source(doc), tuple(f for f in faces if f))


@dataclass(frozen=True)
class _Room:
    d: np.ndarray
    span: float

    def constrain(self, dx, dy, width, height, left=0, top=0):
        """Bound travel locally, in pixels, before the global fold check.

        Let r be distance to an anchor and m the requested travel. A smooth
        gain t*(2-t), t=min(1, r/(5*m + feather)), leaves small edits intact
        and bounds displacement by .4*r even for large requests. The taper
        therefore widens with the edit instead of creating a hard step.
        Interpolate at the same normalized coordinates as the landmarks.
        """
        h, w = self.d.shape
        sx, sy = (w-1) / max(1, width-1), (h-1) / max(1, height-1)
        scale = .5 * (sx + sy)
        cols = np.arange(left, left + dx.shape[1], dtype=np.float32) * sx
        ix = np.minimum(cols.astype(np.int32), w-2)
        wx = (cols - ix).astype(np.float32)
        for row in range(0, len(dx), 192):
            u, v = dx[row:row+192], dy[row:row+192]
            occupied = np.flatnonzero(u.any(axis=0) | v.any(axis=0))
            if not len(occupied):
                continue
            part = slice(occupied[0], occupied[-1]+1)
            x0, tx = ix[part], wx[part]
            u, v = u[:, part], v[:, part]
            ys = np.arange(top+row, top+row+len(u), dtype=np.float32) * sy
            y0 = np.minimum(ys.astype(np.int32), h-2)[:, None]
            ty = ys[:, None] - y0.astype(np.float32)
            a = self.d[y0, x0] * (1-tx) + self.d[y0, x0+1] * tx
            b = self.d[y0+1, x0] * (1-tx) + self.d[y0+1, x0+1] * tx
            room = a * (1-ty) + b * ty
            # Approach pinned pixels with zero slope, even across a strip
            # of one or two pixels. Travel stays monotone with edit size.
            room *= room / (room + .006 * self.span)
            t = np.clip(room / (5. * scale * np.hypot(u, v) + .015 * self.span), 0., 1.)
            t *= 2. - t
            u *= t
            v *= t
