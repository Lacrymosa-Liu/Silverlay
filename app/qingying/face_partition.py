"""Who owns each visible pixel in a source-aligned portrait correction."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .portrait import _OVAL
from .skin_guard import ramp


def _outline(shape, face):
    h, w = shape
    p = np.asarray(face["landmarks"], np.float32) * np.float32([w-1, h-1])
    oval = np.zeros(shape, np.uint8)
    cv2.fillPoly(oval, [np.rint(p[_OVAL]).astype(np.int32)], 1)
    return p, oval


@dataclass(frozen=True)
class Support:
    points: np.ndarray
    span: float
    oval: np.ndarray
    outside: np.ndarray
    semantic: np.ndarray
    blocked: np.ndarray
    ownership: np.ndarray
    visible: np.ndarray
    neighbours: int

    def select(self, raw):
        allow = self.visible
        if raw.shape != allow.shape:
            h, w = raw.shape
            allow = cv2.resize(allow, (w, h), interpolation=cv2.INTER_LINEAR)
        return raw * allow


def source_support(doc, face, others=()):
    """Use confident contrary evidence, never a fixed skin-colour range.

    The source model has one common face class for all subjects. Near a
    touching pair, compare distances to actual outlines. Leave an unedited
    buffer when the two meshes claim the same pixels.
    """
    from .people import match_face
    from .segmentation import _semantic

    stack, _ = _semantic(doc)
    shape = stack.shape[:2]
    p, oval = _outline(shape, face)
    span = max(1., float(np.linalg.norm(p[234]-p[454])))
    outside = cv2.distanceTransform(1-oval, cv2.DIST_L2, 5)
    ownership = np.ones(shape, np.float32)
    known = []
    for other in others:
        if (not other or len(other.get("landmarks", ())) < 468
                or match_face(face, other) or any(match_face(other, item) for item in known)):
            continue
        known.append(other)
        _, adjacent = _outline(shape, other)
        distance = cv2.distanceTransform(1-adjacent, cv2.DIST_L2, 5)
        np.minimum(ownership, ramp(distance-outside, .015*span, .075*span), out=ownership)

    blocked = np.maximum.reduce([stack[..., i] for i in (0, 1, 2, 4, 5)]).astype(np.float32)/255.
    if len(getattr(doc, "source_hash", "") or "") == 64:
        try:
            from .hand_masks import probability
            hands = probability(doc)
            if hands.shape != shape:
                hands = cv2.resize(hands, shape[::-1], interpolation=cv2.INTER_LINEAR)
            np.maximum(blocked, hands, out=blocked)
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
            # The semantic body class can still supply hand protection.
            pass
    visible = (1. - ramp(blocked, .26, .64)) * ownership
    return Support(p, span, oval, outside, stack[..., 3].astype(np.float32)/255.,
                   blocked, ownership, visible, len(known))


def connected_skin(skin, oval, span):
    """Require broad light beyond the mesh to connect back to this face."""
    n, labels = cv2.connectedComponents((skin > .32).astype(np.uint8))
    if n <= 1:
        return np.zeros_like(skin)
    # A hand may split a face in two. Accept both visible components if
    # each has a meaningful seed inside. Do not bridge gaps in the source.
    interior = cv2.distanceTransform(oval, cv2.DIST_L2, 5) > .015*span
    hits = np.bincount(labels[interior], minlength=n)
    allowed = hits >= max(3., .0025*oval.sum())
    allowed[0] = False
    return skin * allowed[labels]


def restrict_features(source, edited, support, checkpoint):
    """Clip the complete face delta, including independent eye/lip makeup.

    The face renderer owns the edited buffer. Sample only the current face
    in bounded row strips so this step needs no second full-resolution RGB
    copy. Untouched source and fully visible output keep their exact values.
    """
    if source is edited or support is None:
        return edited
    allow = support.visible
    h, w = source.shape[:2]
    sy, sx = allow.shape[0]/h, allow.shape[1]/w
    pad = support.span * .34 + 3.
    x0, y0 = np.maximum(0, np.floor((support.points.min(axis=0)-pad)/(sx, sy)).astype(int))
    x1, y1 = np.minimum((w, h), np.ceil((support.points.max(axis=0)+pad)/(sx, sy)).astype(int))
    if x0 >= x1 or y0 >= y1:
        return edited
    xs = (np.arange(x0, x1, dtype=np.float32)+.5)*sx-.5
    for y in range(y0, y1, 192):
        checkpoint()
        end = min(y1, y+192)
        ys = (np.arange(y, end, dtype=np.float32)+.5)*sy-.5
        weights = cv2.remap(allow, *np.meshgrid(xs, ys), interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        dst, src = edited[y:end, x0:x1], source[y:end, x0:x1]
        np.copyto(dst, src, where=(weights <= 0)[..., None])
        transition = (weights > 0) & (weights < 1.)
        if np.any(transition):
            base = src[transition]
            dst[transition] = base + (dst[transition]-base)*weights[transition, None]
    return edited
