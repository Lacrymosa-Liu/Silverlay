"""Image-aware portrait masks measured on the original, never the edited result.

The coarse semantic map identifies broad occlusions. Local line orientation,
contrast and colour protect the fine structures that a 256 px model misses.
A separate compact-pattern gate attenuates retouch of clustered freckles
without punching holes in skin colour or large-scale lighting.
"""
from __future__ import annotations

from collections import OrderedDict
import threading

import cv2
import numpy as np

from .model_runtime import analysis_image

_cache = OrderedDict()
_lock = threading.RLock()


def ramp(x: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0., 1.)
    return t * t * (3. - 2. * t)


def broad_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Approximate large-radius Gaussian blur at a scale still sampling the kernel."""
    h, w = image.shape[:2]
    if sigma <= 6. or min(h, w) < 20:
        return cv2.GaussianBlur(image, (0, 0), max(.45, float(sigma)))
    step = max(1., float(sigma) / 4.)
    small = cv2.resize(image, (max(2, round(w / step)), max(2, round(h / step))),
                       interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), sigma / step)
    return cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)


def _appearance(srgb: np.ndarray, span: float, blocked: np.ndarray | None):
    lum = cv2.cvtColor(srgb, cv2.COLOR_RGB2GRAY)
    # All thresholds are relative to local illumination or oriented contrast.
    # There is no fixed 'skin colour' classifier or target brightness here.
    base = broad_blur(lum, max(.55, span * .0017))
    near = broad_blur(base, max(1.7, span * .011))
    wide = broad_blur(base, max(3., span * .033))
    dx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    sigma = max(1., span * .0055)
    xx = broad_blur(dx * dx, sigma)
    yy = broad_blur(dy * dy, sigma)
    xy = broad_blur(dx * dy, sigma)
    energy = xx + yy
    coherence = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (energy + 1e-8)
    lines = ramp(coherence, .47, .86) * ramp(np.sqrt(energy), .009, .031)
    # Also protect the centres of thick frame edges, dark beards and light hair.
    dark = ramp((wide - lum) / (wide + .10), .27, .59)
    bright = ramp(lum - near, .080, .225) * ramp(coherence, .31, .69)
    contour = np.maximum(np.maximum(dark, bright), lines)
    lab = cv2.cvtColor(srgb, cv2.COLOR_RGB2Lab)
    chroma = lab[..., 1:]
    local_ab = broad_blur(chroma, max(2., .025 * span))
    separate = np.sqrt(np.square(local_ab - chroma).sum(axis=-1))
    # Highly contrasting coloured decorations should not be smeared into skin.
    outlier = ramp(separate, 9., 21.) * ramp(np.abs(lum - wide), .053, .156)
    structure = np.maximum(contour, outlier)
    if blocked is not None:
        if hasattr(cv2, "ximgproc"):
            blocked = cv2.ximgproc.guidedFilter(lum, blocked, max(2, round(.012 * span)), .0012)
        structure = np.maximum(structure, ramp(blocked, .23, .78))
    structure = np.maximum(structure, broad_blur(structure, max(.48, span * .0017)))
    # Small, dark, compact variations receive protection in proportion to the
    # density of similar neighbours. Isolated red bumps remain available for
    # independently controlled local correction.
    red_excess = chroma[..., 0] - local_ab[..., 0]
    pigment = ramp(near - base, .006, .032) * (1. - .82 * ramp(red_excess, 4.5, 10.5))
    pigment *= 1. - .70 * lines
    density = broad_blur(pigment, max(3., span * .044))
    pigment *= .35 + .65 * ramp(density, .015, .070)
    radius = max(1, round(span * .0018))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    pattern = cv2.dilate(pigment, kernel)
    pattern = broad_blur(pattern, max(.55, span * .0022))
    # Fine structures need a hard veto against spot repair. Soft light instead
    # needs a continuous transition, avoiding dark islands around every pore.
    broad = broad_blur(structure, max(1., span * .013))
    broad = np.maximum(ramp(broad, .17, .83), broad * .9)
    return (np.clip(structure, 0, 1), np.clip(pattern * 1.18, 0, 1),
            np.clip(broad, 0, 1))


def _guard_maps(doc, face):
    from .segmentation import EDGE, _semantic
    image = analysis_image(doc, EDGE)
    h, w = image.shape[:2]
    if face:
        points = np.asarray(face["landmarks"], np.float32) * [w - 1, h - 1]
        span = float(np.linalg.norm(points[454] - points[234]))
    else:
        span = min(h, w) * .5
    span = max(24, round(span))
    key = (doc.source_hash, bool(doc.metadata.get("preview_only")), w, h, span, bool(face))
    cacheable = len(doc.source_hash) == 64
    with _lock:
        if cacheable and key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    blocked = None
    if face:
        stack, _ = _semantic(doc)
        blocked = np.clip(1. - (stack[..., 2].astype(np.float32) + stack[..., 3]) / 255., 0., 1.)
        # A hand can be classified as face skin where it crosses a cheek.
        # Restrict skin work near its fingers. The dedicated mask and the
        # independent geometry logic handle their own correction strengths.
        try:
            from .hand_masks import detect,mask as hand_selection
            if detect(doc):
                from .engine import prepare_preview
                hands=hand_selection(prepare_preview(doc,EDGE))
                if hands.shape!=(h,w):
                    hands=cv2.resize(hands,(w,h),interpolation=cv2.INTER_LINEAR)
                blocked=np.maximum(blocked,hands)
        except (ImportError,RuntimeError,OSError):
            pass
    masks = _appearance(image, span, blocked)
    for item in masks:
        item.flags.writeable = False
    with _lock:
        if cacheable:
            _cache[key] = masks
            while len(_cache) > 5:
                _cache.popitem(last=False)
    return masks


def _exclude_covered_hair(raw, probability):
    """An opaque fringe is not skin; protect its core and feather its edge."""
    if probability.shape != raw.shape:
        probability = cv2.resize(probability, (raw.shape[1], raw.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
    coverage = np.sum(raw * (probability > .65)) / max(1., float(raw.sum()))
    if coverage < .025:
        return raw
    # Feather the probability itself. High-confidence hair stays exactly
    # unchanged; mixed pixels retain a continuous transition.
    keep = 1. - ramp(probability, .26, .65)
    return raw * keep


def protected_masks(doc, params: dict, face, raw: np.ndarray, *, protect_hair=True):
    """Return (tone, texture) weights without ever changing the supplied mask."""
    guard = float(params.get("skin_guard", 0)) * .01
    freckles = float(params.get("freckle_guard", 0)) * .01
    # Manual retouch often has no explicit structure guard. The landmark
    # oval alone would smooth bangs over the forehead. Use semantic hair
    # protection even at zero optional guard, without changing established
    # high-guard studio recipes or overriding a user-drawn skin mask.
    if (protect_hair and face and guard < .95 and params.get("skin_smooth", 0) and
            params.get("skin_algorithm_version", 2) >= 2 and
            len(getattr(doc, "source_hash", "")) == 64):
        try:
            from .segmentation import _semantic
            stack, _ = _semantic(doc)
            hair = stack[..., 1].astype(np.float32) / 255.
            raw = _exclude_covered_hair(raw, hair)
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
            pass
    if not guard and not freckles:
        return raw, raw
    structure, pattern, broad = _guard_maps(doc, face)

    def restrict(mask, barrier, strength):
        if not strength:
            return mask
        h, w = mask.shape
        if barrier.shape != (h, w):
            barrier = cv2.resize(barrier, (w, h), interpolation=cv2.INTER_LINEAR)
        weight = mask * (1. - strength * barrier)
        weight[weight < 1e-5] = 0.
        return weight

    # A hard polygon cut for eyes, mouth or the base of the nose would leave
    # a visible light step. Keep zeros exact and diffuse *only* the in-mask
    # adjustment, with a wider taper for illumination than for pore work.
    base = raw
    if face:
        h, w = raw.shape
        pts = np.asarray(face["landmarks"], np.float32) * [w - 1, h - 1]
        span = max(16., float(np.linalg.norm(pts[234] - pts[454])))
        yy = np.flatnonzero(np.any(raw > 1e-5, axis=1))
        xx = np.flatnonzero(np.any(raw > 1e-5, axis=0))
        if not len(xx):
            return raw, raw
        section = np.s_[max(0, yy[0]-1):yy[-1]+2, max(0, xx[0]-1):xx[-1]+2]
        tile = raw[section]
        distance = cv2.distanceTransform((tile > .01).astype(np.uint8), cv2.DIST_L2, 3)
        base = raw.copy()
        base[section] = np.minimum(tile, ramp(distance, .0, max(2., span * .022)))
        diffuse = broad_blur(base[section], max(1.2, span * .030))
        edge = ramp(distance, .0, max(3., span * .060))
        softness = raw.copy()
        softness[section] = np.minimum(tile, diffuse) * (.44 * edge + .56 * ramp(diffuse, .16, .94))
        np.minimum(softness[section], base[section], out=softness[section])
    else:
        softness = raw
    from . import pixels
    fast=pixels.protect(softness,base,(structure,pattern,broad),guard,freckles)
    if fast is not None:
        return fast
    tone = restrict(softness, broad, guard)
    texture = restrict(restrict(base, structure, guard), pattern, freckles)
    return tone, texture
