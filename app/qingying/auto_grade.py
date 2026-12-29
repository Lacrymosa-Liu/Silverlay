"""Adaptive digital colour directions on the editor's display-sRGB layer.

Only the direction and its strength are recipe data. Measure the current
frame again for each image, after the photographer's exposure and WB edits.
No camera gains, segmentation maps or measured offsets travel with a preset.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import engine
from .auto_meter import _cast, _ramp

# D65 linear sRGB -> LMS -> Oklab. Definition and matrix coefficients:
# https://bottosson.github.io/posts/oklab/ (Björn Ottosson).
_LMS = np.array([[.4122214708, .5363325363, .0514459929],
                 [.2119034982, .6806995451, .1073969566],
                 [.0883024619, .2817188376, .6299787005]], np.float32)
_LAB = np.array([[.2104542553, .7936177850, -.0040720468],
                 [1.9779984951, -2.4285922050, .4505937099],
                 [.0259040371, .7827717662, -.8086757660]], np.float32)
_RGB = np.linalg.inv(_LMS)
_ROOT = np.linalg.inv(_LAB)
_TILE_PIXELS = 160_000


@dataclass(frozen=True)
class Direction:
    # Curve coefficients in perceptual lightness, colours in Oklab a/b.
    mid: float
    contrast: float
    toe: float
    shoulder: float
    chroma: float
    shadow: tuple[float, float]
    highlight: tuple[float, float]
    # Hue rotations in radians, then chroma offsets for leaves, sky and reds.
    rotate: tuple[float, float, float]
    saturation: tuple[float, float, float]
    neutral: float


DIRECTIONS = {
    "auto_air": Direction(.22, -.17, .19, .08, -.11, (-.012, -.016), (.003, .004),
                          (.18, -.13, -.04), (-.11, .10, .015), .32),
    "auto_documentary": Direction(-.018, .30, .125, .23, .11, (-.002, -.003), (.002, .004),
                                  (-.035, .02, .01), (-.095, .06, -.07), .62),
    "auto_retro": Direction(.056, .10, .52, .42, -.19, (.006, .012), (.014, .031),
                            (-.23, -.13, .09), (-.14, -.16, .19), .16),
    "auto_cinema": Direction(-.135, .38, .16, .33, -.055, (-.023, -.022), (.012, .018),
                             (.27, -.23, .075), (-.32, .11, .105), .22),
    "auto_studio": Direction(.18, .36, .265, .415, .17, (.002, -.009), (.004, .001),
                             (.07, .105, -.060), (-.19, .02, -.03), .78),
    "auto_silver": Direction(.01, .36, .40, .17, -.57, (.001, -.015), (-.007, -.007),
                             (.11, -.055, -.035), (-.10, .13, .05), .43),
}


def _lab(linear):
    # Row-wise matrix products avoid different SIMD tail rounding at the
    # end of each strip. This matters when the result is written at 16 bits.
    lms = linear @ _LMS.T
    np.cbrt(lms, out=lms)
    return lms @ _LAB.T


def _display(light, a, b):
    """Compress extreme chroma towards an equal-lightness neutral.

    Independent channel clipping turns strongly coloured lights into flat
    primary patches. Use a shared scale with a smooth knee before the first
    channel meets a gamut boundary. This is a linear RGB ray, not a claim of
    exact perceptual hue preservation outside the display gamut.
    """
    lms = cv2.merge((light, a, b)) @ _ROOT.T
    lms *= lms * lms
    linear = lms @ _RGB.T
    gray = light * light * light
    r, g, blue = cv2.split(linear)
    hi = np.maximum(np.maximum(r, g), blue)
    lo = np.minimum(np.minimum(r, g), blue)
    distance = np.maximum((hi - gray) / np.maximum(1. - gray, 1e-7),
                          (gray - lo) / np.maximum(gray, 1e-7))
    excess = np.maximum(0., distance - .94)
    scale = 1. - excess * excess / ((excess + .06) * np.maximum(distance, .94))
    linear -= gray[..., None]
    linear *= scale[..., None]
    linear += gray[..., None]
    return engine.linear_to_srgb(np.clip(linear, 0., 1., out=linear))


def _proxy(rgb, alpha, edge):
    h, w = rgb.shape[:2]
    scale = min(1., edge / max(w, h))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    if alpha is None:
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), None
    # Premultiply before reducing. Bound temporary memory even on oversized
    # transparent inputs. Hidden RGB must not vote on light or skin protection.
    step = max(1, max(h, w) // (edge * 2))
    opacity = alpha[::step, ::step]
    visible = rgb[::step, ::step] * opacity[..., None]
    small = cv2.resize(visible, size, interpolation=cv2.INTER_AREA)
    weight = cv2.resize(opacity, size, interpolation=cv2.INTER_AREA)
    small /= np.maximum(weight[..., None], 1e-7)
    return small, weight


def _protection(source):
    """Use only the bundled confidence map. Do not request face geometry."""
    if source is None or min(source.width, source.height) < 2:
        return None
    try:
        from .segmentation import semantic_mask
        if source.alpha is None:
            small = engine.prepare_preview(source, 896)
        else:
            rgb, alpha = _proxy(source.rgb, source.alpha, 896)
            small = engine.Document("", rgb, alpha=alpha)
        return semantic_mask(small, "skin")
    except engine.RenderCancelled:
        raise
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        # An unavailable optional model still permits colour-only operation.
        return None


@dataclass(frozen=True)
class Scene:
    mid: float
    contrast: float
    toe: float
    shoulder: float
    colour: float
    vivid: float
    neutral_a: float
    neutral_b: float


def _measure(rgb, alpha, protection, direction):
    small, coverage = _proxy(rgb, alpha, 320)
    size = small.shape[1::-1]
    valid = coverage >= .05 if coverage is not None else np.ones(small.shape[:2], bool)
    if not valid.any():
        return None
    linear = engine.srgb_to_linear(small)
    lab = _lab(linear)
    light, a, b = lab[valid].T
    low, median, upper, top = np.percentile(light, [5, 50, 83, 98])
    dark = 1. - _ramp(.74 * median + .26 * upper, .27, .53)
    bright = _ramp(median, .62, .90)
    wide = _ramp(top - low, .53, .89)
    backlit = _ramp(top - median, .30, .60) * _ramp(top, .68, .96)
    chroma = np.hypot(a, b)
    colour = _ramp(np.percentile(chroma, 95), .004, .032)
    vivid = _ramp(np.percentile(chroma, 80), .08, .19)
    # Ignore detected skin when estimating room light. Never grade it to a
    # shared target. Express the conservative gain correction on neutral grey.
    if protection is not None:
        valid &= cv2.resize(protection, size, interpolation=cv2.INTER_AREA) < .12
    temp, tint, _ = _cast(linear, valid)
    gains = np.exp(np.array([temp, -tint, -temp], np.float32) * .003)
    _, da, db = _lab(gains.reshape(1, 1, 3) * .18)[0, 0]
    mid = direction.mid * (1. - .45 * bright - .24 * dark)
    mid += .105 * dark * (1. - .60 * backlit) - .06 * bright
    contrast = direction.contrast * (1. - .43 * wide - .18 * dark)
    return Scene(mid, contrast, direction.toe + .12 * backlit,
                 direction.shoulder + .09 * bright, colour, vivid,
                 float(da) * direction.neutral, float(db) * direction.neutral)


def _tile(rgb, guard, d, scene):
    light, a, b = cv2.split(_lab(engine.srgb_to_linear(rgb)))
    # Soft overlapping hue windows fade to zero on neutrals. No discrete
    # colour bins or hard skin-colour thresholds are used in the pixel path.
    chroma = np.sqrt(a * a + b * b + .00025)
    u, v = a / chroma, b / chroma
    green = np.clip((-.65 * u + .76 * v - .56) / .44, 0., 1.)
    blue = np.clip((-.38 * u - .92 * v - .52) / .48, 0., 1.)
    red = np.clip((.95 * u + .31 * v - .70) / .30, 0., 1.)
    if guard is None:
        guard = .45 * np.clip((.78 * u + .625 * v - .75) * 4., 0., 1.)
    # Deep code values have very little room left after display quantisation.
    # Fade the lift and tint into true black to keep the first steps separate.
    weight = light * (1. - light) * np.minimum(1., light * 6.)
    bend = (scene.mid + scene.contrast * (2. * light - 1.) +
            scene.toe * (1. - light) ** 3 - scene.shoulder * light ** 3)
    target = light + weight * bend * (1. - .33 * guard)
    palette = 1. - .83 * guard
    angle = palette * (d.rotate[0] * green + d.rotate[1] * blue + d.rotate[2] * red)
    sat = d.chroma + d.saturation[0] * green + d.saturation[1] * blue + d.saturation[2] * red
    # Give saturated light less gain, while retaining a deliberate reduction.
    sat -= np.maximum(sat, 0.) * np.minimum(1., .46 * scene.vivid + 2.8 * chroma)
    # Strong coloured light falls on the whole subject. Keep hue protection
    # but let the negative saturation direction follow the scene more closely.
    follow = np.clip((chroma - .065) * 7., 0., 1.)
    reduce = palette + (.19 + .43 * follow) * guard
    gain = (1. + np.where(sat < 0., reduce, palette) * sat) / np.sqrt(1. + angle * angle)
    gain *= 1. + .38 * (target - light) / np.maximum(light, .001)
    mix = np.clip((light - .26) / .57, 0., 1.)
    mix *= mix * (3. - 2. * mix)
    strength = 4. * weight * palette * scene.colour * (1. - .32 * scene.vivid)
    da = d.shadow[0] + mix * (d.highlight[0] - d.shadow[0]) + scene.neutral_a
    db = d.shadow[1] + mix * (d.highlight[1] - d.shadow[1]) + scene.neutral_b
    graded = _display(target, gain * (a - angle * b) + strength * da,
                      gain * (b + angle * a) + strength * db)
    # Preserve spacing at the bright end even when just one channel is
    # already near white. Scale all channels together and allow darkening.
    old_peak = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    peak = np.maximum(np.maximum(graded[..., 0], graded[..., 1]), graded[..., 2])
    risk = np.clip((old_peak - .82) / .18, 0., 1.)
    risk *= risk * (3. - 2. * risk)
    graded *= (1. - risk * np.maximum(peak - old_peak, 0.) / np.maximum(peak, .001))[..., None]
    # Avoid quantising very dark, coloured texture into black.
    floor = np.clip((old_peak - .005) / .04, 0., 1.)
    return rgb + (graded - rgb) * floor[..., None]


def apply(rgb, identifier, amount, source=None, checkpoint=None):
    direction = DIRECTIONS[identifier]
    guard = _protection(source)
    if checkpoint:
        checkpoint()
    scene = _measure(rgb, source.alpha if source else None, guard, direction)
    if scene is None:
        return rgb
    h, w = rgb.shape[:2]
    rows = max(1, _TILE_PIXELS // w)
    result = np.empty(rgb.shape, np.float32)
    if guard is not None and guard.shape != (h, w):
        # Keep the mask bounded on large exports. OpenCV remap has a signed
        # 16-bit dimension limit, so use resize for very wide panoramas.
        if w >= 32767:
            guard = cv2.resize(guard, (w, h))
        else:
            xs = (np.arange(w, dtype=np.float32) + .5) * (guard.shape[1] / w) - .5
            ys = (np.arange(h, dtype=np.float32) + .5) * (guard.shape[0] / h) - .5
            rows = min(rows, 32766)
    for start in range(0, h, rows):
        if checkpoint:
            checkpoint()
        section = slice(start, start + rows)
        block = rgb[section]
        mask = None
        if guard is not None:
            if guard.shape == (h, w):
                mask = guard[section]
            else:
                mask = cv2.remap(guard, *np.meshgrid(xs, ys[section]), cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        graded = _tile(block, mask, direction, scene)
        result[section] = block + (graded - block) * (amount * .01)
    return np.clip(result, 0., 1., out=result)
