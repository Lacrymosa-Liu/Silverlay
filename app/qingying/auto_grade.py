"""Adaptive digital colour directions on the editor's display-sRGB layer.

Only the direction and its strength are recipe data. Measure the current
frame again for each image, after the photographer's exposure and WB edits.
No camera gains, segmentation maps or measured offsets travel with a preset.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os

import cv2
import numpy as np

from . import engine
from .auto_meter import _cast, _protection, _proxy, _ramp, _shade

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
_COLOUR_RADIUS = 2
_TILE_PIXELS = 160_000
_PARALLEL_PIXELS = 600_000
_PARALLELISM = min(3, max(1, (os.cpu_count() or 1) - 1))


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
    structure: float = 0.
    density: float = 0.


DIRECTIONS = {
    "auto_air": Direction(.22, -.17, .19, .08, -.11, (-.012, -.016), (.003, .004),
                          (.18, -.13, -.04), (-.11, .10, .015), .32),
    "auto_documentary": Direction(.004, .46, .12, .165, .12, (-.003, -.005), (.002, .006),
                                  (-.035, .02, .01), (-.095, .06, -.07), .62, .44, .24),
    "auto_retro": Direction(.056, .10, .52, .42, -.19, (.006, .012), (.014, .031),
                            (-.23, -.13, .09), (-.14, -.16, .19), .16),
    "auto_cinema": Direction(-.135, .38, .16, .33, -.055, (-.023, -.022), (.012, .018),
                             (.27, -.23, .075), (-.32, .11, .105), .22),
    "auto_studio": Direction(.192, .415, .185, .415, .17, (.002, -.009), (.004, .001),
                             (.07, .105, -.060), (-.19, .02, -.03), .78, .20, .52),
    "auto_silver": Direction(-.008, .39, .465, .17, -.57, (.001, -.020), (-.007, -.007),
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
    structure: np.ndarray | None
    noise: float
    fill: float
    lift: float
    density: tuple[float, float] | None
    shade: tuple[float, float, float] | None


def _structure(light, coverage, strength):
    """Separate gentle changes in illumination without sharpening fine noise."""
    if not strength or min(light.shape) < 12:
        return None
    # Work at a fixed fraction of the photo. Suppress narrow detail below
    # the fine scale, broad transitions above the coarse one, and large
    # jumps at silhouettes. Normalise both kernels by visible coverage.
    sigma = max(light.shape) * .019

    def smooth(values, radius):
        if coverage is None:
            return cv2.GaussianBlur(values, (0, 0), radius)
        visible = cv2.GaussianBlur(values * coverage, (0, 0), radius)
        return visible / np.maximum(cv2.GaussianBlur(coverage, (0, 0), radius), 1e-6)

    fine = smooth(light, max(.65, sigma * .16))
    mean = smooth(light, sigma)
    var = np.maximum(smooth(light * light, sigma) - mean * mean, 0.)
    band = fine - mean
    return 4. * strength * band / (1. + var / .003 + (band / .055) ** 2)


def _chroma_noise(lab, valid, metadata):
    """Estimate how much extra saturation the developed RAW can tolerate."""
    if not metadata.get("raw") or min(lab.shape[:2]) < 8:
        return 0.
    # ISO alone is inconclusive. A small sensor can already be noisy at
    # moderate gain. Re-measure after any user-selected noise reduction.
    iso = metadata.get("iso_speed")
    sensitivity = _ramp(iso, 200., 800.) if iso else 1.
    if not sensitivity:
        return 0.
    smooth = cv2.GaussianBlur(lab, (5, 5), 1.1)
    light = smooth[..., 0]
    gradient = (np.abs(cv2.Sobel(light, cv2.CV_32F, 1, 0)) +
                np.abs(cv2.Sobel(light, cv2.CV_32F, 0, 1)))
    flat = valid & (light > .16) & (light < .90) & (gradient < .13)
    if flat.sum() < max(128, .03 * valid.size):
        return 0.
    residual = (lab - smooth)[flat]
    chroma = np.median(np.hypot(residual[:, 1], residual[:, 2]))
    # Foliage and textured fabric often have a strong lightness residual.
    relative = chroma / (.001 + np.median(np.abs(residual[:, 0])))
    if not iso:
        # Some mobile RAWs omit sensitivity. Require strong colour evidence
        # relative to the lightness texture before limiting additional gain.
        return _ramp(chroma, .0035, .0055) * _ramp(relative, .9, 1.35)
    return sensitivity * _ramp(chroma, .003, .007) * _ramp(relative, .55, .85)


def _cast_votes(pick, selected, value, blue_red):
    """Summarise the log blue/red ratio on locally bright surfaces.

    Use overlapping cells to limit changes with a small crop. A 3 by 3
    box on the reduced grid gives each sample a vote in nine cells.
    """
    field = np.zeros((*pick.shape, 3), np.float32)
    weight = value ** 8 * selected
    field[pick] = np.stack([selected, weight, weight * blue_red], axis=1)
    cells = cv2.resize(field, (36, 36), interpolation=cv2.INTER_AREA)
    coverage, energy, weighted = cv2.split(cv2.blur(cells, (3, 3)))
    keep = coverage > .001
    vote = weighted[keep] / np.maximum(energy[keep], 1e-12)
    confidence = np.minimum(1., coverage[keep] / .055)
    order = np.argsort(vote)
    total = np.cumsum(confidence[order], dtype=np.float64)
    if not len(total):
        return 0., 0., 0.
    quantile = total / total[-1]

    def trimmed(start, end):
        widths = np.diff(np.clip(quantile, start, end), prepend=start)
        return np.sum(widths * vote[order]) / (end - start)

    # Average quantile bands rather than picking the boundary between
    # surfaces of different colours. The lower band limits the influence
    # of a large area of sky in the lit part of the frame.
    return total[-1] / 9., trimmed(.08, .32), trimmed(.33, .67)


def _shade_cast(linear, lab, valid, protection):
    """Look for cool illumination in the shade of a backlit RAW portrait.

    The subject can establish a lighting gap, never the colour of light.
    Estimate that from local highlights on surrounding surfaces in shade
    compared with the bright part of the scene.
    """
    if protection is None or min(valid.shape) < 20:
        return None
    light = lab[..., 0]
    mask = cv2.resize(protection, valid.shape[::-1], interpolation=cv2.INTER_AREA)
    ambient, subject = valid & (mask < .12), valid & (mask > .78)
    if min(ambient.sum(), subject.sum()) < 32:
        return None
    white = float(np.percentile(light[ambient], 94))
    # The high-confidence core can vary when an adjacent frame has a
    # different crop. Use a wider, continuous weight to assess its size.
    area = np.clip((mask[valid] - .35) * 2., 0., 1.).mean()
    support = _ramp(white, .48, .68) * _ramp(area, .001, .005)
    if not support:
        return None
    ratio = np.percentile(light[subject], 65) / white
    support *= _ramp(ratio, .12, .24) * (1. - _ramp(ratio, .62, .84))
    if not support:
        return None
    # Estimate ambient light away from the subject. Suppress individual
    # samples of blue sky glimpsed through branches, and isolated noise.
    kernel = (2 * round(.038 * max(light.shape)) + 1,) * 2
    weights = ambient.astype(np.float32)
    mean = cv2.blur(light * weights, kernel) / np.maximum(.001, cv2.blur(weights, kernel))
    rgb = cv2.GaussianBlur(linear * weights[..., None], (5, 5), .9)
    rgb /= np.maximum(.001, cv2.GaussianBlur(weights, (5, 5), .9))[..., None]
    peak = rgb.max(axis=2)
    pick = ambient & (rgb.min(axis=2) > .13 * peak) & (peak < .96)
    r, g, b = np.log(np.maximum(rgb[pick], 1e-7)).T
    if not len(r):
        return None
    value = _lab(rgb[pick])[:, 0]
    neutral = (np.abs(g - .5 * (r + b)) < .21) & (value > .15)
    background = mean[pick] / white
    value /= white
    dim = neutral & (background > .19) & (background < .60) & (value < .78) & (value > 1.085 * background)
    lit = neutral & (value > .75) & (value < 1.08)
    # Suppress narrow strips of colour at the edge. The correction should
    # not hinge on whether a sliver of sky, glass or water was cropped off.
    y, x = np.nonzero(pick)
    border = np.minimum(np.minimum(y + .5, light.shape[0] - y - .5) / light.shape[0],
                        np.minimum(x + .5, light.shape[1] - x - .5) / light.shape[1])
    coverage = np.minimum(1., border * 8.)
    support *= _ramp(min(coverage[dim].sum(), coverage[lit].sum()) / valid.sum(), .0025, .016)
    if not support:
        return None

    count, lower, centre = _cast_votes(pick, dim, value, b - r)
    lit_count, reference, _ = _cast_votes(pick, lit, value, b - r)
    support *= _ramp(min(count, lit_count), 3., 16.)
    separation = centre - max(0., reference)
    evidence = _ramp(lower, -.50, .02) * _ramp(separation, .10, .36)
    if not support or not evidence:
        return None
    # A blue object in shade is not necessarily evidence of a blue
    # illuminant. Veto a warming shift when protected colours are
    # already warm. Only ambient surfaces can request a correction.
    foreground = lab[subject]
    chromaticity = foreground[:, 1:] / np.maximum(foreground[:, :1], .1)
    warmth = np.percentile(chromaticity @ np.array([.41, .91], np.float32), 55)
    red = np.median(chromaticity[:, 0])
    limit = (1. - _ramp(warmth, -.015, .045)) * (1. - _ramp(red, .034, .075))
    # A completely achromatic patch is ambiguous even in front of a
    # large blue surface. Do not introduce colour on that evidence alone.
    limit *= _ramp(np.median(np.hypot(*chromaticity.T)), .005, .023)
    if not limit:
        return None
    delta = min(.16 * limit, .38 * centre * evidence) * support
    # Measure the red/blue displacement on a unit neutral, then scale
    # the correction by output lightness in the pixel pass.
    gains = np.exp(np.array([delta, 0., -delta], np.float32))
    _, da, db = _lab(gains)
    return white, float(da), float(db)


def _raw_lift(base_lab, reference, valid, protection, direction, metadata):
    """Budget a display curve for a dark, unnormalised camera decode.

    Work from the as-shot exposure. Recomputing this allowance on the
    edited layer could undo the photographer's exposure or shadow edits.
    """
    light = base_lab[..., 0]
    samples = light[valid]
    low, median, upper, high = np.percentile(samples, [4, 50, 85, 96])
    # Broad tones dominate the key. Single lamps in a dark restaurant
    # do not define diffuse white. Leave a flat field or lens cap alone.
    key = .28 * median + .52 * upper + .20 * high
    room = 2.35 * max(0., .69 - key)
    signal = _ramp(high - low, .105, .32) * _ramp(upper, .13, .29)
    if not signal:
        return 0., None
    if protection is not None:
        subject = valid & (cv2.resize(protection, valid.shape[::-1], interpolation=cv2.INTER_AREA) > .78)
        if subject.sum() >= 32:
            # Require independent support for extra fill. A dark object
            # against the sky may be an intentional silhouette.
            ratio = np.median(light[subject]) / high
            deep = 1. - _ramp(ratio, .22, .49)
            if deep:
                room += .55 * deep * _shade(reference, valid, protection)
    # Meter noise at the same exposure as the key. A positive exposure
    # edit raises the noise floor too. It must not switch off the lift.
    noise = _chroma_noise(base_lab, valid, metadata)
    response = .72 + 1.62 * direction.mid
    lift = .54 * min(.91, float(room)) * signal * response * (1. - .63 * noise)
    # On a broad capture, lifting an already elevated shadow floor can
    # flatten the lower midtones. Average a band of dark pixels so a
    # thin black border crossing the fourth percentile cannot turn the
    # correction on or off. Both anchors precede manual exposure edits.
    strength = direction.density * _ramp(lift, .045, .21) * (1. - noise)
    if not strength:
        return lift, None
    count = max(1, round(samples.size * .08))
    floor = float(np.partition(samples, count - 1)[:count].mean())
    strength *= _ramp(floor, .075, .18) * (1. - _ramp(floor, .28, .48))
    strength *= _ramp(high - floor, .22, .44)
    density = (strength, min(.55, .37 + .64 * floor)) if strength else None
    return lift, density


def _measure(rgb, alpha, protection, direction, metadata, source=None):
    small, coverage = _proxy(rgb, alpha, 320)
    size = small.shape[1::-1]
    valid = coverage >= .05 if coverage is not None else np.ones(small.shape[:2], bool)
    if not valid.any():
        return None
    linear = engine.srgb_to_linear(small)
    lab = _lab(linear)
    noise = _chroma_noise(lab, valid, metadata)
    lift = 0.
    density = None
    shade = None
    reference = None
    if source is not None and (protection is not None or metadata.get("raw")):
        original, _ = _proxy(source.rgb, source.alpha, max(valid.shape))
        if original.shape[:2] == valid.shape:
            reference = engine.linear_to_srgb(original)
            if metadata.get("raw"):
                base_lab = _lab(original)
                lift, density = _raw_lift(base_lab, reference, valid, protection, direction, metadata)
                shade = _shade_cast(original, base_lab, valid, protection)
    fill = _shade(small, valid, protection, reference) * (1. - .57 * noise)
    light, a, b = lab[valid].T
    low, median, upper, top = np.percentile(light, [5, 50, 83, 98])
    dark = 1. - _ramp(.74 * median + .26 * upper, .27, .53)
    bright = _ramp(median, .62, .90)
    wide = _ramp(top - low, .53, .89)
    backlit = _ramp(top - median, .30, .60) * _ramp(top, .68, .96)
    chroma = np.hypot(a, b)
    # A single percentile switches abruptly when a small, colourful subject
    # crosses the corresponding fraction of the frame. Average the upper
    # tail with a cap, so the palette fades smoothly into monochrome.
    n = max(1, round(chroma.size * .065))
    colour = _ramp(np.minimum(np.partition(chroma, -n)[-n:], .038).mean(), .005, .034)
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
    contrast *= 1. - .31 * noise
    return Scene(mid, contrast, direction.toe + .12 * backlit,
                 direction.shoulder + .09 * bright, colour, vivid,
                 float(da) * direction.neutral, float(db) * direction.neutral,
                 _structure(lab[..., 0], coverage, direction.structure * (1. - .75 * noise)),
                 noise, fill, lift, density, shade)


def _local_colour(lab, alpha):
    """Estimate how far a *new* colour contribution can follow the local mean."""
    light, a, b = cv2.split(lab)
    # For each centre p, measure E[|q - p|²] over nearby visible pixels q.
    # Use the same Oklab metric for the moments, with lower weight on
    # lightness. Include both local variance and deviation from the mean
    # so that a thin line through a uniform region also rejects mixing.
    size = (2 * _COLOUR_RADIUS + 1,) * 2
    moments = cv2.merge((lab, .1 * light * light + a * a + b * b))
    if alpha is not None:
        moments *= alpha[..., None]
    mean = cv2.blur(moments, size)
    if alpha is not None:
        mean /= np.maximum(cv2.blur(alpha, size), 1e-7)[..., None]
    ml, ma, mb, energy = cv2.split(mean)
    distance = energy + .1 * light * (light - 2. * ml) + a * (a - 2. * ma) + b * (b - 2. * mb)
    agreement = np.maximum(0., 1. - (distance / .001) ** 2)
    agreement *= np.minimum(1., (a * a + b * b) / .00005)
    return agreement * (ma - a), agreement * (mb - b)


def _tile(rgb, guard, d, scene, structure, core=slice(None), alpha=None):
    lab = _lab(engine.srgb_to_linear(rgb))
    rgb = rgb[core]
    light, a, b = cv2.split(lab[core])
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
    if structure is not None:
        bend += structure * (1. - .55 * guard)
    target = light + weight * bend * (1. - .33 * guard)
    if scene.fill:
        # Apply one smooth global bend. The measurement never becomes
        # a bright outline around the confidence map.
        target += weight * scene.fill * (.56 + .64 * d.mid) * (1. - light) ** 2
    if scene.lift:
        # The slope stays positive over [0, 1]. Raise diffuse tones with
        # a gentle toe and let the correction die out at specular white.
        lift = scene.lift * target * (1. - target * target) ** 2 * np.minimum(1., light * 7.)
        target += lift
        if scene.density:
            # Toe and upper curve meet with zero slope on their blend
            # weights. Deep values and white remain anchored.
            strength, knee = scene.density
            mix = np.clip((target - .10) / (knee - .10), 0., 1.)
            mix *= mix * (3. - 2. * mix)
            toe = np.maximum(0., target - .09)
            toe *= toe / (toe + .07)
            offset = strength * (.46 * mix * target * (1. - target) ** 2 - (1. - mix) * toe)
            target += offset
            lift = np.maximum(0., lift + offset)
    palette = 1. - .83 * guard
    angle = palette * (d.rotate[0] * green + d.rotate[1] * blue + d.rotate[2] * red)
    sat = d.chroma + d.saturation[0] * green + d.saturation[1] * blue + d.saturation[2] * red
    # Give saturated light less gain, while retaining a deliberate reduction.
    sat -= np.maximum(sat, 0.) * np.minimum(1., .46 * scene.vivid + 2.8 * chroma + scene.noise)
    # Strong coloured light falls on the whole subject. Keep hue protection
    # but let the negative saturation direction follow the scene more closely.
    follow = np.clip((chroma - .065) * 7., 0., 1.)
    reduce = palette + (.19 + .43 * follow) * guard
    gain = (1. + np.where(sat < 0., reduce, palette) * sat) / np.sqrt(1. + angle * angle)
    response = .38 * (1. - .65 * scene.noise)
    factor = 1. + response * (target - light) / np.maximum(light, .001)
    if scene.lift:
        # Avoid grey shadows after a substantial lift. Noise should not
        # receive the same extra chroma as coherent material colour.
        without_lift = factor - response * lift / np.maximum(light, .001)
        factor *= 1. + .46 * (1. - scene.noise) * lift / np.maximum(light, .04)
        # Preserve source chroma. Only the positive gain attributable to
        # display lift can follow the local colour instead of the noise.
        extra = np.maximum(factor - np.maximum(1., without_lift), 0.)
        da, db = _local_colour(lab, alpha)
        a = a * factor + extra * da[core]
        b = b * factor + extra * db[core]
    else:
        gain *= factor
    mix = np.clip((light - .26) / .57, 0., 1.)
    mix *= mix * (3. - 2. * mix)
    strength = 4. * weight * palette * scene.colour * (1. - .32 * scene.vivid)
    da = d.shadow[0] + mix * (d.highlight[0] - d.shadow[0]) + scene.neutral_a
    db = d.shadow[1] + mix * (d.highlight[1] - d.shadow[1]) + scene.neutral_b
    out_a = gain * (a - angle * b) + strength * da
    out_b = gain * (b + angle * a) + strength * db
    if scene.shade:
        white, shift_a, shift_b = scene.shade
        # A continuous lightness band avoids outlining the measured
        # region. Retain the colour of water, sky and saturated clothing.
        band = np.clip((.77 - light / white) / .36, 0., 1.)
        band *= band * (3. - 2. * band)
        rich = np.clip((chroma / np.maximum(light, .1) - .08) * 5.5, 0., 1.)
        band *= 1. - rich * rich * (3. - 2. * rich)
        shift = target * band * d.neutral * scene.colour
        out_a += shift * shift_a
        out_b += shift * shift_b
    graded = _display(target, out_a, out_b)
    # Shoulder for the strongest display channel. Even a midtone can
    # reach white after a large RAW lift. Scale RGB together and allow
    # darkening. For a fixed input peak the knee has unit slope, followed
    # by a rational rolloff. Both its value and the result increase with
    # input brightness. An absolute threshold here can reverse a blue ramp.
    old_peak = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    peak = np.maximum(np.maximum(graded[..., 0], graded[..., 1]), graded[..., 2])
    room = np.maximum(.99 - old_peak, 0.)
    knee = old_peak + .60 * room
    tail = .40 * room
    excess = np.maximum(peak - knee, 0.)
    ceiling = np.minimum(peak, knee) + tail * excess / np.maximum(tail + excess, 1e-7)
    graded *= (ceiling / np.maximum(peak, 1e-7))[..., None]
    np.minimum(graded, ceiling[..., None], out=graded)  # one-ulp multiply error
    # Avoid quantising very dark, coloured texture into black.
    floor = np.clip((old_peak - .005) / .04, 0., 1.)
    return rgb + (graded - rgb) * floor[..., None]


def _sample_rows(field, h, w):
    """Bilinearly expand a bounded guide, using absolute pixel centres."""
    if field is None:
        return lambda section: None
    # OpenCV remap has a signed 16-bit dimension limit.
    if w >= 32767 and field.shape != (h, w):
        field = cv2.resize(field, (w, h))
    if field.shape == (h, w):
        return lambda section: field[section]
    xs = (np.arange(w, dtype=np.float32) + .5) * (field.shape[1] / w) - .5
    ys = (np.arange(h, dtype=np.float32) + .5) * (field.shape[0] / h) - .5

    def sample(section):
        return cv2.remap(field, *np.meshgrid(xs, ys[section]), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return sample


def apply(rgb, identifier, amount, source=None, checkpoint=None):
    direction = DIRECTIONS[identifier]
    guard = _protection(source)
    if checkpoint:
        checkpoint()
    alpha = source.alpha if source else None
    scene = _measure(rgb, alpha, guard, direction,
                     source.metadata if source else {}, source)
    if scene is None:
        return rgb
    h, w = rgb.shape[:2]
    # Divide the same working set between strips, including the caller.
    workers = _PARALLELISM if h * w >= _PARALLEL_PIXELS else 1
    rows = min(32766, max(1, _TILE_PIXELS // (workers * w)))
    result = np.empty(rgb.shape, np.float32)
    mask = _sample_rows(guard, h, w)
    structure = _sample_rows(scene.structure, h, w)
    margin = _COLOUR_RADIUS if scene.lift else 0

    def process(start):
        section = slice(start, start + rows)
        block = rgb[section]
        # Read the same neighbours across strip boundaries in every mode.
        extended = slice(max(0, start - margin), start + rows + margin)
        offset = start - extended.start
        graded = _tile(rgb[extended], mask(section), direction, scene, structure(section),
                       slice(offset, offset + len(block)), alpha[extended] if alpha is not None else None)
        result[section] = block + (graded - block) * (amount * .01)

    if workers == 1:
        for top in range(0, h, rows):
            if checkpoint:
                checkpoint()
            process(top)
    else:
        # Share read-only guides, write disjoint rows. Keep cancellation on
        # the calling thread and never queue more than the current band.
        with ThreadPoolExecutor(max_workers=workers - 1, thread_name_prefix="grade") as pool:
            for top in range(0, h, workers * rows):
                if checkpoint:
                    checkpoint()
                band = range(top + rows, min(h, top + workers * rows), rows)
                active = [pool.submit(process, offset) for offset in band]
                process(top)
                for future in active:
                    future.result()
    return np.clip(result, 0., 1., out=result)
