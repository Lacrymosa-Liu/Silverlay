"""CPU photographic detail controls for linear-light sRGB documents.

Denoising precedes grading and film grain. Its luminance and two opponent
colour channels share the same multiscale decomposition but independent noise
estimates. Spatial operators avoid cross-tile borders by overlapping windows.
"""
from __future__ import annotations

import cv2
import numpy as np

_LUMA = np.array([.2126, .7152, .0722], np.float32)


def _tiles(shape, *, margin=160, budget=2_200_000):
    """Tile starts align with all five pyramid levels, including odd frames."""
    h, w = shape[:2]
    cols = min(w, 6144)
    rows = max(128, (budget // cols) // 32 * 32)
    for y in range(0, h, rows):
        for x in range(0, w, cols):
            bottom, right = min(y + rows, h), min(x + cols, w)
            x0, y0 = max(0, x - margin), max(0, y - margin)
            source = (slice(y0, min(h, bottom + margin)), slice(x0, min(w, right + margin)))
            inside = (slice(y - y0, bottom - y0), slice(x - x0, right - x0))
            dest = (slice(y, bottom), slice(x, right))
            yield source, inside, dest


def _probe(linear):
    """Collect unscaled patches. A resize would underestimate pixel noise."""
    h, w = linear.shape[:2]
    if h * w <= 262144:
        return linear
    ph, pw = min(h, 80), min(w, 80)
    xs = np.linspace(0, w - pw, min(7, max(w // pw, 1)), dtype=int)
    ys = np.linspace(0, h - ph, min(6, max(h // ph, 1)), dtype=int)
    return np.concatenate([np.concatenate([linear[y:y+ph, x:x+pw] for x in xs], axis=1) for y in ys])


def _bands(plane, levels):
    for _ in range(levels):
        if min(plane.shape) < 3:
            break
        small = cv2.pyrDown(plane)
        yield plane - cv2.pyrUp(small, dstsize=plane.shape[::-1])
        plane = small


def _noise(plane, color):
    # 1 / Phi^-1(.75) maps Gaussian median absolute deviation to sigma.
    ceilings = (1., 1.12, .77, .43, .23) if color else (1., .57, .31)
    sigmas = []
    for level, residual in enumerate(_bands(plane, len(ceilings))):
        sigma = 1.4826 * float(np.median(np.abs(residual)))
        floor = (1.25 if color else .8) / 255 * .75 ** level
        # A textured scene is not necessarily noisy. Avoid inferring excess
        # coarse noise from architectural edges, freckles and hair contours.
        if level:
            sigma = min(sigma, sigmas[0] * ceilings[level] + .15 / 255)
        sigmas.append(max(floor, sigma))
    return sigmas


def _shadow_weight(probe, sigmas, strength):
    """Estimate extra fine noise in shadows once, shared by all tiles."""
    if not sigmas or strength <= .4 or sigmas[0] * 255 <= 7.:
        return 0.
    level = cv2.blur(probe, (13, 13))
    dark = level < .23
    middle = (level >= .34) & (level <= .66)
    if min(int(dark.sum()), int(middle.sum())) < 600:
        return 0.
    band = next(_bands(probe, 1), None)
    if band is None:
        return 0.
    # Compare the same signal at two intensities. A global noise estimate
    # alone can leave correlated demosaic grain in the shadows after the
    # nonlinear display conversion. Limit the effect of a blank midtone.
    low = float(np.median(np.abs(band[dark])))
    mid = float(np.median(np.abs(band[middle])))
    ratio = low / max(mid, sigmas[0] * .57)
    excess = min(1., max(0., (ratio - 1.07) / .22))
    return excess * min(1., (sigmas[0] * 255. - 7.) / 5.) * min(1., (strength - .4) / .26)


def _coherence(plane):
    """Squared structure-tensor anisotropy, including oblique hair and lashes."""
    smooth = cv2.GaussianBlur(plane, (5, 5), .7)
    dx = cv2.Sobel(smooth, -1, 1, 0)
    dy = cv2.Sobel(smooth, -1, 0, 1)
    # Differentiate before lowering the resolution so that thin, similarly
    # oriented strands still contribute to the tensor.
    xx = cv2.blur(cv2.pyrDown(dx * dx), (7, 7))
    yy = cv2.blur(cv2.pyrDown(dy * dy), (7, 7))
    xy = cv2.blur(cv2.pyrDown(dx * dy), (7, 7))
    coherence = ((xx - yy)**2 + 4. * xy**2) / ((xx + yy)**2 + 1.e-7)
    return cv2.pyrUp(np.clip((coherence - .11) / .38, 0., 1.), dstsize=plane.shape[::-1])


def _shadow_masks(plane, detail, sigma, weight):
    """Protect single strands and isolated lights, then coherent texture."""
    line = np.maximum(np.abs(cv2.blur(detail, (13, 1))), np.abs(cv2.blur(detail, (1, 13))))
    diagonal = np.eye(11, dtype=np.float32) / 11.
    for kernel in (diagonal, np.fliplr(diagonal)):
        np.maximum(line, np.abs(cv2.filter2D(detail, -1, kernel)), out=line)
    np.maximum(line, detail * .235, out=line)
    keep = np.clip((line / sigma - .80) * 1.42, 0., 1.)
    shade = np.clip((.445 - cv2.blur(plane, (13, 13))) / .265, 0., 1.) * weight
    shade *= 1. - keep
    texture = _coherence(plane)
    return shade * (1. - texture), texture * shade


def _noise_delta(plane, sigmas, strength, color, scale, *, shadow_weight=0.):
    """Soft attenuation of weak Laplacian coefficients, not a global blur."""
    if not sigmas:
        return np.zeros_like(plane)
    noisy = float(np.clip((sigmas[0] * 255 - 3) / 9, 0., 1.))
    amount = 1 - (1 - strength) ** (2.15 if color else 1.22)
    if color:
        threshold = 1.05 + .77 * strength
    else:
        amount *= .75 + .25 * noisy
        threshold = .60 + .34 * strength + .33 * noisy
    # Native pixel noise decays when preparing smaller previews. Suppress
    # progressively fewer frequency bands so previews still show foliage.
    n_bands = max(.3, len(sigmas) + np.log2(max(.01, scale)))
    removed = []
    for level, detail in enumerate(_bands(plane, len(sigmas))):
        if level >= n_bands:
            break
        sigma = sigmas[level]
        # Large isolated demosaic errors can swamp an energy mean. Limit their
        # influence at high noise so the surrounding sky stays evenly clean.
        if noisy > 0:
            radius = 7
            energy = cv2.blur(np.minimum(detail * detail, ((8. - noisy * 4.5) * sigma) ** 2),
                              (radius, radius))
        else:
            energy = cv2.blur(detail * detail, (5, 5))
        if not color and not level and shadow_weight > 0.:
            # Apply the confidence only on the finest band. The effective
            # attenuation never exceeds 1, including at maximum strength.
            mask, texture = _shadow_masks(plane, detail, sigma, shadow_weight)
            detail *= 1. - .17 * texture
            energy /= (1. + .55 * mask) ** 2
            detail *= 1. + mask * (.67 * (1. - amount))
            del mask, texture
        if not color and level == 2 and noisy > 0 and strength > .35:
            # A coarse, coherent contour is evidence of real structure even
            # when the finest levels are grain dominated. Protect only the two
            # medium bands around it. Keep the finest noise and flat skies
            # under the original shrinkage rule.
            protect = min(1., max(0., (sigmas[0] * 255 - 6.) / 6.))
            protect *= min(1., (strength - .35) / .28) * min(1., n_bands - level)
            if protect > 0:
                confidence = np.clip((energy / (sigma*sigma) - .92) / 1.4, 0., 1.)
                confidence = cv2.GaussianBlur(confidence, (0, 0), .95)
                confidence *= protect
                detail *= 1. - .70 * confidence
                previous = removed[-1]
                previous *= 1. - .34 * cv2.pyrUp(confidence, dstsize=previous.shape[::-1])
        energy /= (sigma * threshold) ** 2
        energy -= .88
        np.maximum(energy, 0, out=energy)
        energy *= energy
        energy += 1.
        level_strength = min(1., n_bands - level)
        if level and not color:
            level_strength *= .52 + .48 * noisy
        detail *= (amount * level_strength) / energy
        removed.append(detail)
    if not removed:
        return np.zeros_like(plane)
    total = removed.pop()
    while removed:
        fine = removed.pop()
        fine += cv2.pyrUp(total, dstsize=fine.shape[::-1])
        total = fine
    return -total


def denoise_linear(linear, alpha, luma_amount, chroma_amount, checkpoint, scale=1.):
    """Return an owned linear RGB image. Do not alter source pixels or alpha."""
    from .engine import linear_to_srgb, srgb_to_linear
    sample = linear_to_srgb(_probe(linear))
    y = sample @ _LUMA
    luma_sig = _noise(y, False) if luma_amount else None
    shadow_weight = _shadow_weight(y, luma_sig, luma_amount / 100.)
    if chroma_amount:
        r_sig = _noise(sample[..., 0] - y, True)
        b_sig = _noise(sample[..., 2] - y, True)
    result = np.empty_like(linear, order="C")
    for source, inside, dest in _tiles(linear.shape):
        checkpoint()
        display = linear_to_srgb(linear[source])
        y = display @ _LUMA
        if alpha is not None:
            # A transparent edge should never lend its hidden RGB to a face.
            guard = cv2.erode(alpha[source], np.ones((17, 17), np.uint8))
        else:
            guard = None
        if chroma_amount:
            for channel, sigmas in ((0, r_sig), (2, b_sig)):
                delta = _noise_delta(display[..., channel] - y, sigmas, chroma_amount / 100., True, scale)
                if guard is not None:
                    delta *= guard
                display[..., channel] += delta
                display[..., 1] -= delta * (_LUMA[channel] / _LUMA[1])
        if luma_sig:
            delta = _noise_delta(y, luma_sig, luma_amount / 100., False, scale,
                                 shadow_weight=shadow_weight)
            if guard is not None:
                delta *= guard
            display += delta[..., None]
        linear_tile = srgb_to_linear(np.maximum(display[inside], 0))
        if guard is not None:
            unchanged = guard[inside] <= 0.
            linear_tile[unchanged] = linear[dest][unchanged]
        result[dest] = linear_tile
    return result


def highlight_shoulder(rgb, amount, checkpoint):
    """Smooth shoulder in linear light, preserving channel ratios above the knee."""
    span = .52 * amount / 100.
    if not span:
        return
    knee = 1. - span
    for _, _, dest in _tiles(rgb.shape, margin=0):
        checkpoint()
        block = rgb[dest]
        peak = np.maximum(np.maximum(block[..., 0], block[..., 1]), block[..., 2])
        delta = np.maximum(peak - knee, 0.)
        scale = np.minimum(1., (knee + delta / (1. + delta / span)) / np.maximum(peak, 1e-8))
        if amount < 15:
            # Feather the switch from channel clipping for overexposed pixels.
            scale = 1. + (scale - 1.) * (amount / 15.)
        block *= scale[..., None]


def _guided(guide, source, radius, eps):
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        return cv2.ximgproc.guidedFilter(guide, source, radius, eps)
    # Scalar guided-filter fallback for a minimal OpenCV build.
    size = (2 * radius + 1,) * 2
    mean_g = cv2.blur(guide, size)
    mean_s = cv2.blur(source, size)
    cov = cv2.blur(guide * source, size) - mean_g * mean_s
    var = cv2.blur(guide * guide, size) - mean_g * mean_g
    slope = cov / (var + eps)
    return cv2.blur(slope, size) * guide + cv2.blur(mean_s - slope * mean_g, size)


def _veil(small, y):
    """Conservative neutral-airlight dark channel with edge-aware refinement."""
    extent = max(y.shape)
    patch = max(3, round(extent * .014) | 1)
    dark = np.minimum(np.minimum(small[..., 0], small[..., 1]), small[..., 2])
    dark = cv2.erode(dark, np.ones((patch, patch), np.uint8))
    threshold = np.percentile(dark, 99.5)
    airlight = float(np.clip(np.percentile(y[dark >= threshold], 80), .64, .98))
    refined = _guided(y, dark, max(3, round(extent * .035)), .003)
    fraction = np.clip((refined - .018) / airlight, 0., .74)
    return airlight, fraction


def local_contrast(rgb, clarity, dehaze, checkpoint):
    """Adjust atmospheric contrast and mid-scale luminosity, in-place.

    Spatial maps use a fixed upper resolution so full-size export stays within
    memory bounds. The actual per-pixel colour change is applied at native size.
    """
    h, w = rgb.shape[:2]
    ratio = min(1., 1600 / max(h, w))
    small = (cv2.resize(rgb, (max(1, round(w * ratio)), max(1, round(h * ratio))),
                        interpolation=cv2.INTER_AREA) if ratio < 1. else rgb)
    y = small @ _LUMA
    extent = max(y.shape)
    if dehaze:
        airlight, veil = _veil(small, y)
        if dehaze > 0:
            fraction = veil * (.62 * dehaze / 100.)
            gain = fraction / (1. - fraction)
        else:
            gain = (.11 + .13 * veil) * (dehaze / 100.)
        if ratio < 1:
            gain = cv2.resize(gain, (w, h), interpolation=cv2.INTER_LINEAR)
    if clarity:
        medium = cv2.GaussianBlur(y, (0, 0), max(.45, .00068 * extent))
        base = _guided(medium, medium, max(2, round(.012 * extent)), .0064)
        tone = np.clip(4 * y * (1. - y), 0., 1.) ** .6
        detail = .11 * np.tanh((medium - base) * 10.) * tone * (clarity / 100.)
        if ratio < 1:
            detail = cv2.resize(detail, (w, h), interpolation=cv2.INTER_LINEAR)
    for _, _, dest in _tiles(rgb.shape, margin=0):
        checkpoint()
        tile = rgb[dest]
        if dehaze:
            lum = tile @ _LUMA
            k = gain[dest]
            delta = np.clip((lum - airlight) * k, -.27 * lum, .15)
            # Lower chroma gain suppresses casts in clear skies and warm skin.
            tile *= (1. + k * .46)[..., None]
            tile += (delta - .46 * lum * k)[..., None]
        if clarity:
            tile += detail[dest][..., None]
        np.clip(tile, 0, 1, out=tile)


def masked_sharpen(rgb, amount, mask, scale, checkpoint):
    """Protect flat areas and limit ringing without changing legacy sharpness."""
    fraction = mask / 100.
    out = np.empty_like(rgb, order="C")
    for source, inside, dest in _tiles(rgb.shape, margin=16):
        checkpoint()
        original = rgb[source]
        low = cv2.GaussianBlur(original, (0, 0), max(.2, .85 * scale))
        y = original @ _LUMA
        guide = cv2.GaussianBlur(y, (0, 0), max(.65, 1.25 * scale))
        dx = cv2.Sobel(guide, cv2.CV_32F, 1, 0, scale=.125)
        dy = cv2.Sobel(guide, cv2.CV_32F, 0, 1, scale=.125)
        gradient = cv2.magnitude(dx, dy)
        from . import pixels
        faster = pixels.sharpen(original, low, gradient, amount, fraction)
        if faster is not None:
            out[dest] = faster[inside]
            del faster
            continue
        fine = original - low
        k = np.clip((gradient - (.001 + .012 * fraction)) / (.012 + .02 * fraction), 0., 1.)
        k = k * k * (3 - 2 * k)
        # Transition continuously from the unmasked RGB operation toward
        # luminance-only sharpening. Strong edges get a bounded correction.
        signal = .065 * np.tanh((fine @ _LUMA) / .065)
        correction = fine * (1. - fraction) + (fraction * k * signal)[..., None]
        out[dest] = np.clip(original[inside] + correction[inside] * (amount * .012), 0, 1)
    return out
