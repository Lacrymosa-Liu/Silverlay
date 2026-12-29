"""Conservative metering for the standalone Balance and Auto WB commands.

The input is the unedited, as-shot, linear sRGB preview. Never transfer a
camera's gains to another photo or use a particular complexion as a target.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import engine

_Y = np.array([.2126, .7152, .0722], np.float32)
_EDITOR_EDGE = 1800


def editor_reference(doc):
    """Match desktop and batch RAW metering on a full-backed preview.

    A resized full demosaic and a reduced RAW decode can disagree,
    particularly in low light. Cache only on this preview, never globally.
    A caller explicitly supplying a native document retains native metering.
    """
    meta = doc.metadata
    if (not meta.get("raw") or meta.get("preview_only") or meta.get("raw_decoded_kelvin")
            or not doc.path or len(doc.source_hash) != 64):
        return doc
    # Use the recorded dimensions, independent of whether the full
    # document behind a reduced preview is still alive.
    edge = max(meta.get("original_width", 0), meta.get("original_height", 0))
    # engine._read_raw uses a reduced sensor decode only above this size.
    if edge < 2 * _EDITOR_EDGE or max(doc.width, doc.height) >= edge:
        return doc
    cached = getattr(doc, "_balance_reference", None)
    if cached is not None and cached.source_hash == doc.source_hash:
        return cached
    preview = engine.load_proxy(doc.path, _EDITOR_EDGE)
    if preview.source_hash != doc.source_hash:
        raise ValueError("原片内容已变更，无法进行自动光色校正")
    doc._balance_reference = preview
    return preview


def _ramp(value, low, high):
    x = min(1., max(0., (float(value) - low) / (high - low)))
    return x * x * (3. - 2. * x)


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


def _shade(rgb, valid, protection, source=None):
    """Estimate fill from the gap between subject and ambient highlights.

    An upper quantile allows lit skin to veto a lift even with deep shadows
    elsewhere on the subject. Ignore silhouettes, tiny detections and dark
    environments. No pixel or complexion is matched to a target value.
    """
    if protection is None:
        return 0.
    mask = cv2.resize(protection, valid.shape[::-1], interpolation=cv2.INTER_AREA)
    foreground = valid & (mask > .78)
    ambient = valid & (mask < .12)
    n, m = foreground.sum(), ambient.sum()
    if min(n, m) < 32:
        return 0.
    count = valid.sum()
    support = _ramp(n / count, .0005, .008) * _ramp(m / count, .04, .24)
    if support <= .12:
        return 0.
    # Measure the gap once against the unedited subject. Reclassifying a
    # scene as the photographer raises exposure can cancel the edit.
    change = 0.
    if source is not None:
        base, _ = _proxy(source.rgb, source.alpha, max(valid.shape))
        if base.shape[:2] == valid.shape:
            base = engine.linear_to_srgb(base)
            change = float(np.median((rgb[foreground] - base[foreground]) @ _Y))
            rgb = base
    subject = float(np.percentile(rgb[foreground] @ _Y, 85))
    background = float(np.percentile(rgb[ambient] @ _Y, 95))
    difference = _ramp(background - subject, .12, .44) * _ramp(background, .38, .74)
    detail = _ramp(subject, .06, .19) * (1. - _ramp(subject, .34, .57))
    fill = _ramp(support * difference * detail, .12, .95)
    if subject < .42 and background > .30 and fill < 1.:
        # A smaller subject in deep shade can still have distinct tones.
        # Count the range surviving a local average, excluding surrounding
        # sky from every window. Random sensor noise alone is not detail.
        side = 2 * max(1, round(max(mask.shape) / 160.)) + 1
        local = np.zeros(mask.shape, np.float32)
        local[foreground] = rgb[foreground] @ _Y
        mass = cv2.blur(foreground.astype(np.float32), (side, side))[foreground]
        means = cv2.blur(local, (side, side))[foreground] / mass
        low, median, high = np.percentile(means, [15, 50, 85])
        noise = np.median(np.abs(means - local[foreground]))
        # Above the sRGB toe, adding the transfer function offset to
        # each level keeps the ratios stable as the exposure varies.
        contrast = (high - low) / (median + .055)
        signal = _ramp(median, .014, .040) * _ramp((median + .055) / (background + .055), .10, .205)
        information = _ramp(contrast, .06, .16)
        information *= 1. - _ramp(noise / max(.001, high - low), .42, .85)
        visible = support * signal * information * _ramp(background, .30, .52)
        # A change of exposure scales both subject and environment.
        # Avoid withdrawing the detail-based estimate before the brighter
        # subject has enough light for the main estimate to take over.
        gap = (background - subject) / (background + .055)
        visible *= _ramp(gap, .38, .68) * (1. - _ramp(subject, .25, .42))
        fill = max(fill, visible)
    # The maximum supplemental lift is .074 in Oklab (about .085
    # in encoded luminance). Spend a previous lift more slowly so turning
    # up exposure still brightens the foreground, even at 100% strength.
    return fill * (1. - min(1., max(0., change / .12)))


def _cast(linear, valid):
    """Fit relative editor gains to spatially distributed near-neutrals.

    In log linear RGB, both gain axes are independent of exposure. Each tile
    votes once so a patch of clothing in one corner cannot dominate the
    frame. Conflicting illuminants lower confidence instead of averaging into
    an arbitrary tint. Use a fraction of a credible correction to retain mood.
    """
    peak = linear.max(axis=2)
    pick = valid & (peak < .91) & (peak > .088) & (linear.min(axis=2) > .74 * peak)
    count = int(pick.sum())
    if count < max(64, .004 * valid.sum()):
        return 0., 0., 0.
    h, w = valid.shape
    rows, cols = np.nonzero(pick)
    tile = (rows * 8 // h) * 8 + cols * 8 // w
    n = np.bincount(tile, minlength=64)
    good = n >= max(8, int(valid.sum() / 64 * .012))
    support = _ramp(good.sum(), 2, 16)
    if not support:
        return 0., 0., 0.
    r, g, b = np.log(linear[pick]).T
    offsets = (b - r, g - .5 * (r + b))
    axes = np.column_stack([np.bincount(tile, axis, minlength=64)[good] / n[good]
                            for axis in offsets])
    center = np.median(axes, axis=0)
    across = np.percentile(np.linalg.norm(axes - center, axis=1), 75)
    within = np.percentile(np.hypot(offsets[0] - center[0], offsets[1] - center[1]), 75)
    # A light wall can dominate every tile. Compare its votes with other
    # brightness levels, giving even a smaller grey object a veto. Square
    # root spacing also separates the useful steps in a low-key photograph.
    levels = np.sqrt(peak[pick])
    bands = (levels * 9).astype(np.int32)
    counts = np.bincount(bands)
    strong = counts >= max(24, .01 * count)
    if not strong.any():
        return 0., 0., 0.
    casts = np.column_stack([np.bincount(bands, axis)[strong] / counts[strong]
                             for axis in offsets])
    disagreement = np.linalg.norm(casts - center, axis=1).max()
    spread = max(across, .67 * within, disagreement)
    q10, q90 = np.percentile(levels, [10, 90])
    support *= _ramp(q90 - q10, .025, .17)
    confidence = support * (1. - _ramp(spread, .034, .135))
    if confidence < .07:
        return 0., 0., 0.
    temp, tint = np.clip(center / [.006, .003], [-20., -15.], [20., 15.])
    return float(temp * .70 * confidence), float(tint * .70 * confidence), confidence


def _sample(doc):
    preview = engine.prepare_preview(doc, 520)
    valid = (preview.alpha >= .98 if preview.alpha is not None
             else np.ones(preview.rgb.shape[:2], bool))
    return preview.rgb, valid


def _meter_cast(doc, linear, valid):
    """Look for repeated neutral colours across tones in an as-shot RAW.

    A large pale wall can outvote smaller areas of neutral material in a
    spatial average. Look for a second kind of support in the camera image.
    Do not infer the illuminant of an already graded RGB layer this way.
    """
    spatial = _cast(linear, valid)
    count = int(valid.sum())
    if not doc.metadata.get("raw") or doc.metadata.get("raw_decoded_kelvin") or count < 128:
        return spatial
    repeated = _repeated_cast(linear, valid, count, spatial)
    if repeated is not None:
        return repeated
    if spatial[2] or doc.alpha is not None or not valid.all():
        return spatial
    return _scene_cast(linear)


def _repeated_cast(linear, valid, count, spatial):
    """None means insufficient evidence. A definite conflict vetoes fallback."""
    peak = linear.max(axis=2)
    white = max(.18, float(np.percentile(peak[valid], 99)))
    pick = valid & (peak > .025 * white) & (peak < .985) & (linear.min(axis=2) > .65 * peak)
    rows, cols = np.nonzero(pick)
    if len(rows) < max(128, .01 * count):
        return None

    # In log RGB a change in exposure cancels from both coordinates. The
    # channel ratio bound above keeps them within +/- log(1/.65) < 28 bins.
    # Scale the blue/red axis so a similar trim spans a similar distance.
    r, g, b = np.log(linear[pick]).T
    colour = np.column_stack((.75 * (b - r), g - .5 * (r + b)))
    step = .016
    u, v = np.rint(colour / step).astype(np.int32).T + 28
    level = peak[pick] / white
    weight = np.clip((level - .025) / .055, 0., 1.) * np.clip((.985 - peak[pick]) / .20, 0., 1.)
    # Eight bands up to diffuse white, with room for reflections. Share
    # each observation across adjacent bands rather than switching bins as
    # exposure changes slightly between frames.
    z = np.minimum(np.sqrt(level) * 8. - .5, 11.99)
    band = z.astype(np.int32)
    fraction = z - band

    def distribute(index, size, mass):
        return (np.bincount(index, mass * (1. - fraction), minlength=size)
                + np.bincount(index + 1, mass * fraction, minlength=size))

    grid = distribute((u * 57 + v) * 13 + band, 57 * 57 * 13, weight)
    grid = grid.reshape(57, 57, 13).astype(np.float32)
    smooth = cv2.GaussianBlur(grid, (13, 13), 1.7, borderType=cv2.BORDER_CONSTANT)
    smooth *= 2 * np.pi * 1.7**2  # unit peak for coincident samples
    density = smooth / (grid.sum(axis=(0, 1)) + max(80, count * .00065))
    votes = np.minimum(2. * density, 1.)
    score = votes.sum(axis=2) - votes.max(axis=2)  # ignore the largest single surface
    best = np.unravel_index(score.argmax(), score.shape)
    support = float(score[best])
    if support <= 1.:
        return None
    x, y = np.ogrid[:57, :57]
    far = (x - best[0])**2 + (y - best[1])**2 >= 6**2
    conflict = (density[far].max(axis=0) - density[best]).max()
    confidence = _ramp(support, 1., 2.25) * _ramp(1. - score[far].max() / support, .2, .55)
    confidence *= 1. - _ramp(conflict, .35, .70)
    if confidence < .07:
        return None

    # Refine on the unquantised samples close to the mode. Cap each
    # brightness band's influence and check for spatially scattered support.
    distance = np.linalg.norm(colour - (np.asarray(best) - 28) * step, axis=1)
    near = distance < 4 * step
    h, w = valid.shape
    tile = rows[near] * 8 // h * 8 + cols[near] * 8 // w
    coverage = np.count_nonzero(np.bincount(tile) > max(8, .00016 * count))
    confidence *= _ramp(coverage, 6, 18) * _ramp(near.sum() / count, .006, .03)
    kernel = weight * np.clip((6 * step - distance) / .06, 0., 1.)
    mass = distribute(band, 13, kernel)
    sums = np.array([distribute(band, 13, kernel * axis) for axis in colour.T])
    cap = np.maximum(mass, max(120, count * .003))
    estimate = (sums / cap).sum(axis=1) / max(1e-5, (mass / cap).sum())
    confidence *= 1. - _ramp(np.linalg.norm(estimate), .18, .27)

    # A second compact group of another colour is evidence for mixed light,
    # even if the larger group also dominated the spatial estimate.
    secondary = smooth[far].sum(axis=1).max()
    other = weight[~near].sum()
    if other > .02 * weight.sum() and secondary > .85 * other:
        return 0., 0., 0.
    bright = weight * level
    opposed = bright[colour @ estimate < -.0025].sum() / max(1., bright.sum())
    confidence *= 1. - _ramp(opposed, .25, .55)
    mix = _ramp(confidence, 0., .65)
    reliability = mix * confidence + (1. - mix) * spatial[2]
    if reliability < .07:
        return None
    trims = np.clip(estimate / [.0045, .003], [-27., -18.], [27., 18.])
    result = mix * (.70 * confidence) * trims + (1. - mix) * np.asarray(spatial[:2])
    return float(result[0]), float(result[1]), reliability


def _scene_cast(linear):
    """Small residual trim for a RAW beyond the near-neutral search cone.

    Require agreement between grey world, diffuse highlights and textured
    surfaces with little change in channel ratios across an intensity edge.
    A lone blue wall, a black stage or a tiny lamp is not evidence of light.
    """
    skip = (0., 0., 0.)
    photo, _ = _proxy(linear, None, 256)
    if min(photo.shape[:2]) < 24:
        return skip
    peak = photo.max(axis=2)
    white = float(np.percentile(peak, 95))
    usable = (peak > .045 * white) & (peak < .98)
    if white < .045 or usable.mean() < .16:
        return skip
    # Cap diffuse highlights without altering hue. Use a relative floor
    # and ceiling so a small exposure change does not select new materials.
    materials = photo[usable]
    floor_ratio = materials.min(axis=1) / peak[usable]
    variety = np.ptp(np.percentile(floor_ratio, [10, 80]))
    if variety <= .12:
        return skip
    materials /= np.maximum(peak[usable] / (.9 * white), 1.)[:, None]
    grey = materials.mean(axis=0)
    diffuse = (materials**5).mean(axis=0)**.2
    if grey.min() < .004:
        return skip

    # Log differences remove a common gain. Rank *local contrast* by the
    # fraction that changes colour, not by how bright the surface is.
    log_rgb = np.log(np.maximum(cv2.GaussianBlur(photo, (7, 7), 1.), 1e-6))
    lap = cv2.Laplacian(log_rgb, cv2.CV_32F)
    intensity = lap.mean(axis=2)
    clean = usable & (photo.min(axis=2) > .30 * peak)
    clean = cv2.erode(clean.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
    textured = clean & (np.abs(intensity) > .012)
    if textured.sum() < 120:
        return skip
    signal = intensity[textured]
    ratio = np.linalg.norm(lap[textured] - signal[:, None], axis=1) / np.abs(signal)
    n = min(1400, max(96, int(.095 * ratio.size)))
    stable = log_rgb[textured][np.argpartition(ratio, n)[:n]]
    r, g, b = np.vstack((np.log([grey, diffuse]), stable)).T
    axes = np.column_stack((.75 * (b - r), g - .5 * (r + b)))
    edges = axes[2:]
    cues = np.vstack((axes[:2], np.median(edges, axis=0)))
    center = cues.mean(axis=0)
    # Use only the common warm/cool component. Suppress a second light,
    # tint-dominated theatrical lighting and strongly coloured subjects.
    common = np.min(np.sign(center[0]) * cues[:, 0])
    radius = np.linalg.norm(cues - center, axis=1).max()
    opposed = np.mean(edges @ center < -.4 * (center @ center))
    support = _ramp(common, .10, .40) * _ramp(variety, .12, .30)
    support *= (1. - _ramp(radius, .10, .26)) * (1. - _ramp(opposed, .09, .24))
    support *= (1. - _ramp(np.linalg.norm(center), .56, .80)) * (1. - _ramp(abs(center[1]), .14, .22))
    confidence = .50 * support
    if confidence < .07:
        return skip
    temp, tint = np.clip(.23 * center / [.0045, .003], [-24., -10.], [24., 10.])
    return float(temp * support), float(tint * support), confidence


def white_balance(doc):
    return _meter_cast(doc, *_sample(doc))


def _pinpoints(doc, *, chromatic=False):
    """Actual peaks per band, before a small light is averaged away.

    Use this evidence only for the shoulder. A hot pixel must never set
    the exposure, contrast or neutral of the whole photograph.
    """
    rows = (doc.height + 127) // 128
    peaks = []
    for top in range(0, doc.height, rows):
        band = doc.rgb[top:top + rows]
        if doc.alpha is not None:
            valid = doc.alpha[top:top + rows] >= .98
            band = np.where(valid[..., None], band, 0.)
        y, x = divmod(int(band.argmax()) // 3, doc.width)
        peaks.append(band[y, x].copy())
        if chromatic:
            # Additive shadow fill is stronger on a colourful light than
            # on an equally bright white. Also keep a sample selected by
            # equal parts peak and its separation from luminance.
            r, g, b = cv2.split(band)
            score = np.maximum(np.maximum(r, g), b) - .5 * (band @ _Y)
            y, x = divmod(int(score.argmax()), doc.width)
            peaks.append(band[y, x].copy())
    return np.array(peaks)


def _reserve_highlights(samples, patch, strength, peaks, *, reduced_raw=False):
    """Check the final editable stack on a small set of measured highlights.

    A linear shoulder alone cannot budget for the later display contrast,
    shadows and vibrance. Reuse the editor's colour pass on bright samples
    from each channel, including lights that have relatively low luminance.
    """
    from . import recipe
    count = min(128, len(samples))
    rows = np.argpartition(samples, -count, axis=0)[-count:].ravel()
    if reduced_raw and len(peaks):
        # The editor meters a smaller demosaic. A bright reflection on one
        # sensel can be diluted even in a 1800 px preview. Try the measured
        # colours up to a third of a stop brighter, preserving channel ratios.
        extra_ev = _ramp(peaks.max(), .75, .90) / 3.
        projected = peaks / np.maximum(peaks.max(axis=1, keepdims=True), 2.**-extra_ev)
        peaks = np.concatenate((peaks, projected))
    measured = np.concatenate((samples[rows], peaks))
    highlights = engine.Document("", measured[None])
    params = recipe.default_params()
    # Match the final editable slider precision in analysis.analyze_document.
    params.update({key: round(float(value), 2 if key == "exposure" else 1)
                   for key, value in patch.items()})

    def safe(amount):
        params["highlight_rolloff"] = amount
        # Leave one percent for brighter subpixel detail lost in the proxy.
        return engine._render_color(highlights, params, None).max() < .99

    low = params["highlight_rolloff"]
    if safe(low):
        return
    # Let a very weak correction approach identity. The square root accounts
    # for the renderer's feathered shoulder at low slider settings.
    high = 60. * math.sqrt(strength)
    if reduced_raw and not safe(high):
        high = 85. * math.sqrt(strength)
    for _ in range(7):
        middle = (low + high) * .5
        if safe(middle):
            high = middle
        else:
            low = middle
    patch["highlight_rolloff"] = math.ceil(high * 10) / 10.


def balance(doc, strength):
    """Return absolute, editable light controls and neutral confidence."""
    linear, valid = _sample(doc)
    if not valid.any():
        return {}, 0.
    temperature, tint, confidence = _meter_cast(doc, linear, valid)
    s = strength * .01
    patch = {}
    if confidence:
        patch.update(temperature=temperature * s, tint=tint * s)
    samples = linear[valid]
    display = engine.linear_to_srgb(linear)
    rgb = display[valid]
    lum = rgb @ _Y
    p01, p10, median, p85, p95, p99 = np.percentile(lum, [1, 10, 50, 85, 95, 99])
    if p99 - p01 < .025:
        return patch, confidence
    # A window or lamp should not set the key of the whole photograph.
    # Keep a wide neutral band and use a much smaller correction for a
    # black backdrop punctuated by already bright subject detail.
    key = .72 * median + .28 * p85
    dark = 1. - _ramp(key, .12, .43)
    light = _ramp(key, .56, .87)
    peak = rgb.max(axis=1)
    diffuse, specular = np.percentile(peak, [96, 99.8])
    bright = _ramp(diffuse, .60, .97)
    hot = _ramp(specular, .84, .995)
    high_iso = _ramp(math.log2(max(1., float(doc.metadata.get("iso_speed") or 1.))), 11., 15.)
    backlit = _ramp(p95 - median, .20, .50) * _ramp(p95, .34, .65)
    exposure = (.73 * dark * (1. - .73 * bright) * (1. - .40 * hot)
                * (1. - .45 * backlit) * (1. - .26 * high_iso)
                - .27 * light * (.32 + .68 * bright))
    # Add fill mostly with editable shadows. A large global gain plus
    # stronger shoulder flattens a bright sky, even without clipping.
    fill = 0.
    if p95 > .38 and p95 - p10 > .20 and p10 < .50:
        fill = _shade(display, valid, _protection(doc)) * (1. - .5 * high_iso)
        exposure += .18 * fill * (1. - _ramp(p95, .62, .95))
    # The colour engine pivots contrast at 0.5. An increase of ten points
    # subtracts five code-percent at black. Budget the lower endpoint as
    # well as the upper, including saturated channels under coloured lights.
    floor_room = _ramp(p01, .012, .105)
    # Reserve room for the *proposed* gain. A lamp may be safe before
    # exposure and still clip after the lift, particularly in just one channel.
    projected = max(specular, .93 * float(peak.max())) * 2. ** (max(0., exposure) / 2.4)
    top_room = 1. - _ramp(projected, .78, .99)
    flat = 1. - _ramp(p95 - p10, .36, .81)
    contrast = (2. + 8. * flat) * floor_room * (.22 + .78 * top_room)
    vivid = _ramp(np.percentile(peak - rgb.min(axis=1), 80), .09, .44)
    shadows = (6. + 15. * dark) * (1. - _ramp(p10, .16, .38)) * (1. - .46 * high_iso)
    shadows += 50. * fill
    rolloff = _ramp(projected, .84, .99) * (20. + 32. * max(0., exposure) + 8. * vivid)
    # A tiny shadow (e.g. a pupil) may disappear from a reduced preview.
    # Anchor black analytically. Invert the contrast pivot in
    # engine._tone_strip and round down so pure black stays black.
    contrast = round(contrast * s, 1)
    offset = .5 * contrast / (100. + contrast)
    blacks = math.floor(offset / .0015 * 10.) / 10.
    patch.update(exposure=exposure * s, contrast=contrast,
                 shadows=shadows * s, highlights=-(9. * _ramp(p95, .69, .96) + 10. * fill) * s,
                 blacks=blacks, whites=3. * top_room * s,
                 highlight_rolloff=rolloff * s, vibrance=(7. - 6. * vivid + 4. * fill) * s)
    if s:
        original = max(doc.metadata.get("original_width", 0), doc.metadata.get("original_height", 0))
        reduced = bool(doc.metadata.get("raw") and original > max(doc.width, doc.height))
        peaks = (_pinpoints(doc, chromatic=reduced or bool(fill))
                 if reduced or fill or linear is not doc.rgb else samples[:0])
        if projected > .84 or peaks.max(initial=0.) * 2. ** (exposure * s) > .64:
            _reserve_highlights(samples, patch, s, peaks, reduced_raw=reduced)
    return patch, confidence
