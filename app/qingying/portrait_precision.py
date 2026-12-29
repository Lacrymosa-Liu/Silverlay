"""Image-adaptive finishing stages for Qingying Studio portrait controls."""
from __future__ import annotations

import cv2
import numpy as np

from .portrait_specs import EYE_MAKEUP, EXTRA_GROUPS, PRECISION_FEATURES, SIDE_PAIRS, pair_amounts
from .skin_guard import broad_blur, ramp


def _support(mask, pad=0):
    ys = np.flatnonzero(np.any(mask > 1e-5, axis=1))
    xs = np.flatnonzero(np.any(mask > 1e-5, axis=0))
    if not len(xs):
        return None
    return (slice(max(0, int(ys[0]) - pad), min(mask.shape[0], int(ys[-1]) + pad + 1)),
            slice(max(0, int(xs[0]) - pad), min(mask.shape[1], int(xs[-1]) + pad + 1)))


def _compact(seeds, span):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8), connectivity=8)
    if count == 1:
        return np.zeros(seeds.shape, np.float32)
    width = stats[:, cv2.CC_STAT_WIDTH]
    height = stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    keep = ((area >= max(2., (.00145 * span) ** 2)) & (area < max(9., np.pi * (.016 * span) ** 2))
            & (np.maximum(width, height) < max(5., .043 * span))
            & (np.maximum(width, height) <= 2.55 * np.maximum(1, np.minimum(width, height)))
            & (area >= width * height * .24))
    keep[0] = False
    return keep.astype(np.float32)[labels]


def _donor(values, skin, sigma):
    support = broad_blur(skin, sigma)
    extra = skin if values.ndim == 2 else skin[..., None]
    summed = broad_blur(values * extra, sigma)
    safe = np.maximum(support, 1e-5)
    return summed / (safe if values.ndim == 2 else safe[..., None]), support


def skin_blur(values, skin, sigma):
    """Use the same editable footprint in the numerator and denominator."""
    return _donor(values, skin, sigma)[0]


def guided_change(values, skin, radius, epsilon):
    """Self-guided residual estimated from visible skin only.

    Weighted first and second moments estimate the local slope. Average
    the regression coefficients over the same support. A blocked pixel
    contributes neither colour nor variance to the neighbouring skin.
    """
    side = (2*radius+1,)*2

    def mean(x):
        return cv2.boxFilter(x, -1, side)

    support = mean(skin)
    divisor = np.maximum(support, 1e-5)
    weighted = values*skin
    centre = mean(weighted)/divisor
    variance = np.maximum(0., mean(weighted*values)/divisor-centre*centre)
    blend = skin*(epsilon/(variance+epsilon))
    residual = (mean(blend*centre)-values*mean(blend))/divisor
    return residual*ramp(support, .025, .21)


def _larger_red_patches(lab, skin, tone, span, guard):
    """Confirm broad red marks with a complete, relatively even skin surround.

    The compact dark-spot pass deliberately rejects these larger areas. A
    high red excess relative to the local lightness drop separates them from
    dense brown pigment and deep shadows. Long lines, contours, make-up
    borders and nearby high-contrast obstructions fail the surround check.
    """
    if span < 100.:
        return
    base = broad_blur(lab[..., :2], max(.7, .003*span))
    diffuse = broad_blur(base, .036*span)
    red = base[..., 1]-diffuse[..., 1]
    shade = diffuse[..., 0]-base[..., 0]
    hot = (red > 4.1) & (shade > .5) & (tone > .10)
    if not np.any(hot & (red > 9.)):
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = (areas > .00031*span**2) & (areas < .0065*span**2)
    keep[0] = False
    for k in np.flatnonzero(keep):
        x, y, w, h, area = stats[k]
        size = max(w, h)
        if (size > .102*span or size < max(5., .021*span) or size > 1.9*min(w, h)
                or area < .40*w*h):
            continue
        pad = max(6, round(max(size*.85, span*.022)))
        patch = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
        seed = labels[patch] == k
        peak = float(red[patch][seed].max())
        if peak < 9. or peak < .70*float(shade[patch][seed].max()):
            continue
        distance = cv2.distanceTransform(np.uint8(~seed), cv2.DIST_L2, 3)
        ring = (distance > max(1., .17*size)) & (distance < .73*size)
        if (ring.sum() < area or float(tone[patch][ring].mean()) < .69
                or float(skin[patch][ring].mean()) < .70
                or float(shade[patch][ring].std()) > 3.2):
            continue
        # Neighbouring spots, erased pixels and already excluded structures
        # never contribute to the estimate. The ring follows the actual mark.
        donor = ring*skin[patch]*(1.-ramp(red[patch], 1.7, 4.))
        if donor.sum() < .48*ring.sum():
            continue
        reference, support = _donor(lab[patch], donor, max(2., size*.53))
        delta = reference-lab[patch]
        # Preserve fine variation without restoring the original red cast.
        delta[..., 0] += np.clip(lab[patch][..., 0]-base[patch][..., 0], -3., 3.)*.79
        np.clip(delta, [-22., -28., -12.], [22., 12., 12.], out=delta)
        feather = broad_blur(np.float32(distance <= max(1., size*.09)), max(.7, size*.127))
        # A strongly red centre can itself trigger the coloured-decoration
        # guard. Recover only confirmed cores and never override an erased area.
        available = skin[patch]
        if guard:
            recover = ramp(tone[patch], .035, .17)*ramp(available, .0, .026)
            available = np.maximum(available, recover)
        mix = feather*available*ramp(support, .027, .12)*ramp(peak, 8.5, 13.)
        yield patch, delta, mix


def _diffuse_red_marks(lab, skin, tone, span):
    """Correct moderate local pink/red discoloration independently of pores.

    Medium-scale colour is compared to a surrounding skin reference. Compact
    chromatic anomalies, not dense brown flecks or broad cheek blush, qualify.
    Preserve photographed fine texture and avoid altering facial relief.
    """
    if span<95.:
        return
    sm= broad_blur(lab,max(.65,.0037*span))
    ref,support=_donor(sm,tone,max(1.8,.034*span))
    da=sm[...,1]-ref[...,1]
    db=sm[...,2]-ref[...,2]
    shade=ref[...,0]-sm[...,0]
    signal=da-.55*np.maximum(db,0.)
    hot=(da>2.35)&(signal>2.6)&(tone>.24)&(skin>.035)&(support>.45)&(shade>-5.)&(shade<19.)
    if not np.any(hot):
        return
    _,labels,stats,_=cv2.connectedComponentsWithStats(hot.astype(np.uint8),8)
    for k in range(1,len(stats)):
        x,y,w,h,area=stats[k]
        size=max(w,h)
        if not max(3.,.000025*span**2)<area<.0038*span**2:
            continue
        if size>max(7.,.082*span) or size>2.05*max(1,min(w,h)) or area<.31*w*h:
            continue
        pad=max(6,round(size*1.05),round(.015*span))
        patch=np.s_[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
        seed=labels[patch]==k
        peak=float(np.percentile(signal[patch][seed],85))
        if peak<4.0:
            continue
        distance=cv2.distanceTransform(np.uint8(~seed),cv2.DIST_L2,3)
        ring=(distance>max(1.,.21*size))&(distance<max(3.,.85*size))
        if ring.sum()<area or np.mean(tone[patch][ring])<.62 or np.mean(skin[patch][ring])<.47:
            continue
        # A line or a makeup border usually has colour continuing into
        # surrounding pixels. Reject the whole component in that case.
        if np.mean(signal[patch][ring]>2.5)>.25:
            continue
        donor=ring*tone[patch]*(1.-ramp(signal[patch],1.1,3.0))
        if donor.sum()<.40*ring.sum():
            continue
        centre,ok=_donor(sm[patch],donor,max(1.5,size*.58))
        delta=centre-sm[patch]  # keep every pixel's native high frequency
        delta[...,0]*=.42
        delta[...,1]=np.minimum(delta[...,1],0.)
        np.clip(delta,[-8.,-15.,-6.],[8.,0.,6.],out=delta)
        feather=broad_blur(np.float32(distance<=max(1.,.13*size)),max(.7,size*.18))
        available=np.maximum(skin[patch],ramp(tone[patch],.20,.68)*ramp(skin[patch],.0,.08)*.78)
        weight=feather*available*ramp(ok,.025,.14)*ramp(signal[patch],.8,3.5)*ramp(peak,3.3,6.5)
        yield patch,delta,weight


def _reflective_studs(lab, nearby, span):
    """Protect the bright neutral glint plus adjacent dark edge of tiny studs."""
    light = lab[..., 0]
    shine = (light > 83.) & (light-nearby > 7.) & (np.abs(lab[..., 1]) < 8.) & (np.abs(lab[..., 2]) < 8.)
    if not np.any(shine):
        return None
    radius = max(2, round(span*.012))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    edge = cv2.dilate(np.uint8(nearby-light > 12.), kernel)
    reflected = np.float32(shine & (edge > 0))
    if not np.any(reflected):
        return None
    return broad_blur(cv2.dilate(reflected, kernel), max(.55, span*.003))


def _repeated_marks(confidence, dark_seed, red_seed, contrast, redness, span, guard):
    """Spare repeated low-contrast marks but repair local outliers.

    Each connected candidate gets one vote, independent of its pixel area
    and of how many detectors found it. Compare the peak contrast of the
    whole candidate to its neighbours before expanding the repair matte.
    This avoids an untreated rim around a genuinely distinct mark.
    """
    union = np.uint8(np.maximum(dark_seed, red_seed))
    n, labels, _, centers = cv2.connectedComponentsWithStats(union, connectivity=8)
    if n <= 5:
        return False
    ids = np.nonzero(union)
    peaks = np.zeros((n, 2), np.float32)
    np.maximum.at(peaks[:, 0], labels[ids], contrast[ids])
    np.maximum.at(peaks[:, 1], labels[ids], redness[ids])
    # Accumulate the count and two sums at the candidate centres.
    u, v = np.rint(centers[1:]).astype(np.int32).T
    votes = np.zeros((*contrast.shape, 3), np.float32)
    np.add.at(votes, (v, u), np.column_stack((np.ones(n-1), peaks[1:])))
    side = 2 * max(5, round(.085*span)) + 1
    local = cv2.boxFilter(votes, -1, (side, side), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)[v, u]
    count = local[:, 0] - 1.
    mean = (local[:, 1:] - peaks[1:]) / np.maximum(1., count[:, None])
    shade, red = peaks[1:].T
    standout = np.maximum.reduce((ramp(shade, 5., 9.), ramp(red, 3.5, 5.5),
                                   ramp(shade-mean[:, 0], 2., 5.), ramp(red-mean[:, 1], 1.5, 4.)))
    reduction = .91 * guard * ramp(count, 3., 14.) * (1. - standout)
    if not np.any(reduction):
        return False
    confidence[ids] *= 1. - reduction[labels[ids] - 1]
    return True


def repair_spots(rgb, mask, face, params, *, tone=None, matte=None, recovered=None):
    """Independent dark/red candidates with common master, one local repair.

    Estimate diffuse colour outside selected defects and keep a bounded layer
    of the photographed microtexture. Compactness tests reject line fragments;
    patterned pigmentation protection is supplied as a separate texture mask.
    """
    region = _support(mask)
    if region is None:
        return rgb
    skin = mask[region]
    span = min(skin.shape)
    if face:
        pts = np.asarray(face["landmarks"], np.float32) * [rgb.shape[1] - 1, rgb.shape[0] - 1]
        span = np.linalg.norm(pts[234] - pts[454])
    span = max(20., float(span))
    light = np.asarray(rgb[region])
    lab = cv2.cvtColor(np.ascontiguousarray(light), cv2.COLOR_RGB2Lab)
    lum = lab[..., 0]
    small = max(.55, span * .00175)
    fine = broad_blur(lum, small)
    nearby = broad_blur(fine, max(1.3, span * .011))
    red = broad_blur(lab[..., 1], small) - broad_blur(lab[..., 1], max(1.3, span * .010))
    contrast = nearby - fine
    sample = skin > .28
    if not np.any(sample):
        return rgb
    noise = float(np.median(np.abs(lum - fine)[sample]))
    threshold = max(2., noise * 2.65)
    dark_seed = _compact((contrast > threshold) & sample, span)
    red_seed = _compact((red > max(2.25, .72 * threshold)) & (contrast > -.8) & sample, span)
    white_seed = _compact((contrast < -1.6 * threshold) & sample, span)
    master = params["skin_blemish"] * .01
    selective_dark = params["skin_dark_spots"] * .01
    selective_red = params["skin_red_spots"] * .01
    # Saturating combination means a red spot detected as dark as well is
    # repaired once, never counted twice just because two sliders are enabled.
    dark = dark_seed * (1. - .75 * ramp(red, 2., 5.))
    common = master * np.maximum.reduce((dark_seed, red_seed, white_seed))
    specific = np.maximum(selective_dark * dark, selective_red * red_seed)
    confidence = common + (1. - common) * specific
    patches = []
    if selective_red and face:
        ambient = tone[region] if tone is not None else skin
        if params.get("skin_algorithm_version",2)>=3 and params.get("skin_guard",0.)>=90:
            patches = list(_diffuse_red_marks(lab,skin,ambient,span))
        patches.extend(_larger_red_patches(lab, skin, ambient, span, params.get("skin_guard", 0.)))
    if not patches and not np.any(confidence):
        return rgb
    # One isolated dark/red defect may itself have tripped the texture
    # guard. Recover a bounded fraction of the more continuous tone support
    # there. Dense pigmentation and linear occlusions remain protected.
    coverage = skin
    if tone is not None:
        density = broad_blur(np.maximum(red_seed,dark_seed),max(1.5,.038*span))
        isolated = (1. - ramp(density,.008,.045)) * ramp(skin,.125,.345)
        allowed = np.maximum(tone[region] - skin,0.)
        coverage = np.minimum(1., skin + 1.58 * isolated * allowed)
    radius = max(1, round(span * .00255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    def expand():
        return broad_blur(cv2.dilate(confidence, kernel), max(.6, span * .00185))

    cover = expand()
    donor_weight = skin * (1. - ramp(cover / max(.001, float(confidence.max())), .1, .55))
    reference, support = _donor(lab, donor_weight, max(1.5, .014 * span))
    difference = reference - lab
    # A dark centre is part of the defect, not detail to reintroduce.
    keep = .74 - .55 * ramp(np.abs(difference[...,0]), 3., 12.)
    difference[..., 0] += np.clip(lum - fine, -4., 4.) * keep
    np.clip(difference, [-25., -17., -16.], [25., 17., 16.], out=difference)
    freckles = params.get("freckle_guard", 0.)*.01
    # Protect the pattern only after computing donors. Keeping a dark mark
    # must not make it a colour source for a real correction next to it.
    if (face and freckles and params.get("skin_algorithm_version", 2) == 3
            and _repeated_marks(confidence, dark_seed, red_seed, contrast, red, span, freckles)):
        cover = expand()
    cover = cover * (1. + .54 * (1. - cover))
    mix = cover * coverage * ramp(support, .07, .31)
    if freckles and face and np.count_nonzero(dark_seed) > .003*span**2:
        # The texture guard knows individual dark marks. On a face with a
        # broad cluster of small pigment spots, also reduce the chance that
        # isolated gaps in that guard turn part of the pattern into blemishes.
        field = tone[region] if tone is not None else skin
        colour = 1.-ramp(red, 2.8, 4.8)
        density = broad_blur(dark_seed*colour*ramp(field, .35, .78), max(1.5, span*.042))
        area = float(np.count_nonzero(density > .0575))/span**2
        extent = float(ramp(area, .045, .128))
        if extent > 0.:
            protected = ramp(density, .019, .063)*colour*ramp(contrast, -1., 1.8)
            mix *= 1.-protected*extent*freckles
    for patch, delta, weight in patches:
        boosted = weight*min(.97, selective_red*(1.28+.25*master))
        take = ramp(boosted, .02, .35)
        difference[patch] += (delta-difference[patch])*take[..., None]
        np.maximum(mix[patch], boosted, out=mix[patch])
        if recovered is not None:
            target = recovered[region][patch]
            np.maximum(target, take, out=target)
    if params.get("skin_guard"):
        reflected = _reflective_studs(lab, nearby, span)
        if reflected is not None:
            mix *= 1.-reflected*(.01*params["skin_guard"])
    mix[mix < 1.e-5] = 0.
    if matte is not None:
        matte[region] = mix
    corrected = cv2.cvtColor(lab + difference, cv2.COLOR_Lab2RGB)
    output = rgb.copy()
    output[region] = np.clip(light + (corrected - cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)) *
                             mix[..., None], 0., 1.)
    return output


LIGHT_KEYS = EXTRA_GROUPS["面部布光"]
SKIN_KEYS = EXTRA_GROUPS["肤质光影"]
CREASE_KEYS = EXTRA_GROUPS["局部淡纹"]
EYE_KEYS = tuple(k for k in EXTRA_GROUPS["眼睛增强"] if k not in EYE_MAKEUP)


def has_lab_effect(params):
    """The precision path combines tone with other Lab edits in one pass."""
    return any(params.get(k) for k in (*PRECISION_FEATURES, *SKIN_KEYS))


def linked_strengths(params, strengths):
    """Calculate side overrides before the caller selects which masks to build."""
    trims = {}
    for key in strengths.keys() & SIDE_PAIRS.keys():
        if any(params.get(k) for k in SIDE_PAIRS[key]):
            pair = pair_amounts(params, key)
            strengths[key] = max(pair) * .01
            trims[key] = pair
    return trims


def side_weights(shape, points, sides: dict) -> dict:
    """Bilateral weights split along the eye axis, independent of image roll."""
    if not sides:
        return {}
    left = .5 * (points[33] + points[133])
    right = .5 * (points[263] + points[362])
    delta = right - left
    centre = .5 * (left + right)
    norm2 = max(1., float(delta @ delta))
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    t = ((xx.astype(np.float32) - centre[0]) * delta[0] +
         (yy.astype(np.float32) - centre[1]) * delta[1]) / norm2
    side = ramp(t, -.035, .035)
    return {key: (.01 * a) + (.01 * (b - a)) * side for key, (a, b) in sides.items()}


def _frequency(lab, skin, scale, params, alter, detail_mask):
    """Separate microtexture from broad tonal variation in perceptual L*."""
    light = lab[..., 0]
    protected = params.get("skin_algorithm_version", 2) == 3
    def diffuse_light(radius):
        return skin_blur(light, skin, radius) if protected else broad_blur(light, radius)

    base = diffuse_light(max(.58, scale * .0029))
    if params.get("skin_texture"):
        residual = light - base
        detail = np.clip(residual, -5., 5.) * .72
        alter(delta_l=detail * (params["skin_texture"] * .01), weight=detail_mask)
    if params.get("skin_even"):
        radius = max(3, round(.053 * scale))
        # Self guidance preserves large lighting transitions. Blend in a
        # masked reference so a dark eyelash cannot cast a halo on the cheek.
        mid = diffuse_light(max(1.1, scale * .008))
        guided = (guided_change(mid, skin, radius, 55.) if protected else
                  cv2.ximgproc.guidedFilter(mid, mid, radius, 55.) - mid)
        diffuse, support = _donor(mid, skin, max(1.2, .030 * scale))
        correction = .60 * guided + .40 * (diffuse - mid)
        amount = ramp(support, .25, .77) * ramp(mid, 9., 32.)
        correction = np.clip(correction, -7., 9.)
        correction = broad_blur(correction * skin * amount, max(.8, scale * .005))
        alter(delta_l=correction, weight=skin * params["skin_even"] * .0093)
    if params.get("skin_sculpt") or params.get("skin_gloss"):
        middle, support = _donor(base, skin, max(1.2, .020 * scale))
        broad, wide_support = _donor(base, skin, max(2., .092 * scale))
        field = np.clip(middle - broad, -12., 12.)
        limited = ramp(support, .2, .68) * ramp(wide_support, .12, .48)
        limited *= ramp(base, 4., 22.) * (1. - ramp(base, 79., 99.))
        if params.get("skin_sculpt"):
            alter(delta_l=field, weight=skin * limited * params["skin_sculpt"] * .0068)
        if params.get("skin_gloss"):
            highlights = np.clip((base - middle) * .56 + .55 * field, 0., 10.)
            alter(delta_l=highlights * (params["skin_gloss"] * .009), weight=skin * limited)
    if params.get("skin_rose"):
        red_room = 1. - .88 * ramp(lab[..., 1], 10., 24.)
        weight = skin * red_room * (1. - ramp(base, 75., 94.)) * ramp(base, 10., 30.)
        alter(delta_a=5.8, delta_b=-.6, weight=weight * params["skin_rose"] * .01)


def _axes(points):
    across = (points[263] + points[362]) - (points[33] + points[133])
    across = across / max(1., float(np.linalg.norm(across)))
    down = np.array([-across[1], across[0]], np.float32)
    if (points[152] - points[10]) @ down < 0:
        down *= -1.
    return across, down


class _Layout:
    """Face-relative soft fields with centres tied to photographed landmarks."""
    def __init__(self, points, shape, scale):
        self.points = points
        self.across, self.down = _axes(points)
        self.centre = .5 * (points[234] + points[454])
        self.scale = max(16., float(scale))
        yy, xx = np.ogrid[:shape[0], :shape[1]]
        dx = (xx.astype(np.float32) - self.centre[0]) / self.scale
        dy = (yy.astype(np.float32) - self.centre[1]) / self.scale
        self.x = dx * self.across[0] + dy * self.across[1]
        self.y = dx * self.down[0] + dy * self.down[1]

    def field(self, centre, sx: float, sy: float):
        delta = (centre - self.centre) / self.scale
        x = (self.x - (delta @ self.across)) / sx
        y = (self.y - (delta @ self.down)) / sy
        d2 = x*x + y*y
        d2 *= -.5
        np.exp(d2, out=d2)
        d2[d2 < .001] = 0.
        return d2

    def pair(self, ids, sx, sy, depth=0.):
        return np.maximum(*(self.field(self.points[i] + depth * self.scale * self.down, sx, sy)
                            for i in ids))

    def centres(self, ids, depth=0.):
        return self.points[list(ids)] + depth * self.scale * self.down

    def fields(self, *specs):
        """Each light has one centre or a pair joined by pixelwise maximum."""
        from . import portrait_gpu
        result = portrait_gpu.fields(self, specs)
        if result is not None:
            return result
        return tuple(self.field(c, sx, sy) if c.ndim == 1 else
                     np.maximum(self.field(c[0], sx, sy), self.field(c[1], sx, sy))
                     for c, sx, sy in specs)


def _lights(lab, skin, params, geo, alter):
    """Dodge and burn continuous fields, respecting the editable skin mask."""
    points = geo.points
    light = lab[..., 0]
    radius = max(.7, geo.scale * .013)
    diffuse = (skin_blur(light, skin, radius) if params.get("skin_algorithm_version", 2) == 3
               else broad_blur(light, radius))
    field = np.zeros_like(light)
    if params.get("face_fill"):
        field += (14.2 - diffuse * .071) * params["face_fill"] * .01
    if params.get("face_key"):
        # Positive values move the light toward the viewer's right.
        field += np.tanh(geo.x * 3.7) * (params["face_key"] * .13)
    if params.get("face_highlight"):
        forehead, bridge, cheeks, chin = geo.fields(
            (.49 * points[10] + .51 * points[168], .15, .113),
            (.46 * points[168] + .54 * points[4], .045, .138),
            (geo.centres((50, 280), -.028), .115, .077),
            (.56 * points[17] + .44 * points[152], .11, .064))
        highlights = np.maximum.reduce((.8 * forehead, .68 * bridge, cheeks, .56 * chin))
        field += highlights * (params["face_highlight"] * .112)
    if params.get("face_shadow"):
        cheeks, sides, nose = geo.fields(
            (geo.centres((123, 352), .09), .128, .089),
            (geo.centres((127, 356)), .084, .20),
            (geo.centres((98, 327), -.051), .037, .099))
        field -= np.maximum.reduce((cheeks, sides * .74, nose * .54)) * (params["face_shadow"] * .101)
    if params.get("jaw_define"):
        jaw, chin = geo.fields((geo.centres((172, 397), .014), .106, .084),
                              (geo.centres((176, 400)), .090, .062))
        field -= np.maximum(jaw, chin * .62) * (params["jaw_define"] * .118)
    # Use smooth limits when several artists' controls coincide. Keep the
    # darkest and brightest pixels out of the shoulder of the tone curve.
    field = 19. * np.tanh(field / 19.)
    guard = (.12 + .88 * ramp(diffuse, 9., 42.)) * (1. - .88 * ramp(diffuse, 64., 94.))
    field = broad_blur(field * guard * skin, max(.9, .025 * geo.scale))
    alter(delta_l=field, weight=skin)
    from .face_modeling import model
    model(lab,skin,params,geo,alter)


def _lines(lab, skin, params, geo, alter):
    from .portrait_features import _feature_masks
    p = geo.points
    areas = {
        "forehead_lines": lambda: geo.field(.55 * p[10] + .45 * p[168], .225, .123),
        "glabella_lines": lambda: geo.field(.62 * p[168] + .38 * p[9], .076, .080),
        "eye_lines": lambda: geo.pair((33, 263), .115, .080, .040),
        "cheek_lines": lambda: geo.pair((187, 411), .135, .115, .017),
        "nose_lines": lambda: geo.field(.6 * p[168] + .4 * p[4], .088, .110),
        "mouth_lines": lambda: geo.field(.5 * (p[61] + p[291]), .18, .085),
        "marionette_lines": lambda: geo.pair((61, 291), .059, .11, .087),
    }
    scale = geo.scale
    light = lab[..., 0]
    def line_band(weights=None):
        def blur(a, radius):
            return skin_blur(a, weights, radius) if weights is not None else broad_blur(a, radius)
        fine = blur(light, max(.55, scale * .0016))
        return fine, blur(fine, max(1.2, scale * .009))

    if any(params.get(k) for k in areas):
        fine, medium = line_band(skin if params.get("skin_algorithm_version", 2) == 3 else None)
        shadow = np.clip(medium - fine - .27, 0., 10.)
        coverage = np.zeros_like(light)
        for key, area in areas.items():
            if params.get(key):
                np.maximum(coverage, area() * (params[key] * .01), out=coverage)
        alter(delta_l=shadow * .91, weight=skin * coverage)
    if params.get("lip_lines"):
        # Lips are intentionally excluded from the skin mask.
        fine, medium = line_band()
        lips = _feature_masks(light.shape, p, scale, {"lip_tint"})["lips"]
        alter(delta_l=np.clip(medium - fine, -2., 6.) * .86,
              weight=lips * params["lip_lines"] * .01 * ramp(fine, 12., 30.))


def reduce_shine(lab,skin,scale,strength,alter,*,protected=False):
    """Reduce compact specular peaks and recover their diffuse skin colour.

    A pure L* reduction leaves a grey patch on clipped or desaturated skin.
    Use local non-specular donor chroma only where the original reflection is
    brighter *and* more neutral. Broad key light and pores remain visible.
    """
    from .portrait_features import _shine_reduction
    excess = _shine_reduction(lab,skin,scale,broad_blur,protected=protected)
    if not np.any(excess):
        return
    diffuse = skin * (1. - ramp(excess,.8,7.5))
    ref,support = _donor(lab[...,1:],diffuse,max(1.4,.044*scale))
    chroma = np.hypot(lab[...,1],lab[...,2])
    loss = np.hypot(ref[...,0],ref[...,1]) - chroma
    specular = ramp(excess,1.2,10.) * ramp(lab[...,0],39.,79.)
    specular *= ramp(support,.055,.36) * ramp(loss,1.,10.)
    recover = np.clip(ref-lab[...,1:],-16.,16.) * specular[...,None]
    # A highlight can trigger the very line detector protecting eyelashes.
    # Loosen this attenuation only inside a supported diffuse skin patch.
    permitted = np.maximum(skin, np.sqrt(skin) * specular)
    gain = strength * (1. + .26*(1.-strength))
    alter(delta_l=-np.minimum(20.,excess*(1.02+.12*specular)),
          delta_a=recover[...,0]*.93,delta_b=recover[...,1]*.93,
          weight=permitted*gain)


def lip_matte(lab, masks, scale):
    """Refine a landmark matte with the actual pigment around the mouth.

    Compare a red-minus-yellow index inside the lip to a narrow surrounding
    ring. The test is relative to the subject and light, not a fixed skin hue.
    It helps prevent a shifted landmark painting cheek skin, teeth or hair.
    """
    lips = masks["lips"]
    light, a, b = cv2.split(lab)
    gate = ramp(light, 5., 21.) * (1. - .83 * ramp(light, 63., 92.))
    core = lips > .66
    if np.count_nonzero(core) < 12:
        return lips * gate
    whole = np.maximum(lips, masks["mouth_inner"])
    proximity = broad_blur(whole, max(1.2, scale * .022))
    surround = (proximity > .058) & (proximity < .295) & (whole < .09)
    if np.count_nonzero(surround) < 12:
        return lips * gate
    red = broad_blur(a - .58*b, max(.5, scale*.0026))
    base = float(np.median(red[surround]))
    top = float(np.percentile(red[core], 69.))
    contrast = top - base
    confidence = float(ramp(contrast, 2., 13.))
    if confidence:
        match = ramp(red, base - .33 * contrast - .9, top - 1.)
        # A shaded upper lip can be darker and less chromatic. Retain it
        # while excluding near-neutral strands and black mouth interiors.
        shade = ramp(float(np.median(light[surround])) - light, 7., 22.)
        shade *= ramp(a, 3., 15.) * .79
        gate *= 1. - .92 * confidence * (1. - np.maximum(match, shade))
    return lips * gate


def lip_ink(colour, target, baseline):
    """Studio shades specify hue plus a minimum, not absolute, chroma.

    Already pigmented lips keep their intensity when the user only changes
    shade. Custom Lab hue/chroma and intentional pale shades remain literal.
    """
    ink = {
        "auto": (28., 13.), "nude": (28., 13.), "rose": (39., 13.),
        "peach": (32., 23.), "brick": (36., 25.), "berry": (38., 4.),
        "coral": (38., 29.), "pumpkin": (35., 34.), "tomato": (44., 30.),
        "classic_red": (47., 22.), "wine": (40., 9.),
    }
    if colour not in ink:
        return target
    target = np.asarray(ink[colour], np.float32)
    preserve = .87 if colour == "nude" else .985
    minimum = min(56., preserve * float(np.linalg.norm(baseline)))
    return target * max(1., minimum / float(np.linalg.norm(target)))


_GAZE_KEYS = (*EYE_KEYS, "eye_brighten", "eye_detail")


def _eyes(lab, skin, params, geo, alter):
    """Blend iris, reflection and sclera inside a softened eyelid aperture.

    Sclera controls share one luminance ceiling. Iris detail uses the measured
    iris as its only diffuse reference so that a bright sclera cannot add a
    dark overshoot at the limbus. No synthetic reflection or iris is drawn.
    """
    from .portrait import _LEFT_EYE, _RIGHT_EYE
    from .portrait_features import _polygon
    p, down = geo.points, geo.down
    scale = geo.scale
    strengths = {k: pair_amounts(params, k) for k in _GAZE_KEYS}
    if not any(a or b for a, b in strengths.values()):
        return
    light = lab[..., 0]
    if any(strengths["eye_bags"]):
        soft = broad_blur(light, max(.6, scale * .006))
        reference, count = _donor(soft, skin, max(1.1, .051 * scale))
        depth = np.clip(reference - soft, -3., 12.)
    for i, (indices, corners, lids, iris_id) in enumerate((
        (_LEFT_EYE, (33, 133), (159, 145), 468),
        (_RIGHT_EYE, (263, 362), (386, 374), 473),
    )):
        def amount(key):
            return strengths[key][i] * .01
        eye = .5 * (p[corners[0]] + p[corners[1]])
        width = float(np.linalg.norm(p[corners[0]] - p[corners[1]]))
        if width < 3.:
            continue
        if amount("eye_bags"):
            centre = eye + down * width * .34
            field = geo.field(centre, width * .44 / scale, width * .134 / scale)
            alter(delta_l=depth * .95, weight=field * skin * amount("eye_bags") * ramp(count, .14, .51))
        opening = abs(float((p[lids[1]] - p[lids[0]]) @ down))
        if opening < max(.9, width * .085) or not any(amount(k) for k in _GAZE_KEYS if k!="eye_bags"):
            continue
        confidence = float(ramp(opening / width, .085, .209))
        aperture = _polygon(light.shape, p[indices], max(.58, width * .030))
        aperture = ramp(aperture, .49, .935) * confidence
        # The native 478-point detector provides a centre and four iris samples.
        # For incomplete old data use only a conservative central exclusion.
        valid_iris = False
        if len(p) >= iris_id + 5:
            centre = p[iris_id]
            radius = float(np.median(np.linalg.norm(p[iris_id+1:iris_id+5] - centre, axis=1)))
            valid_iris = (.08 * width <= radius <= .36 * width and
                          np.linalg.norm(centre - eye) < .45 * width)
        if not valid_iris:
            centre, radius = eye, width * .23
        yy, xx = np.ogrid[:light.shape[0], :light.shape[1]]
        x = (xx.astype(np.float32) - centre[0]) / radius
        y = (yy.astype(np.float32) - centre[1]) / radius
        r = np.hypot(x, y)
        original = light.copy()
        white, brighten = amount("eye_white"), amount("eye_brighten")
        if white or amount("eye_redness") or brighten:
            chroma = np.hypot(lab[..., 1], lab[..., 2])
            neutral = ramp(original, 22., 49.) * (1. - ramp(chroma, 13., 31.))
            sclera = aperture * neutral * ramp(r, .94, 1.29)
            # Respect existing shading rather than painting a paper-white eye.
            if white or brighten:
                gain = 1. - (1. - white) * (1. - .76 * brighten)
                lift = np.clip((84. - original) * .155, 0., 5.4)
                alter(delta_l=lift * gain,
                      delta_a=-lab[..., 1] * (.24 * white + .085 * brighten),
                      delta_b=-lab[..., 2] * (.43 * white + .12 * brighten), weight=sclera)
            if amount("eye_redness"):
                red = np.clip(lab[..., 1] - .5, 0., 14.)
                alter(delta_a=-red * .84, weight=sclera * amount("eye_redness"))
        if amount("eye_detail"):
            local = broad_blur(original, max(.53, width * .012))
            detail = original - local
            # Exclude abrupt transitions between lashes, limbus and reflections.
            support = (1. - ramp(np.abs(detail), 4., 14.)) * ramp(original, 2., 17.)
            alter(delta_l=np.clip(detail * .62, -2.2, 3.3),
                  weight=aperture * support * amount("eye_detail"))
        if not valid_iris:
            continue
        iris = aperture * (1. - ramp(r, .79, 1.018))
        if amount("eye_iris") or brighten:
            ring = iris * ramp(r, .23, .53)
            body, support = _donor(original, iris, max(.55, radius * .18))
            # Model the gentle crescent of reflected light beneath the pupil.
            falloff = .80 + .20 * np.tanh((x * down[0] + y * down[1]) * 1.9)
            lit = (1. - ramp(original, 40., 72.)) * ramp(original, .2, 6.)
            emphasis = np.clip(original - body, -2., 4.2) * .58 + 8.9 * falloff
            lift = amount("eye_iris") * emphasis + 1.85 * brighten
            alter(delta_l=lift, weight=ring * lit * ramp(support, .08, .36))
        if amount("eye_catchlight"):
            low = broad_blur(original, max(.9, .30 * radius))
            spot = ramp(original - low, 4., 24.) * ramp(original, 25., 60.)
            alter(delta_l=np.clip((98. - original) * .53, 0., 12.),
                  weight=spot * iris * amount("eye_catchlight"))


def finish_lab(lab, skin, params, points, scale, alter, detail_mask):
    """Accumulate edits before a single display-colour conversion."""
    if any(params.get(k) for k in SKIN_KEYS):
        _frequency(lab, skin, scale, params, alter, detail_mask)
    if points is None:
        return
    geo = _Layout(points, skin.shape, scale)
    if any(params.get(k) for k in LIGHT_KEYS):
        _lights(lab, skin, params, geo, alter)
    if any(params.get(k) for k in CREASE_KEYS):
        _lines(lab, skin, params, geo, alter)
    if any(params.get(k) or any(params.get(side) for side in SIDE_PAIRS[k]) for k in _GAZE_KEYS):
        _eyes(lab, skin, params, geo, alter)
