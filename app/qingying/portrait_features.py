"""Local, editable portrait corrections using existing face landmarks.

These deterministic filters do not synthesize a face or identify semantic acne,
wrinkles or teeth. Conservative geometry and color candidates restrict each
operation. Input/output are normalized display sRGB float32. All radii are based
on face/image scale, and intermediate arrays are confined to the active ROI.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .portrait import (
    _LEFT_BROW, _LEFT_EYE, _LIPS, _OVAL, _RIGHT_BROW, _RIGHT_EYE,
)


SKIN_KEYS = ("skin_uniform", "skin_redness", "skin_yellow", "skin_shine",
             "skin_blemish", "skin_wrinkles")
FACE_KEYS = ("under_eye", "nasolabial", "eye_brighten", "eye_detail",
             "teeth_whiten", "lip_saturation", "lip_tint", "lip_brighten", "blush", "brow_define")
FEATURE_KEYS = SKIN_KEYS + FACE_KEYS
# Lipstick shades as Lab (a, b) colour targets. The first five keep their
# released values so saved recipes render identically. "custom" is built from
# lip_hue/lip_chroma (kept for MCP / power users; the UI shows shades only).
LIP_PRESETS = {"auto": (16., 10.), "nude": (16., 10.), "rose": (24., 7.),
               "peach": (21., 16.), "brick": (24., 19.), "berry": (29., 1.),
               "milktea": (13., 14.), "coral": (30., 26.), "pumpkin": (26., 30.),
               "tomato": (40., 28.), "classic_red": (44., 22.), "sakura": (26., 2.),
               "wine": (30., 6.)}
# Optional target lightness for shades that are clearly lighter/darker than a
# natural lip; released shades have none so old recipes are unchanged.
LIP_SHADE_LIGHTNESS = {"milktea": 60., "coral": 58., "pumpkin": 52., "tomato": 48.,
                       "classic_red": 44., "sakura": 64., "wine": 32.}
# Display order and Chinese names for the shade palette.
LIP_SHADES = (("milktea", "奶茶"), ("nude", "豆沙"), ("peach", "蜜桃"), ("coral", "珊瑚"),
              ("pumpkin", "南瓜橘"), ("tomato", "番茄红"), ("classic_red", "正红"), ("brick", "砖红"),
              ("rose", "玫瑰"), ("sakura", "樱花粉"), ("berry", "莓果"), ("wine", "酒红"))


def lip_preset_hue_chroma(name: str) -> tuple[float, float]:
    """Hue angle (deg) and chroma of a preset, for showing it on the custom sliders."""
    a, b = LIP_PRESETS.get(name, LIP_PRESETS["nude"])
    return float(np.degrees(np.arctan2(b, a)) % 360), float(np.hypot(a, b))
_INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
               310, 311, 312, 13, 82, 81, 80, 191]
_LEFT_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
_RIGHT_LOWER = [263, 249, 390, 373, 374, 380, 381, 382, 362]


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    # Transfers cost more than small CPU blurs. Only migrate measured large radii.
    from . import gpu
    if gpu.enabled() and sigma >= 20 and image.shape[0]*image.shape[1] >= 400000:
        try:
            return gpu.gaussian(image,max(.45,float(sigma)))
        except Exception as error:
            gpu.failed(error)
    return cv2.GaussianBlur(image, (0, 0), max(0.45, float(sigma)),
                            borderType=cv2.BORDER_REFLECT_101)


def _polygon(shape: tuple[int, int], points: np.ndarray, sigma: float,
             inset: float = 0.0) -> np.ndarray:
    mask = np.zeros(shape, np.float32)
    if len(points) < 3:
        return mask
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1.0)
    if inset > 0:
        radius = max(1, int(round(inset)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        mask = cv2.erode(mask, kernel)
    hard = mask.copy()
    if sigma > 0:
        mask = _blur(mask, sigma)
    # Feather inward: never spill across a feature boundary into skin or teeth.
    mask *= hard
    mask[mask < 1e-5] = 0.0
    return np.clip(mask, 0, 1)


def _line_mask(shape: tuple[int, int], points: np.ndarray, width: float,
               sigma: float) -> np.ndarray:
    mask = np.zeros(shape, np.float32)
    pts = np.rint(points).astype(np.int32)
    cv2.polylines(mask, [pts], False, 1.0, max(1, int(round(width))))
    mask = _blur(mask, sigma)
    mask[mask < 1e-5] = 0.0
    return np.clip(mask, 0, 1)


def _face_points(face: dict[str, Any] | None, width: int,
                 height: int) -> np.ndarray | None:
    if face is None:
        return None
    points = np.asarray(face.get("landmarks", []), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 468:
        return None
    if not np.isfinite(points).all():
        return None
    return np.clip(points, 0, 1) * np.array([max(1, width - 1), max(1, height - 1)], np.float32)


def _feature_masks(shape: tuple[int, int], points: np.ndarray,
                   face_scale: float, active: set[str] | None = None) -> dict[str, np.ndarray | float]:
    """Build only masks consumed by active controls, retaining exact kernels."""
    active = set(FACE_KEYS) if active is None else active
    result: dict[str, np.ndarray | float] = {}
    feather = max(0.6, face_scale * 0.003)
    if active & {"under_eye", "eye_brighten", "eye_detail"}:
        left_eye = _polygon(shape, points[_LEFT_EYE], feather)
        right_eye = _polygon(shape, points[_RIGHT_EYE], feather)
        result["eyes"] = np.maximum(left_eye, right_eye)
    if "brow_define" in active:
        result["brows"] = np.maximum(_polygon(shape, points[_LEFT_BROW], feather),
                                     _polygon(shape, points[_RIGHT_BROW], feather))
    if active & {"teeth_whiten", "lip_saturation", "lip_tint", "lip_brighten"}:
        mouth_inner = _polygon(shape, points[_INNER_LIPS], feather * 0.6)
        result["mouth_inner"] = mouth_inner
        if active & {"lip_saturation", "lip_tint", "lip_brighten"}:
            mouth_outer = _polygon(shape, points[_LIPS], feather)
            result["lips"] = mouth_outer * (1.0 - np.clip(mouth_inner * 1.6, 0, 1))
    eye_center = (points[33] + points[133] + points[263] + points[362]) * 0.25
    down = points[152] - eye_center
    down /= max(float(np.linalg.norm(down)), 1.0)
    if "under_eye" in active:
        under = np.zeros(shape, np.float32)
        for sequence in (_LEFT_LOWER, _RIGHT_LOWER):
            border = points[sequence]
            eye_width = max(1.0, float(np.linalg.norm(border[0] - border[-1])))
            zone = np.concatenate([border + down * eye_width * 0.04,
                                   border[::-1] + down * eye_width * 0.36])
            under = np.maximum(under, _polygon(shape, zone, eye_width * 0.075))
        under *= 1.0 - np.clip(result["eyes"] * 2, 0, 1)
        result["under_eye"] = under
    if "nasolabial" in active:
        folds = np.zeros(shape, np.float32)
        nose = points[1]
        for nostril_id, corner_id in ((98, 61), (327, 291)):
            nostril, corner = points[nostril_id], points[corner_id]
            outward = corner - nose
            outward -= down * float(np.dot(outward, down))
            outward /= max(float(np.linalg.norm(outward)), 1.0)
            start = nostril + outward * face_scale * 0.012
            end = corner + outward * face_scale * 0.025 + down * face_scale * 0.055
            middle = (start + end) * 0.5 + outward * face_scale * 0.02
            folds = np.maximum(folds, _line_mask(shape, np.array([start, middle, end]),
                                                 face_scale * 0.024, face_scale * 0.012))
        result["nasolabial"] = folds
    if "blush" in active:
        yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
        across = np.array([down[1], -down[0]], np.float32)
        cheeks = np.zeros(shape, np.float32)
        for ids in ((50, 187), (280, 411)):
            center = (points[ids[0]] + points[ids[1]]) * 0.5
            dx, dy = xx - center[0], yy - center[1]
            u = (dx * across[0] + dy * across[1]) / max(1, face_scale * 0.105)
            v = (dx * down[0] + dy * down[1]) / max(1, face_scale * 0.07)
            radial = u * u + v * v
            field = np.exp(-0.5 * radial)
            field[radial > 6.25] = 0
            cheeks = np.maximum(cheeks, field)
        result["blush"] = cheeks
    if "teeth_whiten" in active:
        mouth_width = max(1.0, float(np.linalg.norm(points[78] - points[308])))
        opening = max(0.0, float(np.dot(points[14] - points[13], down)))
        result["mouth_open_ratio"] = opening / mouth_width
    return result


def _small_spot_candidates(luminance: np.ndarray, a_channel: np.ndarray,
                            skin: np.ndarray, scale: float) -> np.ndarray:
    """Small dark/red local contrast candidates, explicitly not acne inference."""
    sigma = max(0.8, scale * 0.007)
    local_l = _blur(luminance, sigma)
    local_a = _blur(a_channel, sigma)
    dark = local_l - luminance
    red = a_channel - local_a
    seeds = ((dark > 6.0) | ((dark > 3.0) & (red > 2.8))) & (skin > 0.6)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8), 8)
    selected = np.zeros_like(luminance, np.float32)
    min_area = max(2, round((scale * 0.0015) ** 2))
    max_area = max(6, round(np.pi * (scale * 0.015) ** 2))
    for index in range(1, count):
        x, y, w, h, area = (int(n) for n in stats[index])
        if not min_area <= area <= max_area or max(w, h) > 3.5 * max(1, min(w, h)):
            continue
        if area < w * h * 0.22:
            continue
        tile = selected[y:y+h, x:x+w]
        tile[labels[y:y+h, x:x+w] == index] = 1
    selected = _blur(selected, max(0.55, scale * 0.0018))
    selected[selected < 1e-4] = 0
    return selected * skin


def _shine_reduction(lab: np.ndarray, skin: np.ndarray, scale: float, blur=_blur, *, protected=False) -> np.ndarray:
    """Local specular excess, not a global highlight/face darkening curve.

    Estimate diffuse tone from masked neighbours. Work on a low-frequency
    luminance layer so pore contrast survives. Low-chroma bright excess gets
    extra weight, while even bright skin and broad illumination are protected.
    """
    sample=skin>.3
    if not np.any(sample):return np.zeros(skin.shape,np.float32)
    lum=lab[...,0]
    def surface_blur(a, radius):
        if protected:
            from .portrait_precision import skin_blur
            return skin_blur(a,skin,radius)
        return _blur(a,radius)
    fine=surface_blur(lum,max(.55,scale*.003))
    sigma=max(1.,scale*.055)
    support=blur(skin,sigma)
    local=blur(fine*skin,sigma)/np.maximum(support,1e-5)
    chroma=np.sqrt(lab[...,1]**2+lab[...,2]**2)
    local_chroma=blur(chroma*skin,sigma)/np.maximum(support,1e-5)
    q60,q90=np.percentile(fine[sample],[60,90])
    bright=np.clip((fine-max(25.,q60-2.))/max(8.,q90-q60),0,1)
    excess=np.maximum(fine-local-1.2,0)
    desaturation=np.clip((local_chroma-chroma-1.)/8.,0,1)
    # Remove a bounded fraction of the excess; never erase all highlight form.
    local_peak=excess*(.78+.22*desaturation)
    broad_peak=np.maximum(fine-q60-3.,0)*desaturation*.45
    reduction=np.minimum(np.maximum(local_peak,broad_peak),18.)*bright
    reduction=surface_blur(reduction,max(.5,scale*.002))
    reduction[support<.15]=0
    return reduction.astype(np.float32)


def _blemish_candidates(lab: np.ndarray, skin: np.ndarray, scale: float) -> np.ndarray:
    """Compact dark/red/bright defects; suppress fine grain and line-like hairs.

    This is local appearance detection, not a medical acne classifier. A two
    scale band rejects broad lighting and sensor grain. Connected-region shape
    constraints keep long hairs, creases and feature edges out of the repair.
    """
    lum=lab[...,0];fine=_blur(lum,max(.55,scale*.0018))
    nearby=_blur(fine,max(1.1,scale*.009))
    skin_sample=skin>.65
    if not np.any(skin_sample):return np.zeros(skin.shape,np.float32)
    noise=float(np.median(np.abs(lum-fine)[skin_sample]))
    threshold=max(1.8,noise*2.5)
    dark=nearby-fine;bright=-dark
    red=_blur(lab[...,1],max(.55,scale*.0018))-_blur(lab[...,1],max(1.1,scale*.009))
    selected=np.zeros(skin.shape,np.float32)
    max_area=max(8.,np.pi*(scale*.014)**2)
    # Test opposite contrast polarities separately. Joining a defect's bright
    # centre with its dark band-pass halo makes one oversized component and
    # previously rejected otherwise valid small white/dark blemishes entirely.
    for seeds in (((dark>threshold)|((red>2.)&(dark>.7)))&skin_sample,
                  (bright>threshold*1.45)&skin_sample):
        count,labels,stats,_=cv2.connectedComponentsWithStats(seeds.astype(np.uint8),8)
        for i in range(1,count):
            x,y,w,h,area=(int(v) for v in stats[i])
            if area<2 or area>max_area or max(w,h)>max(3.,scale*.04):continue
            if max(w,h)>2.6*max(1,min(w,h)) or area<w*h*.28:continue
            component=(labels[y:y+h,x:x+w]==i)
            selected[y:y+h,x:x+w][component]=1.
    if not np.any(selected):return selected
    # Cover the full defect, including the weak surrounding coloured rim.
    radius=max(1,round(scale*.0015))
    selected=cv2.dilate(selected,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    selected=_blur(selected,max(.55,scale*.0014))
    selected[selected<1e-4]=0
    return np.minimum(selected,1.)*skin


def _protect_reflections(lab, original, skin, strength):
    """Share highlight headroom between shine and diffuse skin edits.

    Flattening an already clipped reflection below its shoulder leaves a
    grey island. Compress the whole Lab correction smoothly, keeping the
    direction of local colour recovery and room for higher slider values.
    """
    light = original[..., 0]
    bright = (skin > 0.) & (light > 86.) & (lab[..., 0] < light)
    if not np.any(bright):
        return
    from .skin_guard import ramp
    before = original[bright]
    change = lab[bright] - before
    light, a, b = before.T
    white = ramp(light, 86., 97.) * (1. - ramp(np.hypot(a, b), 6., 22.))
    room = .95 + 2.3 * strength + .38 * (100. - light)
    over = 1. - room / np.hypot(room, change[:, 0])
    lab[bright] -= change * (white * over)[:, None]


def apply_features(rgb_display: np.ndarray, mask: np.ndarray | None,
                   face: dict[str, Any] | None, params: dict[str, Any], *,
                   detail_mask: np.ndarray | None = None, include_tone: bool = False) -> np.ndarray:
    """Apply 0..100 corrections; no reliable face => facial features are no-ops.

    Skin corrections respect the provided editable mask. Under-eye/fold/blush
    also intersect that mask. An empty or missing mask means no skin corrections;
    eye, brow, lip and tooth corrections use their own feature masks. The caller
    may explicitly reject unavailable controls rather than silently enabling them.
    All-zero controls and non-target pixels are bit-exact identity.
    """
    source = np.asarray(rgb_display)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("人像细节处理需要 H×W×3 的 RGB 图片。")
    if source.dtype != np.float32:
        source = source.astype(np.float32)
    strengths = {}
    for key in FEATURE_KEYS:
        value = float(params.get(key, 0.0))
        if not np.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"{key} 必须在 0～100 之间。")
        strengths[key] = value / 100.0
    from . import portrait_precision as precision
    from .portrait_specs import EXTRA_FEATURES, EXTRA_RANGES
    from .skin_guard import broad_blur, ramp
    enhanced = precision.has_lab_effect(params)
    if enhanced or any(params.get(k) for k in EXTRA_FEATURES):
        for key in (*EXTRA_FEATURES, *precision.SKIN_KEYS):
            value = params.get(key, 0)
            lo, hi = EXTRA_RANGES[key]
            if isinstance(value, bool) or not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{key} 必须在 {lo:g}～{hi:g} 之间")
    trims = precision.linked_strengths(params, strengths)
    if not (any(strengths.values()) or enhanced):
        return source.copy()
    blur = broad_blur if enhanced else _blur
    height, width = source.shape[:2]
    points = _face_points(face, width, height)
    if points is None:
        for key in FACE_KEYS:
            strengths[key] = 0.0
        enhanced = any(params.get(k) for k in precision.SKIN_KEYS)
    if not (any(strengths.values()) or enhanced):
        return source.copy()
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float32)
        if mask.shape != (height, width) or not np.isfinite(mask).all():
            raise ValueError("人像蒙版尺寸不符或包含无效数值。")
    bounds = []
    needs_skin = enhanced or any(strengths[key] for key in SKIN_KEYS + ("under_eye", "nasolabial", "blush"))
    if mask is not None and needs_skin:
        rows = np.flatnonzero(np.any(mask > 1e-5, axis=1))
        cols = np.flatnonzero(np.any(mask > 1e-5, axis=0))
        if len(rows) and len(cols):
            bounds.append((int(cols[0]), int(rows[0]), int(cols[-1])+1, int(rows[-1])+1))
    face_scale = None
    if points is not None:
        oval = points[_OVAL]
        # The face's geometric width stays stable under rotation in the image.
        face_scale = max(16.0, float(np.linalg.norm(points[234] - points[454])))
        if enhanced or any(strengths[key] for key in FACE_KEYS):
            low, high = oval.min(axis=0), oval.max(axis=0)
            bounds.append((int(np.floor(low[0])), int(np.floor(low[1])),
                           int(np.ceil(high[0]))+1, int(np.ceil(high[1]))+1))
    if not bounds:
        return source.copy()
    if face_scale is None:
        face_scale = max(16.0, min(max(b[2] for b in bounds)-min(b[0] for b in bounds),
                                   max(b[3] for b in bounds)-min(b[1] for b in bounds)))
    pad = max(4, int(np.ceil(face_scale * 0.18)))
    x0 = max(0, min(b[0] for b in bounds)-pad)
    y0 = max(0, min(b[1] for b in bounds)-pad)
    x1 = min(width, max(b[2] for b in bounds)+pad)
    y1 = min(height, max(b[3] for b in bounds)+pad)
    if x1 <= x0 or y1 <= y0:
        return source.copy()
    crop = source[y0:y1, x0:x1]
    shape = crop.shape[:2]
    skin = np.zeros(shape, np.float32) if mask is None else np.clip(mask[y0:y1, x0:x1], 0, 1).copy()
    skin[skin < 1e-5] = 0
    lab = cv2.cvtColor(np.ascontiguousarray(np.clip(crop, 0, 1)), cv2.COLOR_RGB2Lab)
    original_lab = lab.copy()
    touched = np.zeros(shape, bool)

    def alter(delta_l=0.0, delta_a=0.0, delta_b=0.0, weight=None):
        nonlocal touched
        if weight is None:
            return
        weight = np.asarray(weight, dtype=np.float32)
        weight = np.where(weight > 1e-5, weight, 0.0)
        changed = np.zeros(shape, bool)
        for channel, delta in enumerate((delta_l, delta_a, delta_b)):
            if np.isscalar(delta) and delta == 0:
                continue
            step = np.asarray(delta, np.float32) * weight
            lab[..., channel] += step
            changed |= np.abs(step) > 1e-6
        touched |= changed

    protected = params.get("skin_algorithm_version", 2) == 3
    def surface_blur(a, radius):
        return precision.skin_blur(a, skin, radius) if protected else _blur(a, radius)

    if strengths["skin_uniform"] and np.any(skin):
        small = surface_blur(lab[..., 1:], face_scale * 0.006)
        if enhanced or protected:
            broad, support = precision._donor(small, skin, face_scale * .035)
            broad[support < .12] = small[support < .12]
        else:
            broad = blur(small, face_scale * 0.035)
        delta = np.clip(broad-small, -7, 7)
        alter(delta_a=delta[..., 0], delta_b=delta[..., 1],
              weight=skin * strengths["skin_uniform"] * 0.72)
    if strengths["skin_redness"] and np.any(skin > 0.3):
        a = lab[..., 1]
        baseline = float(np.percentile(a[skin > 0.3], 25))
        candidate = np.clip((a-max(3, baseline)-1.5)/10, 0, 1)
        alter(delta_a=-np.minimum(np.maximum(a, 0)*0.32, 9),
              weight=skin*candidate*strengths["skin_redness"])
    if strengths["skin_yellow"]:
        b = lab[..., 2]
        candidate = np.clip((b-7)/16, 0, 1)
        alter(delta_b=-np.minimum(np.maximum(b, 0)*0.28, 9),
              weight=skin*candidate*strengths["skin_yellow"])
    if strengths["skin_shine"] and np.any(skin > 0.3):
        if params.get("skin_algorithm_version",2)==1:
            luminance = lab[..., 0]
            broad = _blur(luminance, face_scale*0.035)
            q60, q90 = np.percentile(luminance[skin > 0.3], [60, 90])
            peak = np.clip((luminance-broad-1.0)/7, 0, 1)
            bright = np.clip((luminance-q60)/max(5.0, q90-q60), 0, 1)
            shine = _blur(peak*bright, face_scale*0.003)
            alter(delta_l=-7.0, weight=skin*shine*strengths["skin_shine"])
        elif enhanced:
            precision.reduce_shine(lab,skin,face_scale,strengths["skin_shine"],alter,protected=protected)
        else:
            alter(delta_l=-_shine_reduction(lab,skin,face_scale,blur,protected=protected),
                  weight=skin*strengths["skin_shine"])
    if strengths["skin_blemish"] and np.any(skin):
        if params.get("skin_algorithm_version",2)==1:
            spots = _small_spot_candidates(lab[..., 0], lab[..., 1], skin, face_scale)
            nearby = _blur(lab, max(0.8, face_scale*0.007))
            delta = np.clip(nearby-lab, [-16, -10, -10], [16, 10, 10])
            alter(delta[..., 0], delta[..., 1], delta[..., 2],
                  spots*strengths["skin_blemish"]*0.75)
        else:
            spots=_blemish_candidates(lab,skin,face_scale)
            # Build a diffuse target from nearby *unselected* skin, so a spot
            # cannot teach the blur to copy its own red/dark core back into it.
            donor=skin*(1.-np.clip(spots*1.6,0,1))
            sigma=max(1.2,face_scale*.012)
            support=_blur(donor,sigma)
            nearby=_blur(lab*donor[...,None],sigma)/np.maximum(support[...,None],1e-5)
            delta=np.clip(nearby-lab,[-22,-13,-13],[22,13,13])
            alter(delta[...,0],delta[...,1],delta[...,2],
                  spots*strengths["skin_blemish"]*.95*(support>.2))
    if strengths["skin_wrinkles"]:
        fine = surface_blur(lab[..., 0], face_scale*0.0018)
        medium = surface_blur(fine, face_scale*0.007)
        shadow = np.clip(medium-fine-0.5, 0, 5)
        alter(delta_l=shadow, weight=skin*strengths["skin_wrinkles"]*0.7)

    local_points = None if points is None else points - np.array([x0, y0], np.float32)
    if enhanced:
        fine_skin = skin if detail_mask is None else detail_mask[y0:y1, x0:x1]
        precision.finish_lab(lab, skin, params, local_points, face_scale, alter, fine_skin)
        if protected and (strengths["skin_shine"] or params.get("skin_even")):
            _protect_reflections(lab, original_lab, skin, strengths["skin_shine"])
    if points is not None and any(strengths[key] for key in FACE_KEYS):
        left_right = precision.side_weights(shape, local_points, trims)
        def amount(key):
            return left_right.get(key, strengths[key])
        active = {key for key in FACE_KEYS if strengths[key]}
        if enhanced:
            # Precision eye controls share one aperture and tone curve.
            active -= {"eye_brighten", "eye_detail"}
        masks = _feature_masks(shape, local_points, face_scale, active)
        if enhanced:
            # Geometry gives a hard no-spill contour. Suppress any step on
            # its inside without blurring the image or changing lip/eye shape.
            if "under_eye" in masks:
                masks["under_eye"] = blur(masks["under_eye"], max(.8, face_scale * .017))
            for key in ("brows", "lips", "mouth_inner"):
                if key in masks:
                    radius = face_scale * (.0052 if key == "lips" else .0035)
                    feather = blur(masks[key], max(.56, radius))
                    masks[key] = ramp(feather, .30, .90) * ramp(masks[key], .18, .80)
        if strengths["under_eye"] or strengths["nasolabial"]:
            if enhanced:
                # Estimate diffuse skin without mixing brow and eyelash colours.
                nearby, support = precision._donor(lab, skin, face_scale * .052)
                nearby[support < .10] = lab[support < .10]
            else:
                nearby = _blur(lab, face_scale*0.065)
            shadow = np.clip(nearby[..., 0]-lab[..., 0]-0.5, 0, 12)
            if strengths["under_eye"]:
                region = masks["under_eye"] * skin * amount("under_eye")
                alter(delta_l=shadow*0.8,
                      delta_a=np.clip(nearby[..., 1]-lab[..., 1], -4, 4)*0.28,
                      delta_b=np.clip(nearby[..., 2]-lab[..., 2], -4, 4)*0.28,
                      weight=region)
            if strengths["nasolabial"]:
                alter(delta_l=np.minimum(shadow, 8)*0.7,
                      weight=masks["nasolabial"]*skin*amount("nasolabial"))
        if strengths["eye_brighten"] and not enhanced:
            chroma = np.sqrt(lab[..., 1]**2+lab[..., 2]**2)
            candidate = np.clip((lab[..., 0]-38)/18, 0, 1)*np.clip((24-chroma)/16, 0, 1)
            region = masks["eyes"]*candidate*amount("eye_brighten")
            alter(delta_l=np.clip((96-lab[..., 0])*0.12, 0, 6),
                  delta_a=-lab[..., 1]*0.12, delta_b=-lab[..., 2]*0.16, weight=region)
        if strengths["eye_detail"] and not enhanced:
            detail = lab[..., 0]-_blur(lab[..., 0], face_scale*0.002)
            alter(delta_l=np.clip(detail*0.7, -4, 4),
                  weight=masks["eyes"]*amount("eye_detail"))
        if strengths["teeth_whiten"] and masks["mouth_open_ratio"] >= 0.055:
            saturation = cv2.cvtColor(np.ascontiguousarray(np.clip(crop, 0, 1)), cv2.COLOR_RGB2HSV)[..., 1]
            chroma = np.sqrt(lab[..., 1]**2+lab[..., 2]**2)
            candidate = np.clip((lab[..., 0]-45)/22, 0, 1)*np.clip((0.34-saturation)/0.16, 0, 1)
            candidate *= np.clip((30-chroma)/14, 0, 1)
            region = masks["mouth_inner"]*candidate*strengths["teeth_whiten"]
            alter(delta_l=np.clip((96-lab[..., 0])*0.13, 0, 6),
                  delta_a=-lab[..., 1]*0.22, delta_b=-np.maximum(lab[..., 2], 0)*0.48,
                  weight=region)
        if enhanced and "lips" in masks:
            # Keep wet shine, corners, dark creases and any visible teeth.
            masks["lips"] = precision.lip_matte(lab, masks, face_scale)
        if strengths["lip_saturation"]:
            alter(delta_a=np.clip(lab[..., 1]*0.30, -10, 10),
                  delta_b=np.clip(lab[..., 2]*0.22, -7, 7),
                  weight=masks["lips"]*strengths["lip_saturation"])
        if strengths["lip_tint"] and params.get("lip_color", "nude") != "original":
            # Shift the local median chroma toward a selected lipstick shade,
            # retaining original luminance, highlights, lip lines and local
            # chroma variation. Never paint a flat opaque RGB colour.
            colours=dict(LIP_PRESETS)
            colour=params.get("lip_color","nude")
            if colour=="custom":
                hue=float(params.get("lip_hue",32.));chroma=float(params.get("lip_chroma",19.))
                if not (np.isfinite([hue,chroma]).all() and 0<=hue<=360 and 0<=chroma<=50):
                    raise ValueError("自定义唇色的色相或浓度无效")
                colours["custom"]=(chroma*float(np.cos(np.radians(hue))),chroma*float(np.sin(np.radians(hue))))
            if colour not in colours:raise ValueError("不支持的唇色")
            sample=masks["lips"]>.55
            if np.any(sample):
                baseline=np.median(lab[...,1:][sample],axis=0)
                target=np.array(colours[colour],np.float32)
                delta=np.clip(target-baseline,-16.,16.)
                # Highlights receive less pigment without losing their shine.
                highlight=1.-np.clip((lab[...,0]-72.)/24.,0,1)*.6
                delta_l=0.0
                if colour in LIP_SHADE_LIGHTNESS:
                    # Lighter/darker shades move lip lightness part of the way,
                    # keeping lip lines and highlights (relative shift only).
                    base_l=float(np.median(lab[...,0][sample]))
                    delta_l=float(np.clip(LIP_SHADE_LIGHTNESS[colour]-base_l,-14.,10.))*.6
                if enhanced:
                    # Adapt to the photographed lip pigment. A mostly global
                    # hue offset keeps real local variation and moist highlights.
                    target = precision.lip_ink(colour, target, baseline)
                    diffuse, _ = precision._donor(lab[...,1:], masks["lips"], max(.8, face_scale*.013))
                    offset = .76*(target-baseline) + .24*(target-diffuse)
                    np.clip(offset, -20., 20., out=offset)
                    alter(delta_l=delta_l, delta_a=offset[...,0], delta_b=offset[...,1],
                          weight=masks["lips"]*strengths["lip_tint"]*.92)
                else:
                    alter(delta_l=delta_l*highlight if delta_l else 0.0,
                          delta_a=float(delta[0]),delta_b=float(delta[1]),
                          weight=masks["lips"]*strengths["lip_tint"]*.85*highlight)
        if strengths["lip_brighten"]:
            # Midtone lift on the lips only; specular highlights and the dark
            # mouth line receive less, so lip texture and shape survive.
            lum = lab[..., 0]
            protect = (1.-np.clip((lum-70.)/20.,0,1)*.8)*np.clip((lum-12.)/14.,0,1)
            lift = 9. + np.clip((54. - lum)*.47, 0., 8.) if enhanced else 9.
            alter(delta_l=lift*protect, weight=masks["lips"]*strengths["lip_brighten"])
        if strengths["blush"]:
            region = masks["blush"]*skin*amount("blush")
            if enhanced:
                room = 1. - .74 * ramp(lab[...,1], 10., 25.)
                region *= room * ramp(lab[...,0], 9., 27.) * (1. - .62 * ramp(lab[...,0], 65., 93.))
            alter(delta_a=5.8, delta_b=0.6, weight=region)
        if strengths["brow_define"]:
            nearby = blur(lab[..., 0], face_scale*0.025)
            hair = np.clip((nearby-lab[..., 0]-1)/12, 0, 1)
            if enhanced:
                base = lab[...,0]
                detail = base - blur(base, max(.56, face_scale * .0028))
                pigment = ramp(base, 2., 18.) * hair
                alter(delta_l=-7.2 + np.clip(detail*.51, -2.3, 2.5),
                      weight=masks["brows"]*pigment*amount("brow_define"))
            else:
                alter(delta_l=-5.0,
                      weight=masks["brows"]*hair*amount("brow_define"))
    if enhanced and include_tone and params.get("skin_tone"):
        # Apply relative a*/b* shifts before leaving Lab. On high-resolution
        # portraits this saves a full conversion and its rounding error.
        from .skin_tone import lab_offsets
        da, db, weight, room = lab_offsets(lab, skin, params["skin_tone"])
        alter(delta_a=da, delta_b=db * room, weight=weight)
    # Do not include unchanged Lab-roundtrip pixels, including closed-mouth
    # teeth whitening. Pixels outside all actual corrections are exactly intact.
    touched &= np.any(np.abs(lab-original_lab) > 1e-6, axis=2)
    if not np.any(touched):
        return source.copy()
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    rendered = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)
    if enhanced:
        # Remove the base RGB↔Lab lookup-table error from tiny feathered edits.
        rendered -= cv2.cvtColor(original_lab, cv2.COLOR_Lab2RGB)
        rendered += crop
        np.clip(rendered, 0., 1., out=rendered)
    output = source.copy()
    np.copyto(output[y0:y1, x0:x1], rendered, where=touched[..., None])
    return output
