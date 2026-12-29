"""Bounded working sets for new portrait corrections.

Only *corrections* may be interpolated back to a larger face. The source
texture stays at sensor/export resolution. Legacy photo recipes retain the
pre-Studio pixel path.
"""
from __future__ import annotations

import cv2
import numpy as np

from .portrait_specs import SIDE_PAIRS
from .portrait import _LEFT_EYE, _RIGHT_EYE, _LEFT_BROW, _RIGHT_BROW, _LIPS
from .portrait_features import _INNER_LIPS
from .portrait_precision import _support, guided_change, skin_blur
from .skin_guard import broad_blur, ramp


def _frame(rgb, face, mask):
    """Crop the person, leaving enough context for the smooth residual."""
    region = _support(mask)
    h, w = rgb.shape[:2]
    if face:
        points = np.asarray(face["landmarks"], np.float32) * (w - 1, h - 1)
        fw = max(16., float(np.linalg.norm(points[454] - points[234])))
        x0, y0 = np.floor(points.min(axis=0)).astype(int)
        x1, y1 = np.ceil(points.max(axis=0)).astype(int) + 1
        if region is not None:
            y0, y1 = min(y0, region[0].start), max(y1, region[0].stop)
            x0, x1 = min(x0, region[1].start), max(x1, region[1].stop)
    elif region is not None:
        (y0, y1), (x0, x1) = [(sl.start, sl.stop) for sl in region]
        fw = float(max(16, min(y1-y0, x1-x0)))
        points = None
    else:
        return None
    border = max(8, int(.066 * fw))
    ys = slice(max(0, y0-border), min(h, y1+border))
    xs = slice(max(0, x0-border), min(w, x1+border))
    if points is not None:
        points -= [xs.start, ys.start]
    return (ys, xs), points, fw


def _non_skin_features(shape, points, params):
    """Only these feature polygons can be adjusted outside the skin mask."""
    coverage = np.zeros(shape, np.uint8)
    if points is None:
        return coverage
    pts = np.rint(points).astype(np.int32)
    for i, key in enumerate((_LEFT_EYE, _RIGHT_EYE)):
        if any(params.get(k) or params.get(SIDE_PAIRS[k][i]) for k in (
                "eye_brighten", "eye_detail", "eye_white", "eye_redness", "eye_iris", "eye_catchlight")):
            cv2.fillPoly(coverage, [pts[key]], 1)
        if params.get("brow_define") or params.get(SIDE_PAIRS["brow_define"][i]):
            cv2.fillPoly(coverage, [pts[(_LEFT_BROW, _RIGHT_BROW)[i]]], 1)
    lips = any(params.get(k) for k in ("lip_tint", "lip_saturation", "lip_brighten", "lip_lines"))
    if lips:
        cv2.fillPoly(coverage, [pts[_LIPS]], 1)
    if lips or params.get("teeth_whiten"):
        cv2.fillPoly(coverage, [pts[_INNER_LIPS]], int(bool(params.get("teeth_whiten"))))
    return coverage


def bounded_edit(rgb, face, mask, texture, params, checkpoint, *, repair=False):
    """Compute weighted deltas, restore full-scale boundaries and detail."""
    from .portrait_precision import repair_spots
    from .portrait_features import apply_features

    def process(source, subject, skin, detail, matte=None, recovered=None):
        if repair:
            return repair_spots(source, detail, subject, params, tone=skin, matte=matte, recovered=recovered)
        return apply_features(source, skin, subject, params, detail_mask=detail, include_tone=True)

    frame = _frame(rgb, face, mask)
    if frame is None:
        return rgb
    rect, points, span = frame
    base = rgb[rect]
    h, w = base.shape[:2]
    target = 1056 if repair else 640
    ratio = min(1., target / max(w, h))
    if ratio >= .96 or min(h, w) < 16:
        return process(rgb, face, mask, texture)
    size = (max(2, round(w * ratio)), max(2, round(h * ratio)))
    local_face = None
    if points is not None:
        # MediaPipe coordinates in both engines are relative to the oriented
        # source. Re-normalize to the exact cropped pixel grid.
        normalized = np.clip(points / (w - 1, h - 1), 0., 1.)
        local_face = {**face, "landmarks": normalized.tolist()}
    small = cv2.resize(base, size, interpolation=cv2.INTER_AREA)
    selected = texture[rect] if repair else mask[rect]
    low_skin = cv2.resize(selected, size, interpolation=cv2.INTER_AREA)
    detail = low_skin if repair or mask is texture else cv2.resize(
        texture[rect], size, interpolation=cv2.INTER_AREA)
    checkpoint()
    low_tone = (cv2.resize(mask[rect],size,interpolation=cv2.INTER_AREA)
                if repair and texture is not mask else low_skin)
    repair_weight = np.zeros_like(low_skin) if repair else None
    recovered = (np.zeros_like(low_skin) if repair and params.get("skin_red_spots")
                 and params.get("skin_guard") else None)
    edited = process(small, local_face, low_tone, detail, repair_weight, recovered)
    if recovered is not None and not recovered.any():
        recovered = None
    checkpoint()
    correction = edited - small
    if not np.any(correction):
        return rgb
    coverage = None if repair else _non_skin_features((h, w), points, params)
    destination = rgb.copy()
    # Expand in strips. Suppress any interpolated residual that would spill
    # into excluded lashes, lips, or an area erased with the skin brush.
    out = destination[rect]
    for start in range(0, h, 256):
        checkpoint()
        stop = min(start + 256, h)
        yy = (np.arange(start, stop, dtype=np.float32) + .5) * (size[1] / h) - .5
        xx = (np.arange(w, dtype=np.float32) + .5) * (size[0] / w) - .5
        mx, my = np.meshgrid(xx, yy)
        delta = cv2.remap(correction, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        low = cv2.remap(low_skin, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gate = selected[start:stop] / np.maximum(.0001, low)
        np.minimum(gate, 1., out=gate)
        if coverage is not None:
            np.maximum(gate, coverage[start:stop], out=gate)
        if repair_weight is not None:
            # A dark blemish centre can be smaller than one guide pixel. Do
            # not project the very defect back into the repair as fine grain.
            # Keep native detail away from confirmed, compact candidates.
            weight = cv2.remap(repair_weight, mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            if np.any(weight):
                if recovered is not None:
                    # The compact guard may have classified the centre of
                    # a confirmed red mark as a coloured occluder. Do not
                    # reproject its jagged contour over the repaired skin.
                    agreement = cv2.remap(recovered, mx, my, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE)
                    allowed = ramp(selected[start:stop], 0., .026)
                    allowed *= ramp(mask[rect][start:stop], .035, .17)
                    gate += agreement*np.maximum(allowed-gate, 0.)
                fine_reference = cv2.remap(small, mx, my, cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE)
                residual = fine_reference - base[start:stop]
                np.clip(residual,-.14,.14,out=residual)
                agreement = np.einsum('ijk,ijk->ij',delta,residual)
                keep = ramp(agreement,.00002,.0016) * weight * .89
                delta += residual * keep[...,None]
        out[start:stop] += delta * gate[..., None]
        np.clip(out[start:stop], 0., 1., out=out[start:stop])
    return destination


def _preserve_pores(change, visible, span, detail):
    """Keep low-contrast pore clusters from becoming tonal corrections.

    The base of the guided filter still contains relief across several
    pixels. Reduce only the narrow part of its proposed correction, using
    the same post-repair skin support. Never reverse or amplify a change.
    No original spot pixels are sampled here.
    """
    if detail <= 45. or span <= 96.:
        return change
    strength = .83 * float(ramp(detail, 45., 89.) * ramp(span, 96., 264.))
    low = skin_blur(change, visible, max(.75, .0065*span))
    band = change - low
    # A strong local outlier can be a blemish or a specular edge. Retain
    # the intended correction in that case, even at maximum detail.
    keep = strength * (1. - ramp(np.abs(band), .011, .035))
    part = np.clip(band, np.minimum(change, 0.), np.maximum(change, 0.))
    return change - part * keep


def skin_layers(rgb, tone, texture, face, params, checkpoint):
    """Correct medium-scale unevenness; treat native grain separately."""
    frame = _frame(rgb, face, tone)
    if frame is None:
        return rgb
    rect, _, span = frame
    image = rgb[rect]
    h, w = image.shape[:2]
    light = cv2.transform(image, np.array([[.2126, .7152, .0722]], np.float32))
    smoothing = params["skin_smooth"] * .01
    brightness = params["skin_brighten"] * .01
    if smoothing:
        ratio = min(1., 928. / max(h, w))
        selected = texture[rect]
        if ratio == 1.:
            small = light
        else:
            size = (max(1, round(w*ratio)), max(1, round(h*ratio)))
            # Premultiply before reducing so a strand excluded at native
            # size cannot re-enter as a dark low-frequency skin sample.
            numerator = cv2.resize(light*selected, size, interpolation=cv2.INTER_AREA)
            selected = cv2.resize(selected, size, interpolation=cv2.INTER_AREA)
            small = numerator/np.maximum(selected, 1e-5)
        sigma = max(.58, span * ratio * .00265)
        radius = max(2, round(span * ratio * .018))
        base = skin_blur(small, selected, sigma)
        change = np.clip(guided_change(base, selected, radius, .0028), -.084, .084)
        change = _preserve_pores(change, selected, span*ratio, params["skin_detail"])
        checkpoint()
        if ratio < 1.:
            change = cv2.resize(change, (w, h), interpolation=cv2.INTER_LINEAR)
            base = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
        # Handle sub-pore detail separately from the broader correction.
        # Leave the exposure layer and clipped highlights alone.
        keep = (1. - params["skin_detail"] * .01) * .68
    output = rgb.copy()
    result = output[rect]
    for start in range(0, h, 384):
        checkpoint()
        rows = slice(start, start+384)
        y = light[rows]
        target = y.copy()
        if smoothing:
            medium = change[rows] * .89
            fine = y - base[rows]
            amount = smoothing * texture[rect][rows] * ramp(y, .039, .165)
            target += (medium - keep * fine) * amount
        if brightness:
            mid = 4. * target * (1. - target) * ramp(target, .030, .135)
            target += .065 * brightness * mid * tone[rect][rows]
        gain = target / np.maximum(y, 1e-6)
        gain[target == y] = 1.
        result[rows] *= gain[..., None]
        np.clip(result[rows], 0., 1., out=result[rows])
    return output


def _grain_pressure(light, mask):
    """Estimate poorly correlated pixel grain on visible, native skin.

    Compare a unit-noise-gain mixed second difference with a broader
    high pass. Optical detail tends to carry into adjacent pixels. Use
    both an absolute L* floor and the relative energy, so a finely
    textured, clean photo does not lose its requested contrast.
    """
    h, w = light.shape
    if min(h, w) < 12:
        return 0.
    # Keep neighbouring samples adjacent even on very large originals.
    step = max(1, int(np.ceil(np.sqrt((h*w)/190000.))))
    centre = light[1:-1:step, 1:-1:step]
    usable = (mask[1:-1:step, 1:-1:step] > .28) & (centre > 10.) & (centre < 96.)
    if np.count_nonzero(usable) < 120:
        return 0.
    cross = (light[0:-2:step, 1:-1:step] + light[2::step, 1:-1:step]
             + light[1:-1:step, 0:-2:step] + light[1:-1:step, 2::step])
    corners = (light[0:-2:step, 0:-2:step] + light[2::step, 2::step]
               + light[0:-2:step, 2::step] + light[2::step, 0:-2:step])
    mixed = (4.*centre - 2.*cross + corners) / 6.
    fine = .75*centre - .125*cross - .0625*corners
    noise = 1.4826 * np.median(np.abs(mixed[usable]))
    detail = 1.4826 * np.median(np.abs(fine[usable]))
    return float(ramp(noise, .50, 1.52) * ramp(noise/(detail + .02), .70, 1.17))


def native_skin_texture(source, edited, texture, face, amount, checkpoint):
    """Carry genuine native pore contrast through a matte complexion finish.

    Mid-frequency contour and colour corrections remain on the edited
    result. Only a bounded fine luminance band from the captured pixels is
    reintroduced. A chromatic residual gate avoids restoring red blemishes,
    and the independent texture mask excludes hair, makeup and feature edges.
    No synthetic grain or generated detail is introduced.
    """
    if not amount:
        return edited
    frame=_frame(edited,face,texture)
    if frame is None:
        return edited
    rect,_,span=frame
    base=source[rect]
    dst=edited[rect]
    mask=texture[rect]
    if not np.any(mask>.05):
        return edited
    # Use native image data, preserving full-size export detail. Avoid
    # adding large lighting/geometry corrections through this fine band.
    src=cv2.cvtColor(np.ascontiguousarray(base),cv2.COLOR_RGB2Lab)
    target=cv2.cvtColor(np.ascontiguousarray(dst),cv2.COLOR_RGB2Lab)
    L=src[...,0];outL=target[...,0]
    radius=max(.58,span*.0022)
    src_fine=L-broad_blur(L,radius)
    dst_fine=outL-broad_blur(outL,radius)
    a=src[...,1];b=src[...,2]
    a_delta=a-broad_blur(a,max(1.,span*.013))
    b_delta=b-broad_blur(b,max(1.,span*.013))
    red=ramp(a_delta-.50*np.maximum(b_delta,0.),1.65,5.5)
    # Strong point pigmentation and large residuals are not pore contrast.
    chroma=ramp(np.sqrt(a_delta*a_delta+b_delta*b_delta),3.7,12.)
    strength=float(np.sqrt(abs(float(amount))*.01))
    if amount < 0.:
        # Attenuate only the fine band still present after spot repair.
        # Subtracting the source residual could invert a corrected blemish.
        difference=-.82*strength*np.clip(dst_fine,-4.,4.)
        agree=(src_fine*dst_fine)>0.
    else:
        grain=_grain_pressure(L,mask)
        desired=src_fine*(1.+.85*strength*(1.-.55*grain))
        difference=np.clip(desired-dst_fine,-3.4,3.4)*(1.-.57*grain)
        # Restore only the same signed photographed detail. In particular do
        # not sharpen unrelated interpolation pixels or create halos.
        agree=(src_fine*difference)>0.
    visibility=ramp(np.abs(src_fine),.18,.72)*(1.-ramp(np.abs(src_fine),3.4,8.2))
    light=ramp(L,11.,28.)*(1.-ramp(L,82.,98.))
    weight=mask*visibility*light*(1.-red)*(1.-.80*chroma)
    difference*=agree*weight*strength
    checkpoint()
    if not np.any(np.abs(difference)>1e-5):
        return edited
    target[...,0]=np.clip(outL+difference,0.,100.)
    corrected=cv2.cvtColor(target,cv2.COLOR_Lab2RGB)
    neutral=cv2.cvtColor(cv2.cvtColor(np.ascontiguousarray(dst),cv2.COLOR_RGB2Lab),cv2.COLOR_Lab2RGB)
    out=edited.copy()
    np.copyto(out[rect],np.clip(dst+corrected-neutral,0.,1.),where=(np.abs(difference)>1e-5)[...,None])
    return out
