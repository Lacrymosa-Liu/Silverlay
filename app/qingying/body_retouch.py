"""Selected-person body skin mask, colour harmonisation and detail controls."""
from __future__ import annotations

import cv2
import numpy as np

from .model_runtime import analysis_image
from .portrait import _OVAL, _stroke_mask, apply_skin
from .portrait_specs import EXTRA_BODY
from .skin_guard import broad_blur, ramp
from .skin_tone import apply_skin_tone


def wants_body(params: dict) -> bool:
    follows = params.get("body_skin_sync") and (params.get("skin_tone") or params.get("skin_brighten"))
    return bool(follows or any(params.get(k) for k in EXTRA_BODY))


def _exclusion(shape, face):
    h, w = shape
    points = np.asarray(face["landmarks"], np.float32) * [w - 1, h - 1]
    oval = points[_OVAL]
    # Exclude the *entire* face, including its eyes, lips, masked-out hair
    # and any manually erased skin. Subtracting only edited skin would let the
    # body pass tint a mouth, or fill back a deliberately erased cheek.
    area = np.zeros(shape, np.float32)
    cv2.fillPoly(area, [np.rint(oval).astype(np.int32)], 1.)
    span = max(4., float(np.ptp(oval[:, 0])))
    blurred = broad_blur(area, max(.9, .022 * span))
    return np.maximum(area, ramp(blurred, .005, .46)), points, span


def body_mask(doc, face: dict, raw_skin, strokes, other_faces):
    from .body_skin import normalized_body_mask
    source = analysis_image(doc)
    source_id = doc.source_hash
    if source_id and doc.metadata.get("preview_only"):
        source_id += "|proxy"
    body = normalized_body_mask(source, face, source_id=source_id).copy()
    area, points, span = _exclusion(body.shape, face)
    body *= 1. - area
    if other_faces or face.get("face_count", 1) > 1:
        # A connected component can contain several people. Keep only a narrow
        # neck zone beneath this jaw. Do not guess the owner of remote hands.
        h, w = body.shape
        yy, xx = np.ogrid[:h, :w]
        north = points[10]
        jaw = points[152]
        down = jaw - north
        down /= max(1., np.linalg.norm(down))
        dx = xx.astype(np.float32) - float(jaw[0])
        dy = yy.astype(np.float32) - float(jaw[1])
        axial = (dx * float(down[0]) + dy * float(down[1])) / span
        across = (dx * float(down[1]) - dy * float(down[0])) / span
        body *= (1. - ramp(np.abs(across), .29, .47)) * ramp(axial, -.38, -.09)
        body *= 1. - ramp(axial, .34, .78)
        for other in other_faces:
            shield, _, _ = _exclusion(body.shape, other)
            body *= (1. - shield)
    h, w = raw_skin.shape
    if body.shape != (h, w):
        body = cv2.resize(body, (w, h), interpolation=cv2.INTER_LINEAR)
    body *= 1. - raw_skin
    for stroke in strokes:
        if stroke["mode"] == "erase":
            _stroke_mask(body, stroke)
    if doc.alpha is not None:
        body *= doc.alpha
    body[body < 1e-4] = 0.
    return body


def _reference(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    stride = max(1, max(mask.shape) // 720)
    samples = rgb[::stride, ::stride][mask[::stride, ::stride] > .58]
    if len(samples) < 16:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(samples.reshape(-1, 1, 3)), cv2.COLOR_RGB2Lab)[:, 0]
    low, high = np.percentile(lab[:, 0], [20, 80])
    subset = lab[(lab[:, 0] >= low) & (lab[:, 0] <= high)]
    return np.median(subset, axis=0)


def apply_body(doc, rgb, face, params, skin, body, checkpoint):
    """Estimate colour and body tone on a bounded guide, retaining native detail.

    Work at native resolution on previews and pixel-exact legacy sync. On
    large photos apply the low-frequency RGB difference only. Restore the
    full-size coverage so alpha edges, eraser strokes and holes are respected.
    """
    if not np.any(body > .04):
        return rgb
    h, w = rgb.shape[:2]
    limit = 2630 if params["body_blemish"] else 2080
    ratio = min(1., limit / max(w, h))
    if ratio >= .88 or min(h,w) < 32 or not any(params[key] for key in EXTRA_BODY):
        return _body_layers(rgb, face, params, skin, body, checkpoint)
    size = (max(2,round(w * ratio)), max(2,round(h * ratio)))
    small = cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
    selected = cv2.resize(body,size,interpolation=cv2.INTER_AREA)
    face_weight = cv2.resize(skin,size,interpolation=cv2.INTER_AREA)
    checkpoint()
    edited = _body_layers(small, face, params, face_weight, selected, checkpoint)
    delta = edited - small
    if not np.any(delta):
        return rgb
    output = rgb.copy()
    # Normalised convolution reconstructs the unmasked colour increment.
    # Capping its magnitude prevents faint edges producing amplified noise.
    sample = np.maximum(selected, .06)
    delta /= sample[...,None]
    np.clip(delta,-.30,.30,out=delta)
    for top in range(0,h,256):
        checkpoint()
        bottom = min(h,top+256)
        cols = np.flatnonzero(np.any(body[top:bottom] > 0.,axis=0))
        if not len(cols):
            continue
        left,right = int(cols[0]),int(cols[-1])+1
        tile = np.s_[top:bottom,left:right]
        transform = np.asarray([[size[0]/w, 0., (left+.5)*size[0]/w-.5],
                                [0., size[1]/h, (top+.5)*size[1]/h-.5]],np.float64)
        # Affine sampling uses absolute coordinates to avoid seams at strips.
        correction = cv2.warpAffine(delta, transform, (right-left,bottom-top),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
        dest = output[tile]
        dest += correction * body[tile][...,None]
        np.clip(dest,0.,1.,out=dest)
    return output


def _body_layers(rgb, face, params, skin, body, checkpoint):
    """Bounded strips keep full-body retouch off the photo's empty regions."""
    height,width = rgb.shape[:2]
    sync = bool(params.get("body_skin_sync"))
    brightness = min(100., params["body_brighten"] + (params["skin_brighten"] if sync else 0.))
    tone = float(np.clip(params["body_tone"] + (params["skin_tone"] if sync else 0.), -100., 100.))
    result = rgb
    if brightness:
        result = apply_skin(result, body, 0., brightness, detail=params["skin_detail"],
                            version=params["skin_algorithm_version"])
        checkpoint()
    if tone:
        result = apply_skin_tone(result, body, tone)
        checkpoint()
    if not any(params[k] for k in ("body_match", "body_uniform", "body_smooth", "body_blemish")):
        return result
    correction = None
    if params["body_match"]:
        target = _reference(result, skin)
        reference = _reference(result, body)
        if target is not None and reference is not None:
            correction = np.clip(target - reference, [-8., -12., -12.], [8., 12., 12.])
            correction = (correction * [.38, .86, .86] * params["body_match"] * .01).astype(np.float32)
    points = np.asarray(face["landmarks"], np.float32) * [width - 1, height - 1]
    span = float(np.clip(np.linalg.norm(points[234] - points[454]), 32., 1800.))
    output = result.copy()
    pad = max(12, int(span * .085))
    from .portrait_features import _blemish_candidates
    for top in range(0, height, 384):
        checkpoint()
        bottom = min(top + 384, height)
        cols = np.flatnonzero(np.any(body[top:bottom] > 0., axis=0))
        if not len(cols):
            continue
        left, right = max(0, int(cols[0]) - pad), min(width, int(cols[-1]) + 1 + pad)
        start = max(0, top - pad)
        section = np.s_[start:bottom + pad, left:right]
        weight = body[section]
        lab = cv2.cvtColor(np.ascontiguousarray(result[section]), cv2.COLOR_RGB2Lab)
        before = lab.copy()
        light = lab[..., 0]
        if params["body_blemish"]:
            spots = _blemish_candidates(lab, weight, span)
            donors = weight * (1. - spots)
            support = broad_blur(donors, max(1., span * .011))
            adjacent = broad_blur(lab * donors[..., None], max(1., span * .011))
            diff = adjacent / np.maximum(support[..., None], 1e-5) - lab
            lab += np.clip(diff, -16., 16.) * (spots * (support > .27) * params["body_blemish"] * .008)[..., None]
        if params["body_smooth"]:
            mid = broad_blur(light, max(.55, .002 * span))
            radius = max(2, round(.018 * span))
            smooth = cv2.ximgproc.guidedFilter(mid, mid, radius, 22.)
            light += np.clip(smooth - mid, -8., 8.) * params["body_smooth"] * .010
        if params["body_uniform"]:
            sigma = max(1., span * .020)
            support = broad_blur(weight, sigma)
            adjacent = broad_blur(lab[..., 1:] * weight[..., None], sigma)
            diff = adjacent / np.maximum(support[..., None], 1e-5) - lab[..., 1:]
            lab[..., 1:] += np.clip(diff, -8., 8.) * params["body_uniform"] * .008 * (support > .25)[..., None]
        if correction is not None:
            guard = ramp(light, 6., 28.) * (1. - ramp(light, 78., 99.))
            lab += guard[..., None] * correction
        centre = np.s_[top - start:bottom - start, :]
        delta = (cv2.cvtColor(lab[centre], cv2.COLOR_Lab2RGB)
                 - cv2.cvtColor(before[centre], cv2.COLOR_Lab2RGB))
        dest = output[top:bottom, left:right]
        np.clip(dest + delta * weight[centre][..., None], 0., 1., out=dest)
    return output
