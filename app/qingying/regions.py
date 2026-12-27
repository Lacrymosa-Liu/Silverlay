"""Subject / background / skin regions for region-aware colour grading.

Uses the bundled MediaPipe Selfie Multiclass model (same as body_skin): every
person in the frame counts as "subject". Masks are computed once per source
photo on the unedited image at a fixed working size, then resized, so preview
and export agree. Nothing is uploaded; no new model is needed.

Weights:
  person(x)  — soft 0..1 "this pixel belongs to a person" (hair, skin, clothes)
  skin(x)    — soft 0..1 face + body skin of any person
"""
from __future__ import annotations

from collections import OrderedDict
import threading

import cv2
import numpy as np

from . import body_skin as _bs

WORK_EDGE = 1024
_cache: "OrderedDict[str, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_lock = threading.RLock()
SCOPES = ("all", "background", "subject")


def _refine(weight: np.ndarray, guide: np.ndarray, radius: int) -> np.ndarray:
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        weight = cv2.ximgproc.guidedFilter(guide, weight.astype(np.float32), radius, 1e-3)
    return np.clip(weight, 0, 1).astype(np.float32)


def normalized_regions(display_rgb: np.ndarray, *, source_id: str = "") -> tuple[np.ndarray, np.ndarray]:
    """(person, skin) at WORK_EDGE scale for the unedited display image."""
    h, w = display_rgb.shape[:2]
    key = f"{source_id}|{w}x{h}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    scale = min(1.0, WORK_EDGE / max(h, w))
    small = display_rgb if scale == 1 else cv2.resize(
        display_rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    small = np.clip(small, 0, 1).astype(np.float32)
    u8 = np.rint(small * 255).astype(np.uint8)
    conf = _bs._segment(u8)
    guide = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    r = max(2, round(0.006 * max(small.shape[:2])))
    person = _refine(1.0 - conf[..., _bs.BACKGROUND], guide, r)
    skin = _refine(np.clip((np.maximum(conf[..., _bs.FACE_SKIN], conf[..., _bs.BODY_SKIN]) - .3) / .45, 0, 1), guide, r)
    person.flags.writeable = False
    skin.flags.writeable = False
    with _lock:
        _cache[key] = (person, skin)
        while len(_cache) > 6:
            _cache.popitem(last=False)
    return person, skin


def regions(display_rgb: np.ndarray, shape: tuple[int, int], *, source_id: str = "") -> tuple[np.ndarray, np.ndarray]:
    person, skin = normalized_regions(display_rgb, source_id=source_id)
    h, w = int(shape[0]), int(shape[1])
    if person.shape != (h, w):
        person = cv2.resize(person, (w, h), interpolation=cv2.INTER_LINEAR)
        skin = cv2.resize(skin, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(person, 0, 1), np.clip(skin, 0, 1)


def document_regions(doc, *, need_skin: bool = True):
    """Reuse semantic inference across light, clothing, portrait and hair.

    The guidance image has stable dimensions for all ordinary proxies. Keep
    full-size RGB transfer and a redundant skin plane out of background edits.
    """
    from .segmentation import _semantic
    stack,guide=_semantic(doc)
    radius=max(2,round(.006*max(guide.shape)))
    person=_refine(1.-stack[...,0].astype(np.float32)/255.,guide,radius)
    skin=None
    if need_skin:
        union=np.maximum(stack[...,2],stack[...,3]).astype(np.float32)/255.
        skin=_refine(np.clip((union-.3)/.45,0.,1.),guide,radius)
    size=(doc.width,doc.height)
    if person.shape[::-1]!=size:
        person=cv2.resize(person,size,interpolation=cv2.INTER_LINEAR)
        if skin is not None:
            skin=cv2.resize(skin,size,interpolation=cv2.INTER_LINEAR)
    return person,skin


def grade_weight(scope: str, skin_protect: float, person: np.ndarray, skin: np.ndarray,
                 face_mask: np.ndarray | None = None) -> np.ndarray:
    """How much of the colour grade each pixel receives (0..1)."""
    if scope not in SCOPES:
        raise ValueError("调色作用范围无效")
    if scope == "all":
        weight = np.ones_like(person)
    elif scope == "background":
        weight = 1.0 - person
    else:
        weight = person.copy()
    if skin_protect:
        skin_all = skin if face_mask is None else np.maximum(skin, np.clip(face_mask, 0, 1))
        weight = weight * (1.0 - float(skin_protect) / 100.0 * skin_all)
    return np.clip(weight, 0, 1).astype(np.float32)


def blend(base: np.ndarray, graded: np.ndarray, weight: np.ndarray, *, linear_base=False) -> np.ndarray:
    """Exact endpoints without two additional full-frame RGB temporaries."""
    from .engine import linear_to_srgb
    out=graded.copy()
    for start in range(0,len(graded),256):
        stripe=slice(start,start+256)
        w=weight[stripe,...,None]
        if w.min(initial=1.)>=1.:
            continue
        original=linear_to_srgb(base[stripe]) if linear_base else base[stripe]
        block=out[stripe]
        np.copyto(block,original+(block-original)*w,where=w<1.)
    return out


def apply_background(rgb_display: np.ndarray, person: np.ndarray, p: dict, checkpoint=None) -> np.ndarray:
    if not any(p.get(k) for k in ("bg_exposure","bg_contrast","bg_temperature","bg_saturation")):
        return rgb_display
    from . import pixels
    fast=pixels.background(rgb_display,person,p,checkpoint)
    if fast is not None:
        return fast
    out=rgb_display.copy()
    for start in range(0,len(out),256):
        if checkpoint is not None:
            checkpoint()
        stripe=slice(start,start+256)
        if person[stripe].min(initial=1.)<1.:
            out[stripe]=_background_stripe(rgb_display[stripe],person[stripe],p)
    return out


def _background_stripe(rgb_display: np.ndarray, person: np.ndarray, p: dict) -> np.ndarray:
    """Background-only exposure / contrast / temperature / saturation."""
    ev, con, temp, sat = (float(p.get(k, 0.0)) for k in ("bg_exposure", "bg_contrast", "bg_temperature", "bg_saturation"))
    if not (ev or con or temp or sat):
        return rgb_display
    from .engine import linear_to_srgb, srgb_to_linear
    x = np.clip(rgb_display, 0, 1).astype(np.float32)
    if ev or temp:
        lin = srgb_to_linear(x)
        if ev:
            lin = lin * np.float32(2.0 ** ev)
        if temp:
            t = temp / 100.0
            gains = np.exp(np.array([t * .30, 0.0, -t * .30], np.float32))
            gains /= float(gains @ np.array([.2126, .7152, .0722], np.float32))
            lin = lin * gains
        x = np.clip(linear_to_srgb(lin), 0, 1)
    if con:
        k = 1.0 + con / 100.0
        x = np.clip((x - .5) * k + .5, 0, 1)
    if sat:
        luma=np.array([.2126,.7152,.0722],np.float32)
        matrix=(1.+sat*.01)*np.eye(3,dtype=np.float32)-(sat*.01)*luma[None,:]
        x=cv2.transform(x,matrix)
        np.clip(x,0.,1.,out=x)
    # Avoid keeping a second copy of the result for the background.
    return rgb_display+(x-rgb_display)*(1.-person)[...,None]
