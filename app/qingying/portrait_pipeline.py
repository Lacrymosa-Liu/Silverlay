"""Face-local stages only. Global colour, geometry and export run once."""
from __future__ import annotations

import cv2
import numpy as np

from .body_retouch import apply_body, body_mask, wants_body
from .geometry import ALL_FACE_KEYS
from .people import ordered_people
from .portrait import apply_skin, make_skin_mask
from .portrait_features import apply_features, FEATURE_KEYS, FACE_KEYS
from .portrait_specs import EXTRA_FACE, EXTRA_FEATURES, EXTRA_SKIN, PRECISION_FEATURES, MAKEUP_FEATURES
from .eye_makeup import apply_makeup
from .skin_guard import protected_masks
from .skin_tone import apply_skin_tone
from .portrait_precision import has_lab_effect


_TARGETED = ("skin_red_spots", "skin_dark_spots")
_GUARDS = ("skin_guard", "freckle_guard", "mark_guard")
_DETAIL = tuple(k for k in (*EXTRA_SKIN, *EXTRA_FEATURES) if k not in (*_TARGETED, *_GUARDS, *MAKEUP_FEATURES))
_LOCAL = ("skin_smooth", "skin_brighten", "skin_tone", *FEATURE_KEYS, *EXTRA_SKIN, *EXTRA_FACE)


_BASE_EFFECTS = tuple(k for k in _LOCAL if k not in MAKEUP_FEATURES and k!="mark_guard")


def precise_mask(params):
    """Shared cache discriminator for the studio and legacy nose support."""
    return any(params.get(k) for k in (*EXTRA_SKIN, *PRECISION_FEATURES) if k!="mark_guard")


def mask_for(shape, face, strokes, params):
    modern = precise_mask(params)
    return make_skin_mask(shape,face,strokes,bounded=modern,precise=modern)


def validate_selection(params, state, mask):
    face = state["face"]
    if face is None:
        from .hair_specs import active
        if active(params):
            raise ValueError("请先定位人物，再使用逐人头发调整")
    if face is None and wants_body(params):
        raise ValueError("身体皮肤同步需要先识别并选择人脸")
    if face is None and any(params.get(k) for k in (*FACE_KEYS, *ALL_FACE_KEYS, *EXTRA_FACE)):
        raise ValueError("请先识别并选择人脸，再使用五官或面部形态调整")
    if face is None and not state["strokes"] and mask is None and any(params.get(k) for k in _LOCAL):
        raise ValueError("请先识别人脸或绘制皮肤蒙版，再使用人像调整")


def grade_skin(shape, params, state, mask):
    """Include all editable face regions, independent of the selected person."""
    if not params["skin_protect"]:
        return mask
    combined = mask
    for person in ordered_people(params, state):
        if person["face"] is state["face"] and mask is not None:
            continue
        if not person["face"] and not person["strokes"]:
            continue
        extra = mask_for(shape, person["face"], person["strokes"], person["params"])
        combined = extra if combined is None else np.maximum(combined, extra)
    return combined


def _person(doc, rgb, params, face, strokes, others, raw_mask, checkpoint):
    makeup = any(params.get(k) for k in MAKEUP_FEATURES)
    if not any(params.get(k) for k in _BASE_EFFECTS):
        return apply_makeup(doc,rgb,face,params,checkpoint) if makeup else rgb
    precise = precise_mask(params)
    native_texture=params.get("skin_texture",0.) if params.get("skin_algorithm_version",2)==3 and precise else 0.
    native_source=rgb if native_texture else None
    if native_texture:
        # The old low-resolution frequency pass must not duplicate native
        # detail at large export resolutions.
        params={**params,"skin_texture":0.}
    if raw_mask is None:
        raw_mask = mask_for(rgb.shape[:2], face, strokes, params)
    marks=()
    if params.get("mark_guard") and face and any(params.get(k) for k in
            ("skin_blemish","skin_smooth","skin_dark_spots","skin_red_spots","skin_even","skin_uniform")):
        from . import beauty_marks
        marks=beauty_marks.references(doc,face,rgb,raw_mask)
        checkpoint()
    support = None
    if (face and not strokes and params["skin_algorithm_version"] == 3 and
            params["skin_guard"] >= 95. and len(getattr(doc, "source_hash", "") or "") == 64):
        from . import face_partition
        try:
            support = face_partition.source_support(doc, face, others)
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
            pass
    before = rgb if support is not None else None
    tone, texture = protected_masks(doc, params, face, raw_mask, protect_hair=not bool(strokes),
                                    others=others, support=support)
    checkpoint()
    if precise:
        from .portrait_scale import bounded_edit, skin_layers
        if params["skin_blemish"] or any(params[k] for k in _TARGETED):
            rgb = bounded_edit(rgb, face, tone, texture, params, checkpoint, repair=True)
            params = {**params, "skin_blemish": 0.}
            checkpoint()
    elif params["skin_algorithm_version"] == 3 and params["skin_blemish"]:
        rgb = apply_features(rgb, texture, face, {"skin_algorithm_version": 3,
                                                 "skin_blemish": params["skin_blemish"]})
        params = {**params, "skin_blemish": 0.}
        checkpoint()
    if params["skin_smooth"] or params["skin_brighten"]:
        if precise and params["skin_algorithm_version"] == 3:
            rgb = skin_layers(rgb, tone, texture, face, params, checkpoint)
        else:
            separate = texture is not tone and params["skin_brighten"]
            if params["skin_smooth"] or not separate:
                rgb = apply_skin(rgb, texture, params["skin_smooth"], 0. if separate else params["skin_brighten"],
                                 detail=params["skin_detail"], version=params["skin_algorithm_version"])
            if separate:
                rgb = apply_skin(rgb, tone, 0., params["skin_brighten"], detail=params["skin_detail"],
                                 version=params["skin_algorithm_version"])
        checkpoint()
    if any(params[k] for k in (*FEATURE_KEYS, *_DETAIL)):
        if precise:
            rgb = bounded_edit(rgb, face, tone, texture, params, checkpoint)
        else:
            rgb = apply_features(rgb, tone, face, params)
        checkpoint()
    if params["skin_tone"] and not has_lab_effect(params):
        rgb = apply_skin_tone(rgb, tone, params["skin_tone"])
        checkpoint()
    if makeup:
        rgb = apply_makeup(doc,rgb,face,params,checkpoint)
        checkpoint()
    if support is not None:
        rgb = face_partition.restrict_features(before, rgb, support, checkpoint)
        del before, support
    if wants_body(params):
        body = body_mask(doc, face, np.maximum(raw_mask,tone), strokes, others)
        checkpoint()
        rgb = apply_body(doc, rgb, face, params, tone, body, checkpoint)
    if native_texture:
        from .portrait_scale import native_skin_texture
        rgb=native_skin_texture(native_source,rgb,texture,face,native_texture,checkpoint)
    if marks:
        # Do this after measuring face-to-neck colour. A local protection
        # must not change a body correction even by a rounding level.
        rgb=beauty_marks.restore(rgb,raw_mask,marks,params["mark_guard"])
        checkpoint()
    return rgb


def apply_portrait(doc, rgb, params, state, mask, checkpoint):
    people = ordered_people(params, state)
    for person in people:
        face = person["face"]
        others = [row["face"] for row in people if row is not person]
        rgb = _person(doc, rgb, person["params"], face, person["strokes"], others,
                      mask if face is state["face"] else None, checkpoint)
        checkpoint()
    return rgb
