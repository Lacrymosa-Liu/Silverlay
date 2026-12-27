"""Masks that constrain hair editing.

Layers stay separate on purpose: the source alpha, a person matte, semantic
hair/skin, the user's selection and the protected regions never stand in for
one another. This module provides the protected regions; a person matte may
only restrict an edit, never authorise one.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .portrait import _LEFT_BROW, _LEFT_EYE, _LIPS, _LOWER_NOSE, _OVAL, _RIGHT_BROW, _RIGHT_EYE


def _single_face(shape: tuple[int, int], face: Any) -> np.ndarray | None:
    """Protection for one face, or None when its geometry is not trustworthy."""
    height, width = shape
    try:
        points = np.asarray(face.get("landmarks", []), dtype=np.float32)
    except (AttributeError, TypeError, ValueError):
        return None
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] != 2 or not np.isfinite(points).all():
        return None
    if (points < -.05).any() or (points > 1.05).any():
        return None
    pixels = points * [max(1, width - 1), max(1, height - 1)]
    oval = pixels[_OVAL]
    face_width, face_height = float(np.ptp(oval[:, 0])), float(np.ptp(oval[:, 1]))
    if face_width < 12 or face_height < 12:
        return None
    # A plausible outline does not make plausible features: every part must have
    # area and sit inside the face, and the eyes must be apart.
    face_area = face_width * face_height
    left, right = oval[:, 0].min(), oval[:, 0].max()
    top, bottom = oval[:, 1].min(), oval[:, 1].max()
    centres = {}
    for name, indices, min_frac in (("le", _LEFT_EYE, 5e-4), ("re", _RIGHT_EYE, 5e-4),
                                    ("lb", _LEFT_BROW, 2e-4), ("rb", _RIGHT_BROW, 2e-4),
                                    ("lips", _LIPS, 5e-4), ("nose", _LOWER_NOSE, 1e-4)):
        part = pixels[indices]
        area = float(cv2.contourArea(cv2.convexHull(part.astype(np.float32))))
        cx, cy = part.mean(0)
        if area < face_area * min_frac or not (left <= cx <= right and top <= cy <= bottom):
            return None
        centres[name] = (cx, cy)
    if abs(centres["le"][0] - centres["re"][0]) < face_width * .15:
        return None
    mask = np.zeros((height, width), np.uint8)
    for indices, margin in ((_LEFT_EYE, .045), (_RIGHT_EYE, .045),   # lashes sit outside the lid line
                            (_LEFT_BROW, .02), (_RIGHT_BROW, .02),
                            (_LIPS, .015), (_LOWER_NOSE, .01)):
        radius = max(1, int(round(face_width * margin)))
        # Limit work to each actual feature. Dilating a full 50 MP frame
        # six times with a 300 px ellipse can take several minutes.
        hull = cv2.convexHull(np.rint(pixels[indices]).astype(np.int32))
        x,y,w,h = cv2.boundingRect(hull)
        x0,y0 = max(0,x-radius-2), max(0,y-radius-2)
        x1,y1 = min(width,x+w+radius+2), min(height,y+h+radius+2)
        if x1<=x0 or y1<=y0:
            return None
        target=mask[y0:y1,x0:x1]
        part=np.zeros_like(target)
        cv2.fillConvexPoly(part,hull-np.array([x0,y0],np.int32),255)
        if radius<=13:
            part=cv2.dilate(part,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
        else:
            # The half-pixel allowance conservatively contains the old
            # integer-rounded structuring element, including eyelash edges.
            distance=cv2.distanceTransform(255-part,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            part[distance<=radius+.501]=255
        np.maximum(target,part,out=target)
    if not mask.any():
        return None
    return mask


def face_protect_mask(shape: tuple[int, int], faces: Any) -> tuple[np.ndarray | None, str]:
    """Union of eye(+lash band)/brow/lip/nostril protection over all faces.

    ``faces`` is one face dict or a list of them, landmarks normalised to the
    source-oriented image. Returns ``(mask, status)``:
    - ``"ok"``: every face produced valid protection;
    - ``"partial"``: some faces had untrustworthy geometry (mask covers the rest);
    - ``"no_face"``: nothing to protect automatically;
    - ``"invalid"``: no face produced valid protection.
    Anything but ``"ok"`` means the user must be told that automatic protection
    is incomplete; a missing mask never means "safe".
    """
    height, width = int(shape[0]), int(shape[1])
    if height < 1 or width < 1:
        return None, "invalid"
    if faces is None:
        return None, "no_face"
    if isinstance(faces, dict):
        faces = [faces]
    try:
        faces = list(faces)
    except TypeError:
        return None, "invalid"
    if not faces:
        return None, "no_face"
    # A large group can have 16 remembered faces. Merge one at a time to
    # avoid retaining one full-resolution byte plane per face plus a stack.
    combined, count = None, 0
    for face in faces:
        mask = _single_face((height, width), face)
        if mask is not None:
            count += 1
            if combined is None:
                combined = mask
            else:
                np.maximum(combined, mask, out=combined)
            del mask
    if combined is None:
        return None, "invalid"
    return combined, "ok" if count == len(faces) else "partial"


MAX_REMEMBERED_FACES = 16


def _landmarks_only(face: Any) -> dict | None:
    try:
        landmarks = face.get("landmarks")
    except AttributeError:
        return None
    if not isinstance(landmarks, list):
        return None
    return {"landmarks": [[float(p[0]), float(p[1])] for p in landmarks]}


def remembered_faces(state: Any) -> list[dict]:
    """Faces whose features must stay protected for the stored hair strokes.

    The selected face can change after strokes are drawn; protection recorded
    with the strokes must not disappear with it. Include non-selected people
    even if a legacy recipe has no previously pinned protection record.
    """
    if not isinstance(state, dict):
        return []
    stored = (state.get("hair_protect") or {}).get("faces") or []
    result: list[dict] = []
    others = [item.get("face") for item in state.get("people", []) if isinstance(item, dict)]
    for face in [*stored, state.get("face"), *others]:
        clean = _landmarks_only(face) if face is not None else None
        if clean is not None and clean not in result:
            result.append(clean)
    return result


def remember_faces(state: dict, faces: Any, allow_unprotected: bool | None = None) -> dict:
    """Return the ``hair_protect`` record after adding ``faces`` to it."""
    current = state.get("hair_protect") or {}
    merged = remembered_faces({"hair_protect": current, "face": None})
    faces = [*list(faces or []), *(item["face"] for item in state.get("people", []))]
    # A legacy recipe may explicitly report multiple detections but save only
    # the active face. Preserve this evidence of incomplete coverage across
    # face switches; never infer a new face or a permission from that number.
    expected = int(current.get("expected_faces", 0))
    for face in [state.get("face"), *faces]:
        if isinstance(face, dict):
            expected = max(expected, int(face.get("face_count", 0)))
    for face in faces:
        clean = _landmarks_only(face)
        if clean is not None and clean not in merged:
            merged.append(clean)
    if len(merged) > MAX_REMEMBERED_FACES:
        raise ValueError(f"头发保护最多记录 {MAX_REMEMBERED_FACES} 张脸")
    allow = bool(current.get("allow_unprotected", False)) if allow_unprotected is None else bool(allow_unprotected)
    record = {"faces": merged, "allow_unprotected": allow}
    if expected > 1:
        record["expected_faces"] = expected
    return record


def hair_edit_guard(shape: tuple[int, int], state: Any) -> tuple[np.ndarray | None, str, bool]:
    """Render-time protection for hair cleanup/fill strokes.

    Returns ``(mask, status, allowed)``. Strokes may only be rendered when
    ``allowed``: either every remembered face gives trustworthy protection, or
    the user explicitly accepted incomplete protection (``allow_unprotected``).
    Otherwise the caller must skip the strokes and say so; it must never fall
    back to editing without protection.
    """
    faces = remembered_faces(state)
    mask, status = face_protect_mask(shape, faces or None)
    record = (state.get("hair_protect") or {}) if isinstance(state, dict) else {}
    current = (state.get("face") or {}) if isinstance(state, dict) else {}
    others = state.get("people", []) if isinstance(state, dict) else []
    expected = max(int(record.get("expected_faces", 0)), int(current.get("face_count", 0)),
                   *(int(item["face"].get("face_count", 0)) for item in others))
    if status == "ok" and len(faces) < expected:
        status = "partial"
    allow = bool(record.get("allow_unprotected"))
    return mask, status, status == "ok" or allow
