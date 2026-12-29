"""Keep face-local edits independent while retaining the old active-face API.

A portrait style can include global tone/colour. On the first real switch we
materialise it once, keeping the global part on the photo and the local part
with the outgoing face. Only reversible numbers, landmarks and skin brushes
follow a person. No biometric matching is performed, even within a session.
"""
from __future__ import annotations

from copy import deepcopy

from . import hair_specs
from .portrait_specs import EXTRA_RANGES

# Keep an explicit allow-list. New document/global keys must never enter another
# person's record just because they were added to the main recipe.
PERSON_KEYS = (
    "subject_treatment", "portrait_mode", "skin_algorithm_version", "skin_detail", "skin_smooth",
    "skin_brighten", "skin_uniform", "skin_redness", "skin_yellow", "skin_shine",
    "skin_blemish", "skin_wrinkles", "skin_tone", "body_skin_sync", "under_eye",
    "nasolabial", "eye_brighten", "eye_detail", "teeth_whiten", "lip_saturation",
    "lip_tint", "lip_brighten", "lip_hue", "lip_chroma", "lip_color", "blush",
    "brow_define", "face_width", "face_length", "jaw_width", "chin_length",
    "eye_size", "eye_spacing", "eye_tilt", "nose_width", "nose_length",
    "mouth_width", "lip_size", "forehead_height", "face_slim", *EXTRA_RANGES, *hair_specs.PERSON,
)
_PERSON_SET = frozenset(PERSON_KEYS)


def match_face(a: dict | None, b: dict | None) -> bool:
    """Spatial deduplication on a *single known source*, never across photos.

    Redetection at another proxy size can shift the box a little. Insist on
    strong overlap, similar centres and eye/nose alignment. Do not replace
    stored landmarks with a new estimate just because recognition ran again.
    """
    if not a or not b:
        return False
    if a is b or a == b:
        return True
    if not a.get("bbox") or not b.get("bbox"):
        return False
    ax, ay, aw, ah = a["bbox"]
    bx, by, bw, bh = b["bbox"]
    if min(aw, ah, bw, bh) <= 0:
        return False
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    if iw * ih < .60 * (aw * ah + bw * bh - iw * ih):
        return False
    if abs((ax + aw / 2) - (bx + bw / 2)) > .18 * min(aw, bw):
        return False
    if abs((ay + ah / 2) - (by + bh / 2)) > .18 * min(ah, bh):
        return False
    p, q = a.get("landmarks", []), b.get("landmarks", [])
    if min(len(p), len(q)) >= 468:
        errors = [max(abs(p[i][0] - q[i][0]) / min(aw, bw),
                      abs(p[i][1] - q[i][1]) / min(ah, bh)) for i in (1, 33, 263, 61, 291)]
        if sorted(errors)[2] > .16:
            return False
    return True


def validate_people(value: object) -> list[dict]:
    """Validate the non-active records only. Nested people are never accepted."""
    from .recipe import validate_params, validate_portrait_state
    if not isinstance(value, list) or len(value) > 4:
        raise ValueError("一张照片最多保留 5 位人物（含当前人物）")
    clean = []
    total = 0
    for record in value:
        if (not isinstance(record, dict) or not {"face", "params"} <= set(record)
                or set(record) - {"face", "params", "strokes"}):
            raise ValueError("人物记录仅可包含 face、params 和 strokes")
        patch = record["params"]
        if not isinstance(patch, dict) or set(patch) - _PERSON_SET:
            raise ValueError("人物记录只能包含该人物的局部修饰参数")
        normalized = validate_params(patch)
        state = validate_portrait_state({"face": record["face"], "strokes": record.get("strokes", [])})
        face = state["face"]
        if face is None or len(face["landmarks"]) != 478:
            raise ValueError("额外人物需要完整的 478 个人脸关键点")
        if any(match_face(face, item["face"]) for item in clean):
            raise ValueError("同一人物不能重复写入配方")
        total += sum(len(s["points"]) for s in state["strokes"])
        if total > 100000:
            raise ValueError("人物蒙版笔画总点数超过限制")
        clean.append({"face": face, "params": {k: normalized[k] for k in PERSON_KEYS if k in patch},
                      "strokes": state["strokes"]})
    return clean


def person_patch(params: dict) -> dict:
    """Sparse, effective, single-face values for an embedded person record."""
    from .recipe import default_params
    from .styles import materialize_portrait_style
    defaults = default_params()
    effective = materialize_portrait_style(params) if params.get("portrait_style", "none") != "none" else params
    return {k: effective[k] for k in PERSON_KEYS if k in effective and effective[k] != defaults[k]}


def _sort_key(entry: dict) -> tuple:
    return tuple(entry["face"]["bbox"])


def ordered_people(params: dict, state: dict) -> list[dict]:
    """Stable rendering order is independent of which person the user selects."""
    from .recipe import validate_params
    active = {"face": state.get("face"), "params": params, "strokes": state.get("strokes", [])}
    if not state.get("people"):
        return [active]
    if not active["face"]:
        raise ValueError("多人调整需要先选择当前人物")
    rows = [active]
    for row in state["people"]:
        if match_face(active["face"], row["face"]):
            raise ValueError("当前人物与其他人物记录重复")
        rows.append({**row, "params": validate_params(row["params"])})
    return sorted(rows, key=_sort_key)


def select_person(params: dict, state: dict, face: dict) -> tuple[dict, dict]:
    """Switch between detected people atomically, without touching global edits.

    Passing a face from another source is never valid. Callers must pick from
    the current photo's detections or from this photo's validated saved records.
    Hair protection pinning stays with the caller, which knows all detections.
    """
    from .recipe import default_params, validate_params, validate_portrait_state
    from .styles import materialize_portrait_style
    current = validate_portrait_state(state)
    values = validate_params(params)
    target = validate_portrait_state({"face": face})["face"]
    if target is None or len(target["landmarks"]) != 478:
        raise ValueError("请先定位需要调整的人物")
    previous = current["face"]
    if match_face(previous, target):
        return values, current
    if previous is None:
        current["face"] = target
        return values, current
    if values["portrait_style"] != "none":
        values = materialize_portrait_style(values)
    old = {"face": previous, "params": person_patch(values), "strokes": current["strokes"]}
    others = list(current.get("people", []))
    incoming = next((r for r in others if match_face(r["face"], target)), None)
    if incoming is not None:
        others.remove(incoming)
    else:
        incoming = {"face": target, "params": {}, "strokes": []}
    if any(match_face(r["face"], previous) for r in others):
        raise ValueError("该人物已存在重复记录，请重新打开配方")
    others.append(old)
    current.update(face=deepcopy(incoming["face"]), strokes=deepcopy(incoming["strokes"]),
                   head=None, people=sorted(others, key=_sort_key))
    defaults = default_params()
    for key in PERSON_KEYS:
        values[key] = incoming["params"].get(key, defaults[key])
    return validate_params(values), validate_portrait_state(current)


def photo_faces(state: dict, detections: list[dict]) -> list[dict]:
    """Merge fresh detections with persisted positions, retaining saved geometry."""
    saved = [f for f in (state.get("face"), *(row["face"] for row in state.get("people", []))) if f]
    result = []
    for face in detections:
        found = next((entry for entry in saved if match_face(face, entry)), face)
        if not any(match_face(other, found) for other in result):
            result.append(found)
    for face in saved:
        if not any(match_face(face, entry) for entry in result):
            result.append(face)
    return result


def with_neighbours(state, faces):
    """Retain protection geometry for other sitters without giving them edits."""
    if not state.get("face"):
        return state
    others=list(state.get("people",()))
    for face in photo_faces(state,faces):
        if len(others)>=4 or match_face(state["face"],face):
            continue
        if len(face.get("landmarks",[]))==478 and not any(match_face(r["face"],face) for r in others):
            others.append({"face":deepcopy(face),"strokes":[],"params":{}})
    return {**state,"people":others} if len(others)>len(state.get("people",())) else state
