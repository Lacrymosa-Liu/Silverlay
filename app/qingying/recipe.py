"""Versioned, strictly validated edit recipes. No image pixels are serialized."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from . import hair_specs
from .studio_light import RANGES as SCENE_RANGES, GROUPS as STUDIO_GROUPS
from .portrait_specs import EXTRA_RANGES, EXTRA_LABELS, SIDE_PAIRS
from .grading import CHANNELS, RANGES as GRADE_RANGES

DETAIL_RANGES = {k:(0.,100.) for k in ("denoise_luma","denoise_chroma","sharp_mask","highlight_rolloff")}
DETAIL_RANGES.update(clarity=(-100.,100.), dehaze=(-100.,100.))
OPTICS_RANGES = {k:(0.,100.) for k in ("lens_distortion","lens_tca","lens_vignette")}
HAIR_RANGES = {"hair_gloss":(0.,100.),"hair_smooth":(0.,100.),"hair_tone":(-100.,100.),
               "hair_uniform":(0.,100.),"hair_silver":(0.,100.),"hair_detail":(-100.,100.),
               "hair_depth":(-100.,100.),"hair_chroma":(-100.,100.)}
STUDIO_RANGES = {**SCENE_RANGES,**EXTRA_RANGES,**DETAIL_RANGES,**OPTICS_RANGES,**GRADE_RANGES,**HAIR_RANGES,**hair_specs.RANGES}
HSL_NAMES = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
PORTRAIT_SKIN_PARAMS = ("skin_uniform", "skin_redness", "skin_yellow", "skin_shine", "skin_blemish", "skin_wrinkles")
PORTRAIT_FACE_PARAMS = ("under_eye", "nasolabial", "eye_brighten", "eye_detail", "teeth_whiten", "lip_saturation", "lip_tint", "lip_brighten", "blush", "brow_define")
# Signed skin colour controls; separate from PORTRAIT_SKIN_PARAMS (0..100 strengths).
SKIN_TONE_PARAMS = ("skin_tone",)
# Background-only adjustments (subject segmentation); exposure in EV, others -100..100.
BACKGROUND_PARAMS = ("bg_exposure", "bg_contrast", "bg_temperature", "bg_saturation")
GEOMETRY_SIGNED_PARAMS = ("face_width", "face_length", "jaw_width", "chin_length", "eye_size", "eye_spacing", "eye_tilt", "nose_width", "nose_length", "mouth_width", "lip_size", "forehead_height")
GEOMETRY_PARAMS = (*GEOMETRY_SIGNED_PARAMS, "face_slim")
_RANGES = {
    **STUDIO_RANGES,
    "head_size": (0.0, 0.0),  # Legacy field only; the unready operator is disabled.
    "exposure": (-3.0, 3.0),
    **{k: (-100.0, 100.0) for k in (
        "temperature", "tint", "contrast", "highlights", "shadows", "whites",
        "blacks", "saturation", "vibrance", "texture", *SKIN_TONE_PARAMS)},
    **{k: (0.0, 100.0) for k in (
        "sharpness", "skin_smooth", "skin_detail", "skin_brighten", "vignette", "lut_amount")},
    **{k: (0.0, 100.0) for k in (*PORTRAIT_SKIN_PARAMS, *PORTRAIT_FACE_PARAMS, "face_slim")},
    **{k: (-100.0, 100.0) for k in GEOMETRY_SIGNED_PARAMS},
    "portrait_style_amount": (0.0, 100.0), "filter_amount": (0.0, 100.0),
    "film_amount": (0.0, 100.0), "film_grain": (0.0, 100.0), "film_halation": (0.0, 100.0),
    "film_format_mm": (3.0, 300.0), "film_exposure": (-4.0, 4.0),
    "hairline_shift": (-100.0, 100.0), "hair_cleanup_amount": (0.0, 100.0), "hair_fill_amount": (0.0, 100.0),
    "bg_exposure": (-2.0, 2.0), "bg_contrast": (-100.0, 100.0), "bg_temperature": (-100.0, 100.0),
    "bg_saturation": (-100.0, 100.0), "skin_protect": (0.0, 100.0),
    "film_print_warmth": (-100.0, 100.0), "film_print_tint": (-100.0, 100.0), "film_contrast": (-100.0, 100.0),
    "film_leak": (0.0, 100.0), "film_leak_seed": (0.0, 99.0),
    # Custom lipstick colour as a Lab hue angle (degrees) and chroma.
    "lip_hue": (0.0, 360.0), "lip_chroma": (0.0, 50.0),
}
MAX_RECIPE_BYTES = 8 * 1024 * 1024


def default_params() -> dict[str, Any]:
    return {
        **{key: 0.0 for key in _RANGES},
        **{k:[[0.0, 0.0], [1.0, 1.0]] for k in ("curve",*CHANNELS)},
        "hsl": {name: {"h": 0.0, "s": 0.0, "l": 0.0} for name in HSL_NAMES},
        "lut_path": "", "raw_kelvin": 0, "hair_dye": "none",
        "portrait_style": "none", "filter_style": "none",
        "subject_treatment": "auto", "portrait_mode": "neutral", "lip_color": "nude", "lip_hue": 32.0, "lip_chroma": 19.0,
        "portrait_style_version": 2, "skin_algorithm_version": 2, "skin_detail": 60.0,
        "body_skin_sync": False, "grade_scope": "all",
        "film_auto_paper": True, "film_auto_exposure": False, "film_border": "none", "film_date": False,
        "film_enabled": False, "film_stock": "kodak_portra_400", "film_paper": "kodak_portra_endura",
        "film_amount": 100.0, "film_grain": 20.0, "film_halation": 25.0, "film_format_mm": 36.0,
        "hair_cleanup_amount": 100.0, "hair_fill_amount": 100.0,
    }


def _number(value: Any, lo: float, hi: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} 必须为数字")
    value = float(value)
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{field} 必须在 {lo:g}～{hi:g} 范围内")
    return value


def _keys(value: Any, allowed: set[str], field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} 必须是对象")
    if unknown := set(value) - allowed:
        raise ValueError(f"{field} 含不支持的字段：{', '.join(map(str, sorted(unknown, key=str)))}")
    return value


def _point(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} 必须为 [x,y]")
    return [_number(value[0], 0, 1, field), _number(value[1], 0, 1, field)]


def validate_params(params: dict) -> dict[str, Any]:
    """Return a complete normalized copy; reject unknown keys and invalid values."""
    result = default_params()
    _keys(params, set(result), "params")
    for key, value in params.items():
        if key == "raw_kelvin":
            target = _number(value, 0, 12000, key)
            if target and (target < 2000 or not target.is_integer()):
                raise ValueError("raw_kelvin 需为 0 或 2000 至 12000 的整数")
            result[key] = int(target)
        elif key in _RANGES:
            result[key] = _number(value, *_RANGES[key], key)
        elif key in ("portrait_style_version", "skin_algorithm_version"):
            if type(value) is not int or value not in ((1, 2, 3) if key == "skin_algorithm_version" else (1, 2)):
                raise ValueError(f"{key} 不支持该版本")
            result[key] = value
        elif key in ("film_enabled", "body_skin_sync", "film_auto_paper", "film_auto_exposure", "film_date"):
            if type(value) is not bool:
                raise ValueError(f"{key} 必须为布尔值")
            result[key] = value
        elif key in ("film_stock", "film_paper"):
            if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", value):
                raise ValueError(f"{key} 必须是有效的胶片/相纸 ID")
            result[key] = value
        elif key == "film_border":
            if value not in ("none", "white", "black", "135"):
                raise ValueError("film_border 必须是 none、white、black 或 135")
            result[key] = value
        elif key == "grade_scope":
            if value not in ("all", "background", "subject"):
                raise ValueError("grade_scope 必须是 all、background 或 subject")
            result[key] = value
        elif key == "hair_dye":
            if not isinstance(value,str) or value not in ("none",*hair_specs.SWATCHES):
                raise ValueError("不支持的染发色彩")
            result[key] = value
        elif key == "subject_treatment":
            from .treatments import get
            get(value)
            result[key] = value
        elif key in ("portrait_style", "filter_style", "portrait_mode", "lip_color"):
            from .styles import PORTRAIT_STYLES, FILTER_STYLES
            choices = {"portrait_style": PORTRAIT_STYLES, "filter_style": FILTER_STYLES,
                       "portrait_mode": ("neutral", "female", "male"),
                       "lip_color": ("auto", "original", "nude", "rose", "peach", "brick", "berry", "milktea", "coral", "pumpkin", "tomato", "classic_red", "sakura", "wine", "custom")}[key]
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{key} 的选项无效")
            result[key] = value
        elif key == "lut_path":
            if not isinstance(value, str) or len(value) > 32768 or "\x00" in value:
                raise ValueError("lut_path 必须是有效路径字符串")
            result[key] = value
        elif key in ("curve",*CHANNELS):
            if not isinstance(value, (list, tuple)) or not 2 <= len(value) <= 32:
                raise ValueError("曲线需要 2～32 个控制点")
            points = [_point(p, "curve") for p in value]
            if points[0][0] != 0 or points[-1][0] != 1:
                raise ValueError("曲线首尾横坐标必须为 0 和 1")
            if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
                raise ValueError("曲线控制点横坐标必须严格递增")
            result[key] = points
        elif key == "hsl":
            _keys(value, set(HSL_NAMES), "hsl")
            for name, adjustments in value.items():
                _keys(adjustments, {"h", "s", "l"}, f"hsl.{name}")
                for component, amount in adjustments.items():
                    result["hsl"][name][component] = _number(amount, -100, 100, f"hsl.{name}.{component}")
    return result


def parameter_schema() -> dict:
    """JSON Schema for partial parameter updates by UI or a local MCP client."""
    from .styles import get_style_schema
    defaults = default_params()
    properties = {key: {"type": "number", "minimum": bounds[0], "maximum": bounds[1], "default": defaults[key]}
                  for key, bounds in _RANGES.items()}
    point = {"type": "array", "minItems": 2, "maxItems": 2,
             "items": {"type": "number", "minimum": 0, "maximum": 1}}
    hsl_channel = {"type": "object", "additionalProperties": False,
                   "properties": {key: {"type": "number", "minimum": -100, "maximum": 100, "default": 0} for key in ("h", "s", "l")}}
    from .treatments import APPROACHES
    properties["subject_treatment"] = {
        "type":"string","default":"auto","enum":list(APPROACHES),
        "description":"摄影师为当前人物指定的处理方式。逐人保存，用于下次智能精修时调整方案。修改该字段本身不会重绘。",
    }
    properties["raw_kelvin"] = {
        "type":"integer","default":0,"oneOf":[{"const":0},{"minimum":2000,"maximum":12000}],
        "description":"RAW 指定色温（K），0 使用拍摄白平衡。非零值要求 source.metadata.raw_wb_matrix，按目标原片重显影。temperature 与 tint 仍为相对微调。",
    }
    properties.update({"lut_path": {"type": "string", "default": ""},
                       "curve": {"type": "array", "minItems": 2, "maxItems": 32, "items": point,
                                 "description": "x 从 0 到 1 严格递增；至少包含首尾两个控制点"},
                       "hsl": {"type": "object", "additionalProperties": False,
                               "properties": {name: hsl_channel for name in HSL_NAMES}},
                       "film_enabled": {"type": "boolean", "default": False},
                       "body_skin_sync": {"type": "boolean", "default": False,
                                          "description": "让脖子、耳朵、手臂等身体皮肤跟随脸部的皮肤提亮与肤色冷暖（不含磨皮、去瑕）。需要已识别人脸；使用本地语义分割，仅作用于该人脸所属的人物。"},
                       "film_stock": {"type": "string", "default": defaults["film_stock"], "description": "使用 list_film_profiles 返回的 film ID"},
                       "film_paper": {"type": "string", "default": defaults["film_paper"], "description": "使用 list_film_profiles 返回的 paper ID"}})
    for key in CHANNELS:
        properties[key] = dict(properties["curve"], default=defaults[key])
    for key, title in (("lens_distortion","畸变校正"), ("lens_tca","横向色差校正"),
                       ("lens_vignette","镜头暗角补偿")):
        properties[key]["description"] = (
            title + "，仅适用于有对应校准的 RAF 和 CR3 原片。先检查 source.optics 中该项是否可用。"
        )
    for section,rows in STUDIO_GROUPS.items():
        for key,title in rows.items():
            properties[key]["description"]=section+" · "+title
    for key,label in EXTRA_LABELS.items():
        properties[key]["description"] = label
    for key,pair in SIDE_PAIRS.items():
        for trim in pair:
            properties[trim]["description"] += f"。相对 {key} 的画面侧微调，合计后限制在主值范围。"
    properties.update(get_style_schema()["properties"])
    properties["skin_algorithm_version"] = {"type": "integer", "enum": [1, 2, 3], "default": 2,
        "description": "肤质处理版本；1用于重放旧配方，2为分层磨皮与去油光，3为结构保护。"}
    properties["skin_detail"]["description"] = "磨皮时保留细纹理的程度；越高保留越多，仅新版磨皮生效。"
    properties["hair_dye"] = {"type":"string","enum":["none",*hair_specs.SWATCHES],"default":"none"}
    for key,text in hair_specs.HELP.items():
        properties[key]["description"] = "当前人物 · " + text
    properties["hairline_shift"]["description"] = "沿用户描出的发际线局部移动；正数降低发际线，负数提高。需要 portrait_state.hairline，不生成新头发。"
    properties["hair_cleanup_amount"]["description"] = "全部去碎发笔画的整体力度；需要 portrait_state.hair_cleanup。0 保留原图。"
    properties["hair_fill_amount"]["description"] = "发缝真实发丝取样填充的整体力度，需要 portrait_state.hair_fill；0 保留原图。"
    properties["skin_tone"]["description"] = "肤色冷暖：正数偏暖（蜜桃/暖黄），负数偏冷（粉/冷白）。只做相对偏移，保留亮度、纹理与原有肤色差异；0 为原图。"
    properties["grade_scope"] = {"type": "string", "enum": ["all", "background", "subject"], "default": "all",
        "description": "调色（色彩、曲线、HSL、胶片、LUT、滤镜）的作用范围：全图 / 只背景 / 只人物。按本地人物分割，所有人都算人物。"}
    properties["skin_protect"]["description"] = "保护肤色：调色与胶片对脸和身体皮肤的作用按比例减弱；0 为不保护。"
    for key, text in (("bg_exposure", "背景曝光（EV）"), ("bg_contrast", "背景对比度"), ("bg_temperature", "背景色温"), ("bg_saturation", "背景饱和度")):
        properties[key]["description"] = text + "，只作用于人物以外的区域。"
    for key, text in (("film_auto_paper", "自动使用胶卷原配的相纸/拷贝片（推荐）；关闭后用 film_paper。"),
                      ("film_auto_exposure", "冲印中心加权测光，叠加胶片曝光补偿，默认关闭。"),
                      ("film_date", "右下角日期戳，取拍摄日期，缺失时取文件时间。")):
        properties[key] = {"type": "boolean", "default": key == "film_auto_paper", "description": text}
    properties["film_border"] = {"type": "string", "enum": ["none", "white", "black", "135"], "default": "none",
                                 "description": "胶片边框：白边 / 黑边 / 135 齿孔边，画在画面内，不改变照片尺寸。"}
    properties["film_print_warmth"]["description"] = "冲印冷暖（类似放大机滤光），只在胶片开启时生效。"
    properties["film_print_tint"]["description"] = "冲印绿 ← → 品红，只在胶片开启时生效。"
    properties["film_contrast"]["description"] = "输出反差，只在胶片开启时生效。"
    properties["film_leak"]["description"] = "漏光强度；film_leak_seed 换一种漏光形状。"
    properties["lip_hue"]["description"] = "自定义唇色的色相（Lab 色相角，度）：约 0 莓果/玫红，20 玫瑰，35 豆沙/杏，42 珊瑚，60 偏橘。仅 lip_color=custom 时使用。"
    properties["lip_chroma"]["description"] = "自定义唇色的浓度（Lab 色度）；越大越鲜艳。仅 lip_color=custom 时使用。"
    properties["lip_brighten"]["description"] = "唇部提亮：按唇部蒙版提升明度，保留高光与唇纹；0 为原图。"
    properties["head_size"]["description"] = "旧版兼容字段，仅接受0。本版不提供整体小头。"
    return {"type": "object", "additionalProperties": False, "properties": properties}


def validate_portrait_state(value: Any) -> dict:
    if value is None:
        return {"face": None, "head": None, "strokes": [], "spots": [], "local_strokes": [], "liquify": [], "liquify_protect": [], "hairline": None, "hair_cleanup": [], "hair_fill": []}
    _keys(value, {"face", "head", "strokes", "spots", "local_strokes", "liquify", "liquify_protect", "hairline", "hair_cleanup", "hair_fill", "hair_protect", "hair_restore", "people", "frame", "masks"}, "portrait_state")
    result = {"face": None, "head": None, "strokes": [], "spots": [], "local_strokes": [], "liquify": [], "liquify_protect": [], "hairline": None, "hair_cleanup": [], "hair_fill": []}
    head=value.get("head")
    if head is not None:
        _keys(head,{"contour","anchor","neck_end"},"head")
        contour=head.get("contour")
        if not isinstance(contour,list) or not 3<=len(contour)<=512:raise ValueError("完整头部轮廓需要3～512个点")
        result["head"]={"contour":[_point(p,"head.contour") for p in contour],"anchor":_point(head.get("anchor"),"head.anchor"),"neck_end":_point(head.get("neck_end"),"head.neck_end")}
    face = value.get("face")
    if face is not None:
        _keys(face, {"landmarks", "bbox", "face_count"}, "face")
        landmarks = face.get("landmarks")
        if not isinstance(landmarks, list) or not 3 <= len(landmarks) <= 1000:
            raise ValueError("人脸关键点数量不正确")
        bbox = face.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("人脸范围必须为 [x,y,w,h]")
        bbox = [_number(x, 0, 1, "face.bbox") for x in bbox]
        if bbox[2] <= 0 or bbox[3] <= 0 or bbox[0] + bbox[2] > 1.00001 or bbox[1] + bbox[3] > 1.00001:
            raise ValueError("人脸范围超出照片")
        count = face.get("face_count", 1)
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100:
            raise ValueError("face_count 必须是 1～100 的整数")
        result["face"] = {"landmarks": [_point(p, "face.landmarks") for p in landmarks], "bbox": bbox, "face_count": count}
    strokes = value.get("strokes", [])
    if not isinstance(strokes, list) or len(strokes) > 2000:
        raise ValueError("蒙版笔画数量超过限制")
    total_points = 0
    if "people" in value:
        from .people import validate_people, match_face
        others = validate_people(value["people"])
        if others:
            if not result["face"] or any(match_face(result["face"], item["face"]) for item in others):
                raise ValueError("当前人物未选择或已包含在其他人物记录中")
            result["people"] = others
            total_points += sum(len(s["points"]) for row in others for s in row["strokes"])
    if value.get("frame") is not None:
        from .framing import validate_frame, default_frame
        frame = validate_frame(value["frame"])
        if frame != default_frame():
            result["frame"] = frame
    if "masks" in value:
        from .local_masks import validate_masks
        masks = validate_masks(value["masks"])
        if masks:
            result["masks"] = masks
            total_points += sum(len(s["points"]) for m in masks for s in m["brushes"])
    for stroke in strokes:
        _keys(stroke, {"mode", "points", "radius"}, "stroke")
        if stroke.get("mode") not in ("add", "erase"):
            raise ValueError("蒙版笔画 mode 必须是 add 或 erase")
        points = stroke.get("points")
        if not isinstance(points, list) or not 1 <= len(points) <= 10000:
            raise ValueError("蒙版笔画点数不正确")
        total_points += len(points)
        if total_points > 100000:
            raise ValueError("蒙版总点数超过限制")
        radius = _number(stroke.get("radius"), 0.00001, 0.5, "stroke.radius")
        result["strokes"].append({"mode": stroke["mode"], "points": [_point(p, "stroke.points") for p in points], "radius": radius})
    local_strokes = value.get("local_strokes", [])
    if not isinstance(local_strokes, list) or len(local_strokes) > 2000:
        raise ValueError("局部调整笔画数量超过限制")
    for stroke in local_strokes:
        _keys(stroke, {"mode", "points", "radius", "strength"}, "local_stroke")
        if stroke.get("mode") not in ("dodge", "burn", "saturation", "soften"):
            raise ValueError("局部调整笔画 mode 无效")
        points = stroke.get("points")
        if not isinstance(points, list) or not 1 <= len(points) <= 10000:
            raise ValueError("局部调整笔画点数不正确")
        total_points += len(points)
        if total_points > 100000:
            raise ValueError("蒙版及局部笔画总点数超过限制")
        result["local_strokes"].append({"mode": stroke["mode"], "points": [_point(p, "local_stroke.points") for p in points],
                                        "radius": _number(stroke.get("radius"), 0, .3, "local_stroke.radius"),
                                        "strength": _number(stroke.get("strength"), 0, 1, "local_stroke.strength")})
    from .geometry import _validate_liquify
    result["liquify"], result["liquify_protect"] = _validate_liquify(
        value.get("liquify", []), value.get("liquify_protect", []))
    total_points += sum(len(s.get("points", [])) if "points" in s else 2 for s in result["liquify"])
    total_points += sum(len(s["points"]) for s in result["liquify_protect"])
    spots = value.get("spots", [])
    if not isinstance(spots, list) or len(spots) > 2000:
        raise ValueError("修复点数量超过限制")
    for spot in spots:
        _keys(spot, {"mode", "source", "target", "radius", "strength"}, "spot")
        if spot.get("mode") not in ("heal", "clone", "smart"):
            raise ValueError("修复点 mode 无效")
        result["spots"].append({"mode": spot["mode"], "source": _point(spot.get("source"), "spot.source"),
                                "target": _point(spot.get("target"), "spot.target"),
                                "radius": _number(spot.get("radius"), 0, .2, "spot.radius"),
                                "strength": _number(spot.get("strength"), 0, 1, "spot.strength")})
    hairline = value.get("hairline")
    if hairline is not None:
        _keys(hairline, {"points", "radius"}, "hairline")
        points = hairline.get("points")
        if not isinstance(points, list) or not 2 <= len(points) <= 2000:
            raise ValueError("发际线需要 2～2000 个定位点，请沿真实发际线描一条线")
        points = [_point(p, "hairline.points") for p in points]
        if len({tuple(p) for p in points}) < 2:
            raise ValueError("发际线需要一条有长度的定位线")
        total_points += len(points)
        result["hairline"] = {"points": points, "radius": _number(hairline.get("radius"), .005, .2, "hairline.radius")}
    cleanup = value.get("hair_cleanup", [])
    if not isinstance(cleanup, list) or len(cleanup) > 200:
        raise ValueError("去碎发最多支持 200 笔")
    for stroke in cleanup:
        _keys(stroke, {"points", "radius", "strength"}, "hair_cleanup")
        points = stroke.get("points")
        if not isinstance(points, list) or not 1 <= len(points) <= 2000:
            raise ValueError("每笔去碎发需要 1～2000 个定位点")
        total_points += len(points)
        result["hair_cleanup"].append({"points": [_point(p, "hair_cleanup.points") for p in points],
                                       "radius": _number(stroke.get("radius"), .0001, .02, "hair_cleanup.radius"),
                                       "strength": _number(stroke.get("strength"), 0, 1, "hair_cleanup.strength")})
    fill = value.get("hair_fill", [])
    if not isinstance(fill,list) or len(fill)>200:raise ValueError("发缝填充最多支持200笔")
    for stroke in fill:
        _keys(stroke,{"points","radius","strength","source"},"hair_fill")
        points=stroke.get("points")
        if not isinstance(points,list) or not 1<=len(points)<=2000:raise ValueError("每笔发缝填充需要1～2000个点")
        total_points+=len(points)
        result["hair_fill"].append({"points":[_point(p,"hair_fill.points") for p in points],"source":_point(stroke.get("source"),"hair_fill.source"),"radius":_number(stroke.get("radius"),.0001,.02,"hair_fill.radius"),"strength":_number(stroke.get("strength"),0,1,"hair_fill.strength")})
    restore=value.get("hair_restore",[])
    if not isinstance(restore,list) or len(restore)>200:
        raise ValueError("头发擦回最多支持 200 笔")
    for stroke in restore:
        _keys(stroke,{"points","radius","strength","target"},"hair_restore")
        points=stroke.get("points")
        if not isinstance(points,list) or not 1<=len(points)<=2000:
            raise ValueError("头发擦回每笔需要 1 至 2000 个点")
        if stroke.get("target","all") not in ("all","stray","part","color"):
            raise ValueError("请选择要恢复的头发效果")
        total_points+=len(points)
        result.setdefault("hair_restore",[]).append({
            "points":[_point(p,"hair_restore.points") for p in points],
            "radius":_number(stroke.get("radius"),.0001,.1,"hair_restore.radius"),
            "strength":_number(stroke.get("strength"),0,1,"hair_restore.strength"),
            "target":stroke.get("target","all")})
    protect = value.get("hair_protect")
    if protect is not None:
        # Faces protected when the hair strokes were made; they stay protected
        # even after another face is selected. allow_unprotected records the
        # user's explicit consent to edit without complete automatic protection.
        _keys(protect, {"faces", "allow_unprotected", "expected_faces"}, "hair_protect")
        faces = protect.get("faces", [])
        if not isinstance(faces, list) or len(faces) > 16:
            raise ValueError("头发保护最多记录 16 张脸")
        clean = []
        for face in faces:
            _keys(face, {"landmarks"}, "hair_protect.faces")
            landmarks = face.get("landmarks")
            if not isinstance(landmarks, list) or not 3 <= len(landmarks) <= 1000:
                raise ValueError("头发保护的人脸关键点数量不正确")
            total_points += len(landmarks)
            clean.append({"landmarks": [_point(p, "hair_protect.landmarks") for p in landmarks]})
        allow = protect.get("allow_unprotected", False)
        if not isinstance(allow, bool):
            raise ValueError("hair_protect.allow_unprotected 必须是 true 或 false")
        result["hair_protect"] = {"faces": clean, "allow_unprotected": allow}
        if "expected_faces" in protect:
            count=protect["expected_faces"]
            if type(count) is not int or not 1 <= count <= 100:
                raise ValueError("hair_protect.expected_faces 必须是 1～100 的整数")
            result["hair_protect"]["expected_faces"]=count
    if total_points > 100000:
        raise ValueError("蒙版、局部修饰和头发定位总点数超过限制")
    return result


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"配方存在重复字段：{key}")
        result[key] = value
    return result


def _validate_recipe(data: Any) -> dict:
    _keys(data, {"format", "version", "source", "params", "portrait_state"}, "recipe")
    if data.get("format") != "qingying-recipe" or type(data.get("version")) is not int or data["version"] not in (1, 2, 3, 4, 5):
        raise ValueError("不支持的配方格式或版本")
    source = _keys(data.get("source"), {"path", "sha256"}, "source")
    path = source.get("path")
    digest = source.get("sha256")
    if not isinstance(path, str) or not path or len(path) > 32768 or "\x00" in path:
        raise ValueError("配方中的源照片路径无效")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("配方中的源照片 SHA-256 无效")
    # v1/v2 head_size used the rejected face-only scale; never silently replay that as a different operation.
    if data["version"]<3 and isinstance(data.get("params"),dict) and data["params"].get("head_size"):
        data={**data,"params":{**data["params"],"head_size":0.}}
    if isinstance(data.get("params"), dict) and "lip_color" not in data["params"]:
        # Recipes written before custom lip colours relied on the old default.
        data = {**data, "params": {**data["params"], "lip_color": "auto"}}
    if isinstance(data.get("params"), dict):
        # Older recipes rendered film without auto paper/exposure: replay them unchanged.
        legacy = {k: False for k in ("film_auto_paper", "film_auto_exposure") if k not in data["params"]}
        if legacy:
            data = {**data, "params": {**data["params"], **legacy}}
    if data["version"]<4 and isinstance(data.get("params"),dict):
        data={**data,"params":{"portrait_style_version":1,"skin_algorithm_version":1,**data["params"]}}
    return {"format": "qingying-recipe", "version": max(4, data["version"]),
            "source": {"path": path, "sha256": digest.lower()},
            "params": validate_params(data.get("params")),
            "portrait_state": validate_portrait_state(data.get("portrait_state"))}


def recipe_bytes(doc: Any, params: dict, portrait_state: dict | None = None) -> bytes:
    """Validate and encode exactly the content written by save_recipe."""
    source = Path(doc.path).expanduser().resolve()
    data = _validate_recipe({"format": "qingying-recipe", "version": 4,
                             "source": {"path": str(source), "sha256": doc.source_hash},
                             "params": params, "portrait_state": portrait_state})
    # Old adjustments stay readable by 0.4. Only emit v5 for new operations.
    defaults = default_params()
    new_keys = (*STUDIO_RANGES, *CHANNELS, "raw_kelvin", "subject_treatment","hair_dye")
    if (any(data["params"][k]!=defaults[k] for k in new_keys)
        or any(data["portrait_state"].get(k) for k in ("people","masks","frame","hair_restore"))
        or any(s["mode"]=="smart" for s in data["portrait_state"]["spots"])):
        data["version"] = 5
    else:
        for key in new_keys:
            data["params"].pop(key,None)
    # Avoid adding unknown defaults to legacy and pre-hair v5 recipes.
    for key in hair_specs.PERSON:
        if data["params"].get(key)==defaults[key]:
            data["params"].pop(key,None)
    if data["params"].get("subject_treatment")=="auto":
        data["params"].pop("subject_treatment",None)
    if not data["params"].get("raw_kelvin"):
        data["params"].pop("raw_kelvin",None)
    payload = json.dumps(data, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode("utf-8")
    if len(payload) > MAX_RECIPE_BYTES:
        raise ValueError("配方超过 8 MB 限制")
    return payload


def save_recipe(path: str | Path, doc: Any, params: dict, portrait_state: dict | None = None, *, overwrite: bool = True) -> None:
    if Path(path).expanduser().is_symlink():
        raise ValueError("请不要通过符号链接保存配方")
    target = Path(path).expanduser().resolve()
    source = Path(doc.path).expanduser().resolve()
    if target == source or (target.exists() and source.exists() and os.path.samefile(target, source)):
        raise ValueError("配方文件不能覆盖原始照片")
    payload = recipe_bytes(doc, params, portrait_state)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=".qingying-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
        elif os.name=="nt":
            os.rename(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_recipe(path: str | Path) -> dict:
    source = Path(path)
    if source.stat().st_size > MAX_RECIPE_BYTES:
        raise ValueError("配方超过 8 MB 限制")
    with source.open("rb") as stream:
        payload = stream.read(MAX_RECIPE_BYTES + 1)
    if len(payload) > MAX_RECIPE_BYTES:
        raise ValueError("配方超过 8 MB 限制")
    try:
        data = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_no_duplicates,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"配方不允许 {value}")))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("无法读取配方 JSON") from error
    result = _validate_recipe(data)
    # Portable sidecars may deliberately travel with a sibling RAW folder.
    # Resolve them from the recipe directory, never the launching shell's cwd.
    # Absolute source paths still require the usual content-hash check.
    from pathlib import PureWindowsPath
    linked = result["source"]["path"]
    if not Path(linked).is_absolute() and not PureWindowsPath(linked).anchor and ":" not in linked:
        relative = Path(linked.replace("\\", "/"))
        result["source"]["path"] = str((source.resolve().parent / relative).resolve())
    return result
