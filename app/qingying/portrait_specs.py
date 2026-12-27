"""Qingying's local portrait controls, shared by recipes, UI and renderer.

All new scalar defaults are zero. Side controls are signed *trims* relative to
the common control, following the eye axis from the viewer's left to right.
Changing the common value never overwrites either trim. Parameter IDs are our
own and remain independent of external UI observations.
"""
from __future__ import annotations

# The master controls below are already defined in recipe.py.
_PAIRED_EXISTING = {
    "under_eye": "黑眼圈", "nasolabial": "法令纹", "eye_brighten": "亮眼",
    "eye_detail": "眼部细节", "brow_define": "眉毛增强", "blush": "腮红",
    "eye_size": "眼睛大小", "eye_spacing": "眼距", "eye_tilt": "眼角倾斜",
    "jaw_width": "下颌宽度", "face_slim": "瘦脸", "face_width": "脸宽",
    "forehead_height": "额头高度",
}
_GEOMETRY_EXISTING = set(_PAIRED_EXISTING) - {
    "under_eye", "nasolabial", "eye_brighten", "eye_detail", "brow_define", "blush"
}
_EYE_MAKEUP = {
    "eye_shadow": "眼影晕染", "eye_liner": "上眼线加深", "lower_lid_light": "卧蚕提亮",
    "brow_tone": "眉色冷暖", "brow_tail": "眉尾清晰",
}
EYE_MAKEUP = tuple(_EYE_MAKEUP)
JAW_FLOW = ("jaw_flow_left","jaw_flow_right")
_GROUPS = {
    "瑕疵分区": {
        "skin_red_spots": "淡化红点", "skin_dark_spots": "淡化深色斑点",
        "skin_guard": "发丝与镜框保护", "freckle_guard": "保留密集雀斑",
        "mark_guard": "保留小痣与妆点",
    },
    "肤质光影": {
        "skin_even": "中性灰平整", "skin_sculpt": "光影立体",
        "skin_gloss": "皮肤光泽", "skin_texture": "皮肤纹理",
        "skin_rose": "肤色红润",
    },
    "面部布光": {
        "face_fill": "面部补光", "face_key": "左右侧光", "face_highlight": "高光塑形",
        "face_shadow": "阴影塑形", "jaw_define": "下颌线增强",
        "midface_volume": "面中饱满", "nose_light": "鼻部修容",
        "orbital_depth": "眉眼立体", "edge_contour": "轮廓定影",
    },
    "局部淡纹": {
        "forehead_lines": "抬头纹", "glabella_lines": "眉间纹",
        "eye_lines": "眼周细纹", "cheek_lines": "脸颊细纹",
        "nose_lines": "鼻背细纹", "mouth_lines": "嘴周纹",
        "marionette_lines": "嘴角下方纹路", "lip_lines": "唇纹修整",
    },
    "眼睛增强": {
        "eye_bags": "减淡眼袋", "eye_white": "眼白净化",
        "eye_redness": "淡化眼白泛红", "eye_iris": "虹膜层次",
        "eye_catchlight": "眼神光增强", **_EYE_MAKEUP,
    },
    "身体肤质": {
        "body_match": "脸颈肤色协调", "body_uniform": "身体匀色",
        "body_smooth": "身体质感磨皮", "body_blemish": "身体祛瑕",
        "body_brighten": "身体提亮", "body_tone": "身体肤色冷暖",
    },
    "身体形态": {
        "shoulder_width": "肩膀宽度", "shoulder_lift": "肩线高低",
        "arm_slim": "瘦上臂", "waist_slim": "收腰", "body_slim": "瘦身",
        "leg_length": "长腿",
    },
    "轮廓精调": {
        "forehead_width": "额头宽度", "temple_width": "太阳穴宽度",
        "cheekbone_width": "颧骨宽度", "chin_width": "下巴宽度",
        "v_face": "V 形轮廓", "facial_lift": "面颊提拉",
        "jaw_flow_left": "V 形颌颈过渡 · 左", "jaw_flow_right": "V 形颌颈过渡 · 右",
    },
    "眉眼形态": {
        "eye_width": "眼宽", "eye_height": "眼高", "eye_vertical": "眼睛上下",
        "eye_inner": "内眼角", "eye_outer": "外眼角", "lower_lid": "眼睑下至",
        "brow_height": "眉毛上下", "brow_angle": "眉毛倾斜", "brow_spacing": "眉距",
    },
    "鼻唇形态": {
        "nose_size": "鼻子大小", "nose_bridge": "鼻梁宽度", "nose_horizontal": "鼻子左右",
        "mouth_size": "嘴部大小", "mouth_horizontal": "嘴部左右",
        "mouth_vertical": "嘴部上下", "mouth_tilt": "嘴部倾斜",
        "upper_lip": "丰上唇", "lower_lip": "丰下唇",
    },
}

EXTRA_GROUPS = {name: tuple(rows) for name, rows in _GROUPS.items()}
EXTRA_LABELS = {key: name for rows in _GROUPS.values() for key, name in rows.items()}
EXTRA_SKIN = EXTRA_GROUPS["瑕疵分区"] + EXTRA_GROUPS["肤质光影"]
EXTRA_BODY = EXTRA_GROUPS["身体肤质"]
POSE_KEYS = EXTRA_GROUPS["身体形态"]
_GEOMETRY_MASTERS = POSE_KEYS + sum((EXTRA_GROUPS[k] for k in ("轮廓精调", "眉眼形态", "鼻唇形态")), ())
_FEATURE_MASTERS = EXTRA_GROUPS["面部布光"] + EXTRA_GROUPS["局部淡纹"] + EXTRA_GROUPS["眼睛增强"]
_PAIRED_NEW = tuple(k for k in EXTRA_GROUPS["轮廓精调"] if k not in JAW_FLOW) + EXTRA_GROUPS["眉眼形态"] + EXTRA_GROUPS["眼睛增强"]
_PAIRS = {**_PAIRED_EXISTING, **{k: EXTRA_LABELS[k] for k in _PAIRED_NEW}}
SIDE_PAIRS = {k: (f"{k}_left", f"{k}_right") for k in _PAIRS}
for _key, _label in _PAIRS.items():
    _left, _right = SIDE_PAIRS[_key]
    EXTRA_LABELS[_left] = _label + " · 左微调"
    EXTRA_LABELS[_right] = _label + " · 右微调"

_GEOMETRY_SIDE = tuple(v for k, pair in SIDE_PAIRS.items()
                       if k in _GEOMETRY_EXISTING or k in _GEOMETRY_MASTERS for v in pair)
_FEATURE_SIDE = tuple(v for pair in SIDE_PAIRS.values() for v in pair if v not in _GEOMETRY_SIDE)
EXTRA_GEOMETRY = _GEOMETRY_MASTERS + _GEOMETRY_SIDE
EXTRA_FEATURES = _FEATURE_MASTERS + _FEATURE_SIDE
EXTRA_FACE = EXTRA_FEATURES + EXTRA_BODY
# Adding a trim to an old feature must not switch the renderer of the other
# eye/cheek, or unexpectedly change an old skin or colour process.
LEGACY_FEATURE_TRIMS = frozenset(v for key in _PAIRED_EXISTING if key not in _GEOMETRY_EXISTING
                                for v in SIDE_PAIRS[key])
MAKEUP_FEATURES = EYE_MAKEUP + tuple(k for name in EYE_MAKEUP for k in SIDE_PAIRS[name])
PRECISION_FEATURES = tuple(k for k in EXTRA_FEATURES if k not in LEGACY_FEATURE_TRIMS
                           and k not in MAKEUP_FEATURES)
_SIGNED = {"brow_tone", "face_key", "skin_gloss", "skin_texture", "body_tone", *EXTRA_GEOMETRY, *_FEATURE_SIDE}
_SIGNED -= {"leg_length", "waist_slim", "facial_lift", *JAW_FLOW}
EXTRA_RANGES = {k: (-100.0 if k in _SIGNED else 0.0, 100.0) for k in EXTRA_LABELS}


def pair_amounts(params: dict, key: str) -> tuple[float, float]:
    """Effective viewer-left / viewer-right slider values after bounded trims."""
    left, right = SIDE_PAIRS[key]
    base = float(params.get(key, 0.0))
    signed = key=="brow_tone" or (left in _GEOMETRY_SIDE and key not in {"face_slim","facial_lift"})
    minimum = -100.0 if signed else 0.0
    def effective(trim: str) -> float:
        return min(100.0, max(minimum, base + float(params.get(trim, 0.0))))
    return effective(left), effective(right)
