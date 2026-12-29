"""Independent, repeatable portrait looks and photographic filters.

Selections are stored separately from hand edits. Portrait resolution adds its
weighted offsets once. Filters run as a separate layer after portrait retouching.
"""
from __future__ import annotations

import copy
from typing import Any
import numpy as np


def _look(name: str, category: str, description: str, color: str,
          params: dict[str, Any], default_amount: int = 85) -> dict:
    return {"name": name, "category": category, "description": description,
            "color": color, "params": params, "default_amount": default_amount}


PORTRAIT_STYLES = {
    "none": _look("不使用一键美颜", "关闭", "保留当前手动调整", "#64727a", {}, 0),
    "natural_clear": _look("自然通透", "日常", "匀净肤色，适度放大双眼、收窄鼻翼与面部轮廓", "#b9ddcf", {
        "skin_smooth": 52, "skin_brighten": 24, "skin_uniform": 38, "skin_redness": 24,
        "skin_yellow": 12, "skin_shine": 32, "skin_blemish": 30, "skin_wrinkles": 20,
        "under_eye": 42, "nasolabial": 24, "eye_brighten": 25, "eye_detail": 20,
        "teeth_whiten": 28, "lip_saturation": 15, "blush": 10, "brow_define": 14,
        "face_slim": 34, "jaw_width": -10, "eye_size": 30, "nose_width": -26,
        "exposure": .12, "temperature": 2, "contrast": 2, "vibrance": 6,
    }),
    "cool_bare": _look("清冷素颜", "日常", "清爽冷调、淡化泛红暗沉，细化面部轮廓", "#aec7dd", {
        "skin_smooth": 48, "skin_brighten": 26, "skin_uniform": 44, "skin_redness": 30,
        "skin_yellow": 26, "skin_shine": 40, "skin_blemish": 28, "skin_wrinkles": 20,
        "under_eye": 40, "nasolabial": 20, "eye_brighten": 22, "eye_detail": 20,
        "lip_tint": 20, "lip_saturation": 15, "brow_define": 18, "teeth_whiten": 22,
        "face_slim": 38, "jaw_width": -22, "eye_size": 24, "eye_tilt": 12, "nose_width": -36,
        "temperature": -12, "tint": 6, "highlights": -14, "shadows": 10,
        "saturation": -6, "contrast": -2,
    }),
    "sweet_energy": _look("元气甜美", "妆感", "红润气色、饱满唇色与明亮双眼，甜美感更明显", "#eea6b3", {
        "skin_smooth": 62, "skin_brighten": 30, "skin_uniform": 46, "skin_redness": 18,
        "skin_shine": 30, "skin_blemish": 32, "skin_wrinkles": 18, "under_eye": 45,
        "nasolabial": 26, "eye_brighten": 34, "eye_detail": 22, "teeth_whiten": 34,
        "lip_saturation": 48, "lip_tint": 36, "blush": 28, "brow_define": 12,
        "face_slim": 24, "jaw_width": -10, "eye_size": 46, "nose_width": -28,
        "chin_length": -10, "mouth_width": 4, "lip_size": 14, "temperature": 8, "tint": 3,
        "saturation": 5, "vibrance": 12, "exposure": .08,
    }),
    "cream_soft": _look("柔雾奶油", "妆感", "柔亮奶油肤感、淡纹与柔和层次，适合柔光人像", "#e5cfb5", {
        "skin_smooth": 72, "skin_brighten": 30, "skin_uniform": 54, "skin_redness": 22,
        "skin_shine": 44, "skin_blemish": 35, "skin_wrinkles": 32, "under_eye": 48,
        "nasolabial": 35, "eye_brighten": 24, "teeth_whiten": 30,
        "lip_saturation": 24, "lip_tint": 16, "blush": 16,
        "face_slim": 22, "jaw_width": -8, "eye_size": 32, "nose_width": -22,
        "contrast": -16, "highlights": -20, "shadows": 18, "blacks": 10,
        "saturation": -10, "temperature": 8, "curve": [[0, .025], [.35, .40], [.7, .75], [1, 1]],
    }),
    "hongkong_retro": _look("复古港风", "妆感", "浓郁唇色、清晰眉眼与暖调反差，妆感和轮廓更突出", "#b65b4d", {
        "skin_smooth": 45, "skin_brighten": 12, "skin_uniform": 36, "skin_redness": 12,
        "skin_shine": 26, "skin_blemish": 25, "skin_wrinkles": 12, "under_eye": 36,
        "nasolabial": 18, "eye_brighten": 20, "eye_detail": 30, "brow_define": 40,
        "lip_saturation": 65, "lip_tint": 48, "blush": 24, "teeth_whiten": 24,
        "face_slim": 28, "jaw_width": -4, "eye_size": 34, "eye_tilt": 16,
        "nose_width": -30, "mouth_width": 6, "lip_size": 16, "temperature": 12, "tint": 7,
        "contrast": 20, "blacks": -8, "shadows": -12, "saturation": 10,
        "hsl": {"orange": {"h": -5, "s": 4, "l": -3}, "red": {"s": 10}},
    }),
    "mens_texture": _look("质感男像", "质感", "净肤控油、突出眉眼与明暗结构，保留皮肤质感", "#899ba2", {
        "skin_smooth": 28, "skin_brighten": 10, "skin_uniform": 26, "skin_redness": 18,
        "skin_shine": 46, "skin_blemish": 28, "skin_wrinkles": 8, "under_eye": 35,
        "nasolabial": 12, "eye_detail": 40, "brow_define": 36, "eye_brighten": 16,
        "teeth_whiten": 25, "lip_saturation": 6, "face_slim": 24, "jaw_width": 12,
        "chin_length": 4, "eye_size": 32, "nose_width": -30,
        "contrast": 12, "texture": 16, "sharpness": 12, "temperature": -5, "vibrance": -5,
    }),
    "id_clean": _look("证件自然", "场景", "净肤、淡化疲态；保留原有五官比例，不附加脸型或五官形变", "#bfd4e7", {
        "skin_smooth": 40, "skin_brighten": 20, "skin_uniform": 40, "skin_redness": 24,
        "skin_yellow": 12, "skin_shine": 36, "skin_blemish": 30, "skin_wrinkles": 16,
        "under_eye": 36, "nasolabial": 20, "eye_brighten": 20, "eye_detail": 16,
        "teeth_whiten": 22, "brow_define": 14, "lip_saturation": 10,
        "exposure": .10, "contrast": 2, "shadows": 8,
    }),
    "wedding_glow": _look("暖白柔光", "场景", "柔润亮肤，提亮眼神与笑容，适合浅色服装和柔光人像", "#f1d5ca", {
        "skin_smooth": 65, "skin_brighten": 30, "skin_uniform": 52, "skin_redness": 24,
        "skin_shine": 38, "skin_blemish": 35, "skin_wrinkles": 26, "under_eye": 50,
        "nasolabial": 36, "eye_brighten": 32, "eye_detail": 18, "teeth_whiten": 44,
        "lip_saturation": 35, "lip_tint": 20, "blush": 22, "brow_define": 12,
        "face_slim": 32, "jaw_width": -12, "eye_size": 40, "nose_width": -28, "lip_size": 10,
        "exposure": .16, "contrast": -10, "highlights": -25, "shadows": 18, "blacks": 6, "temperature": 6,
    }),
    "editorial_sculpt": _look("杂志立体", "质感", "利落轮廓、精致眉眼与冷调层次，适合时尚人像", "#9e9eb3", {
        "skin_smooth": 38, "skin_brighten": 8, "skin_uniform": 40, "skin_redness": 20,
        "skin_shine": 48, "skin_blemish": 28, "under_eye": 32, "nasolabial": 16,
        "eye_brighten": 18, "eye_detail": 38, "brow_define": 38, "lip_saturation": 30,
        "lip_tint": 24, "face_slim": 46, "jaw_width": -26,
        "eye_size": 28, "eye_tilt": 12, "nose_width": -42, "mouth_width": 4,
        "contrast": 18, "texture": 12, "sharpness": 8, "saturation": -10, "temperature": -7,
    }),
    "sunset_radiance": _look("暖阳气色", "日常", "暖亮肤色与红润面颊，适合夕阳和暖光环境", "#e4af7c", {
        "skin_smooth": 52, "skin_brighten": 22, "skin_uniform": 38, "skin_redness": 18,
        "skin_shine": 32, "skin_blemish": 28, "skin_wrinkles": 15, "under_eye": 40,
        "nasolabial": 22, "eye_brighten": 26, "eye_detail": 18, "teeth_whiten": 30,
        "lip_saturation": 34, "lip_tint": 22, "blush": 26, "brow_define": 16,
        "face_slim": 26, "jaw_width": -6, "eye_size": 34, "nose_width": -24,
        "temperature": 18, "tint": 5, "contrast": 6, "highlights": -15, "shadows": 8,
        "saturation": 7, "vibrance": 12, "exposure": .08,
    }),
}

FILTER_STYLES = {
    "none": _look("不使用滤镜", "关闭", "保留当前调色与美颜", "#64727a", {}, 0),
    "fresh_mint": _look("薄荷清新", "清新", "清透绿色与轻亮空气感", "#a9d3b8", {
        "exposure": .1, "contrast": -5, "shadows": 12, "temperature": -5, "vibrance": 16,
        "hsl": {"green": {"h": 14, "s": -10, "l": 12}, "aqua": {"s": 8}}}, 85),
    "fresh_sunshine": _look("晴日明亮", "清新", "明快暖色与鲜活色彩", "#efcf86", {
        "exposure": .18, "contrast": 5, "temperature": 9, "shadows": 10, "highlights": -12, "vibrance": 24}, 85),
    "fresh_blue": _look("海盐蓝调", "清新", "干净蓝色、凉爽白色与明亮阴影", "#9bcbdc", {
        "temperature": -16, "tint": 3, "contrast": -5, "shadows": 16, "vibrance": 10,
        "hsl": {"blue": {"h": -9, "s": 18, "l": 12}, "aqua": {"s": 14}}}, 85),
    "japanese_cream": _look("日系奶油", "日系", "淡暖、低反差与柔和黑位", "#dfd3b1", {
        "temperature": 9, "contrast": -18, "shadows": 18, "blacks": 12, "saturation": -12,
        "highlights": -15, "curve": [[0, .035], [.3, .35], [.75, .79], [1, .98]]}, 85),
    "japanese_cyan": _look("日系青空", "日系", "淡青天空与清爽绿色", "#a4cbc6", {
        "temperature": -10, "tint": -5, "contrast": -12, "blacks": 8, "shadows": 14, "saturation": -8,
        "hsl": {"blue": {"h": -18, "l": 14}, "green": {"h": 10, "s": -12, "l": 8}}}, 85),
    "japanese_sakura": _look("樱花粉雾", "日系", "淡粉气氛、柔亮中间调", "#e4b9c9", {
        "temperature": 3, "tint": 16, "contrast": -16, "shadows": 16, "blacks": 8, "saturation": -10,
        "curve": [[0, .025], [.4, .46], [.8, .85], [1, 1]]}, 85),
    "retro_amber": _look("复古暖金", "复古", "琥珀暖色与褪色黑位", "#b58d58", {
        "temperature": 22, "tint": 5, "contrast": 5, "blacks": 16, "saturation": -16,
        "highlights": -20, "curve": [[0, .055], [.25, .24], [.75, .79], [1, .97]]}, 90),
    "retro_olive": _look("橄榄旧影", "复古", "灰绿阴影感与低饱和暖色", "#a2a476", {
        "temperature": 9, "tint": -15, "contrast": 10, "blacks": 8, "saturation": -22,
        "hsl": {"green": {"h": -25, "s": -12}, "yellow": {"h": -8, "s": -8}}}, 85),
    "retro_faded": _look("褪色相册", "复古", "柔褪色、轻洋红与柔和高光", "#bfa9bc", {
        "temperature": -3, "tint": 12, "contrast": -14, "saturation": -28, "blacks": 20,
        "highlights": -15, "curve": [[0, .06], [.3, .32], [.75, .76], [1, .96]]}, 90),
    "cinema_teal": _look("青橙电影", "电影", "偏青环境色与更鲜明暖色主体", "#76a9a8", {
        "temperature": -8, "tint": -4, "contrast": 18, "shadows": -10, "highlights": -12, "vibrance": 8,
        "hsl": {"blue": {"h": -30, "s": 15}, "aqua": {"s": 20}, "orange": {"s": 16, "l": 7}, "green": {"s": -25}}}, 85),
    "cinema_nocturne": _look("冷夜电影", "电影", "冷调深黑与压低的环境亮度", "#7687b6", {
        "exposure": -.18, "temperature": -22, "tint": 6, "contrast": 22, "blacks": -12,
        "shadows": -12, "saturation": -10, "vignette": 12}, 85),
    "cinema_gold": _look("日落电影", "电影", "浓暖高反差与沉稳色彩", "#d89c66", {
        "temperature": 23, "tint": 6, "contrast": 17, "shadows": -9, "blacks": -6,
        "highlights": -18, "saturation": -7, "vibrance": 9, "vignette": 8}, 85),
    "cinema_steel": _look("城市冷灰", "电影", "冷灰层次与利落细节", "#929da7", {
        "temperature": -10, "contrast": 16, "saturation": -35, "texture": 12, "shadows": -6,
        "hsl": {"yellow": {"s": -20}, "green": {"s": -25}}}, 85),
    "bw_classic": _look("经典黑白", "黑白", "去色、高反差与清晰细节", "#8c8c8c", {
        "saturation": -100, "contrast": 20, "texture": 12, "blacks": -7, "sharpness": 8}, 100),
    "bw_soft": _look("柔雾黑白", "黑白", "去色、提亮阴影与柔和灰阶", "#b6b6b6", {
        "saturation": -100, "contrast": -16, "shadows": 20, "blacks": 10,
        "curve": [[0, .025], [.3, .35], [.7, .76], [1, 1]]}, 100),
    "bw_documentary": _look("纪实银盐", "黑白", "去色、深黑与锐利明暗结构", "#737373", {
        "saturation": -100, "contrast": 30, "shadows": -12, "blacks": -14,
        "texture": 20, "sharpness": 12, "vignette": 10}, 100),
    "auto_air": _look("日系清透", "自适应调色", "按光比抬起暗部，留住白衣层次，蓝绿偏清透", "#96c6c5", {}, 80),
    "auto_documentary": _look("自然纪实", "自适应调色", "保留现场光色，按亮度分布调整反差和中间色", "#99a993", {}, 80),
    "auto_retro": _look("复古暖棕", "自适应调色", "数字调色，柔化亮部，绿色偏橄榄，保留暖红", "#c89d6a", {}, 80),
    "auto_cinema": _look("电影青金", "自适应调色", "按场景保留暗部细节，青色阴影衬托暖光", "#638b91", {}, 80),
    "auto_studio": _look("商业写真", "自适应调色", "提亮中间调，控制高饱和色，减弱环境偏色对肤色的影响", "#bc969c", {}, 80),
    "auto_silver": _look("冷调银灰", "自适应调色", "克制暖色与浓绿，保留冷蓝和明暗结构", "#8998ab", {}, 80),
}

_LIP_COLORS = {"natural_clear": "nude", "cool_bare": "nude", "sweet_energy": "peach",
               "cream_soft": "nude", "hongkong_retro": "brick", "mens_texture": "nude",
               "id_clean": "nude", "wedding_glow": "rose", "editorial_sculpt": "berry",
               "sunset_radiance": "peach", "none": "nude"}
for _identifier, _entry in PORTRAIT_STYLES.items():
    _entry["lip_color"] = _LIP_COLORS[_identifier]
    _entry["modes"] = ["neutral", "female", "male"]
    _entry["mode_description"] = "无妆：肤质与五官，不附加唇色和腮红；女像：完整风格力度与妆感；男像：较克制的眼部、瘦脸和收颌。类型由用户选择。"


def get_style_catalog() -> dict[str, list[dict]]:
    """Serializable cards for desktop UI and MCP. Internal offsets stay separate."""
    return {group: [{"id": identifier, **{k: copy.deepcopy(v) for k, v in look.items() if k != "params"}}
                    for identifier, look in catalog.items()]
            for group, catalog in (("portrait", PORTRAIT_STYLES), ("filters", FILTER_STYLES))}


def get_style_schema() -> dict:
    return {"type": "object", "additionalProperties": False, "properties": {
        "portrait_style_version": {"type": "integer", "enum": [1, 2], "default": 2,
                                   "description": "1 重放 0.3 版一键美颜；2 使用包含五官轮廓的新方案。"},
        "portrait_style": {"type": "string", "enum": list(PORTRAIT_STYLES), "default": "none"},
        "portrait_style_amount": {"type": "number", "minimum": 0, "maximum": 100, "default": 0},
        "filter_style": {"type": "string", "enum": list(FILTER_STYLES), "default": "none"},
        "filter_amount": {"type": "number", "minimum": 0, "maximum": 100, "default": 0},
        "portrait_mode": {"type": "string", "enum": ["neutral", "female", "male"], "default": "neutral",
                          "description": "用户显式选择的美颜处理方式，不进行身份推断"},
        "lip_color": {"type": "string", "enum": ["auto", "original", "nude", "rose", "peach", "brick", "berry", "milktea", "coral", "pumpkin", "tomato", "classic_red", "sakura", "wine", "custom"], "default": "nude",
                      "description": "口红色号（默认豆沙）；一键风格只影响浓度，不再替你指定颜色。original 保留原唇色；auto 为旧版随风格搭配；custom 使用 lip_hue / lip_chroma。"},
    }}


def resolve_style_params(params: dict) -> dict:
    """Return effective processing parameters; never mutate or accumulate edits.

    Portrait scalar/HSL offsets add to saved manual values and are bounded to
    normal editing ranges. Filters are handled by apply_filter after retouching.
    """
    from .recipe import _RANGES, validate_params
    base = validate_params(params)
    result = copy.deepcopy(base)
    legacy = base["portrait_style_version"] == 1
    if legacy:
        from .legacy_styles import PORTRAIT_STYLES as catalog
    else:
        catalog = PORTRAIT_STYLES
    portrait_changes = copy.deepcopy(catalog[base["portrait_style"]]["params"])
    if base["portrait_mode"] == "neutral":
        suppressed = ("lip_tint", "blush", "eye_size", "lip_size") if legacy else ("lip_tint", "lip_saturation", "blush", "lip_size")
        for key in suppressed:
            portrait_changes.pop(key, None)
        if legacy and "lip_saturation" in portrait_changes:
            portrait_changes["lip_saturation"] = min(6, portrait_changes["lip_saturation"])
    elif base["portrait_mode"] == "male":
        for key in ("lip_saturation", "lip_tint", "blush", "lip_size"):
            portrait_changes.pop(key, None)
        if "eye_size" in portrait_changes:
            portrait_changes["eye_size"] = (min(10.0, max(0.0, portrait_changes["eye_size"] * .65)) if legacy
                                             else max(0.0, portrait_changes["eye_size"] * .72))
        weights = (("face_slim", .8),) if legacy else (("face_slim", .75), ("nose_width", .8), ("eye_tilt", .65), ("mouth_width", .5))
        for key, weight in weights:
            if key in portrait_changes:
                portrait_changes[key] *= weight
        if portrait_changes.get("jaw_width", 0) < 0:
            portrait_changes["jaw_width"] *= 0 if legacy else .35
        if portrait_changes.get("chin_length", 0) < 0:
            portrait_changes["chin_length"] = 0
        for key in ("brow_define", "eye_detail"):
            if key in portrait_changes:
                portrait_changes[key] *= 1.15
    if base["lip_color"] == "auto":
        result["lip_color"] = (catalog[base["portrait_style"]]["lip_color"]
                               if base["portrait_mode"] == "female" and (legacy or base["portrait_style_amount"] > 0) else "nude")
    if result["lip_color"] == "original":
        result["lip_tint"] = 0.0
        portrait_changes.pop("lip_tint", None)
        portrait_changes.pop("lip_saturation", None)
    layers = [(portrait_changes, base["portrait_style_amount"] / 100.0)]
    active = [(changes, amount) for changes, amount in layers if changes and amount > 0]
    if not active:
        return result
    for changes, amount in active:
        for key, value in changes.items():
            if key in _RANGES:
                result[key] += float(value) * amount
            elif key == "hsl":
                for color, channels in value.items():
                    for channel, offset in channels.items():
                        result["hsl"][color][channel] += float(offset) * amount
    for key, (minimum, maximum) in _RANGES.items():
        result[key] = min(maximum, max(minimum, result[key]))
    for channels in result["hsl"].values():
        for key, value in channels.items():
            channels[key] = min(100.0, max(-100.0, value))
    curves = [(changes["curve"], amount) for changes, amount in active if "curve" in changes]
    if curves:
        x = sorted({float(point[0]) for curve, _ in [(base["curve"], 1.0), *curves] for point in curve})
        if len(x) > 32:
            # Preserve every hand-placed control point; sample style offsets at
            # those positions when the manual curve already uses the full budget.
            manual_x = {float(point[0]) for point in base["curve"]}
            extra = [value for value in x if value not in manual_x]
            x = sorted(manual_x | set(extra[:32 - len(manual_x)]))
        manual = np.asarray(base["curve"], dtype=np.float64)
        y = np.interp(x, manual[:, 0], manual[:, 1])
        for curve, amount in curves:
            curve = np.asarray(curve, dtype=np.float64)
            y += (np.interp(x, curve[:, 0], curve[:, 1]) - x) * amount
        result["curve"] = [[xx, float(yy)] for xx, yy in zip(x, np.clip(y, 0, 1))]
    return validate_params(result)


def materialize_portrait_style(params: dict) -> dict:
    """Turn the active portrait layer into equivalent, editable manual values.

    Call once before editing an effective slider/HSL/curve value. The color,
    curve, mode exclusions, bounded offsets and resolved lip color are kept;
    photographic filters and film remain independent layers. This is idempotent
    and never mutates the input or any external portrait geometry state.
    """
    effective = resolve_style_params(params)
    effective["portrait_style"] = "none"
    effective["portrait_style_amount"] = 0.0
    return effective


_EFFECT_LABELS = {
    "skin_smooth": "纹理磨皮", "skin_brighten": "肤色提亮", "skin_uniform": "均匀肤色",
    "skin_redness": "淡化泛红", "skin_yellow": "减少暗黄", "skin_shine": "控制油光",
    "skin_blemish": "淡化小瑕疵", "skin_wrinkles": "柔化细纹", "under_eye": "淡化黑眼圈",
    "nasolabial": "淡化法令纹", "eye_brighten": "眼部明亮", "eye_detail": "眼神清晰",
    "teeth_whiten": "牙齿美白", "lip_saturation": "原唇色增艳", "lip_tint": "唇妆浓度",
    "lip_brighten": "唇部提亮", "skin_tone": "肤色冷暖",
    "blush": "粉嫩腮红", "brow_define": "眉毛清晰", "face_slim": "瘦脸",
    "face_width": "脸部宽度", "face_length": "脸部长度", "jaw_width": "下颌宽度",
    "chin_length": "下巴长度", "forehead_height": "额头高度", "eye_size": "眼睛大小",
    "eye_spacing": "眼间距", "eye_tilt": "眼角倾斜", "nose_width": "鼻翼宽度",
    "nose_length": "鼻子长度", "mouth_width": "嘴部宽度", "lip_size": "嘴唇厚度",
    "exposure": "曝光", "contrast": "对比度", "highlights": "高光", "shadows": "阴影",
    "whites": "白色色阶", "blacks": "黑色色阶", "texture": "纹理", "sharpness": "锐化",
    "vignette": "暗角", "temperature": "色温", "tint": "色调", "saturation": "饱和度",
    "vibrance": "自然饱和度",
}
_MODE_LABELS = {"neutral": "无妆美颜", "female": "女性人像", "male": "男性人像"}
_LIP_LABELS = {"original": "原唇色", "nude": "裸豆沙", "rose": "低饱和玫瑰",
               "peach": "蜜桃", "brick": "砖红", "berry": "莓果", "milktea": "奶茶", "coral": "珊瑚",
               "pumpkin": "南瓜橘", "tomato": "番茄红", "classic_red": "正红", "sakura": "樱花粉",
               "wine": "酒红", "custom": "自定义唇色"}


def portrait_style_effects(params: dict) -> dict:
    """Explain actual style contributions without changing saved manual values.

    Each numeric effect compares resolve_style_params(params) with the same
    manual/mode/lip settings with portrait_style disabled. This includes amount,
    mode exclusions, original-lip overrides and clamping, rather than describing
    raw preset offsets. Numbers are parameter points, not measured pixel motion
    or percentage changes in facial proportions. Curve/choice effects contain
    arrays/strings instead; their ``text`` is ready to display.

    ``effective_params`` is a display-only snapshot; do not write it back as the
    user's manual state, which would apply style offsets a second time.
    """
    from .recipe import _RANGES, GEOMETRY_PARAMS, PORTRAIT_SKIN_PARAMS, PORTRAIT_FACE_PARAMS, validate_params
    manual = validate_params(params)
    effective = resolve_style_params(manual)
    baseline = resolve_style_params({**manual, "portrait_style": "none", "portrait_style_amount": 0})
    effects = []
    shape = {"face_slim", "face_width", "face_length", "jaw_width", "chin_length", "forehead_height"}
    skin = {"skin_smooth", "skin_brighten", "skin_tone", *PORTRAIT_SKIN_PARAMS, "under_eye", "nasolabial"}
    makeup = {"lip_saturation", "lip_tint", "lip_brighten", "blush", "brow_define"}

    def group_location(key):
        if key in GEOMETRY_PARAMS:
            return "五官轮廓", "五官 > 脸型" if key in shape else "五官 > 眼鼻唇"
        if key in skin:
            return "肤质", "肤质 > 眼周与纹理" if key in {"under_eye", "nasolabial", "skin_wrinkles"} else "肤质 > 肤质肤色"
        if key in PORTRAIT_FACE_PARAMS:
            return "面部修饰", "五官 > 妆容" if key in makeup else "五官 > 眼鼻唇"
        return "整体调色", "色彩" if key in {"temperature", "tint", "saturation", "vibrance"} else "光线"

    def number(value):
        return f"{value:.2f}".rstrip("0").rstrip(".") if value else "0"

    for key in _RANGES:
        if key == "portrait_style_amount":
            continue  # A layer selection is not an image-processing contribution.
        before, after = float(baseline[key]), float(effective[key])
        delta = after-before
        if abs(delta) <= 1e-10:
            continue
        group, location = group_location(key)
        label = _EFFECT_LABELS.get(key, key)
        unit = "EV" if key == "exposure" else "参数点"
        sign = "+" if delta > 0 else ""
        effects.append({"key": key, "label": label, "group": group, "location": location,
                        "kind": "number", "unit": unit, "manual": float(manual[key]),
                        "base": before, "effective": after, "delta": delta,
                        "text": f"{label} {sign}{number(delta)}{' EV' if key == 'exposure' else ''}（{number(before)} → {number(after)}）"})
    color_names = dict(zip(("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"),
                           ("红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "洋红")))
    for color, values in effective["hsl"].items():
        for channel, after in values.items():
            before = baseline["hsl"][color][channel]
            delta = after-before
            if abs(delta) <= 1e-10:
                continue
            label = f"{color_names[color]} · {dict(h='色相', s='饱和度', l='明亮度')[channel]}"
            effects.append({"key": f"hsl.{color}.{channel}", "label": label, "group": "整体调色",
                            "location": "色彩 > HSL", "kind": "number", "unit": "参数点",
                            "manual": manual["hsl"][color][channel], "base": before, "effective": after,
                            "delta": delta, "text": f"{label} {'+' if delta > 0 else ''}{number(delta)}（{number(before)} → {number(after)}）"})
    x = sorted({float(p[0]) for curve in (baseline["curve"], effective["curve"]) for p in curve})
    first, second = np.asarray(baseline["curve"]), np.asarray(effective["curve"])
    before = np.interp(x, first[:, 0], first[:, 1])
    after = np.interp(x, second[:, 0], second[:, 1])
    changes = [{"x": xx, "base": float(a), "effective": float(b), "delta": float(b-a)}
               for xx, a, b in zip(x, before, after) if abs(b-a) > 1e-10]
    if changes:
        effects.append({"key": "curve", "label": "明暗曲线", "group": "整体调色", "location": "色彩 > 曲线",
                        "kind": "curve", "unit": "归一化亮度", "manual": copy.deepcopy(manual["curve"]),
                        "base": copy.deepcopy(baseline["curve"]), "effective": copy.deepcopy(effective["curve"]),
                        "delta": changes, "text": f"明暗曲线：{len(changes)} 处控制位置变化"})
    if effective["lip_tint"] > 0 and effective["lip_color"] != baseline["lip_color"]:
        first, second = baseline["lip_color"], effective["lip_color"]
        effects.append({"key": "lip_color", "label": "唇色", "group": "面部修饰", "location": "五官 > 妆容",
                        "kind": "choice", "unit": "色系", "manual": manual["lip_color"], "base": first,
                        "effective": second, "delta": None, "text": f"唇色：{_LIP_LABELS[first]} → {_LIP_LABELS[second]}"})
    priority = {"五官轮廓": 0, "肤质": 1, "面部修饰": 2, "整体调色": 3}
    effects.sort(key=lambda item: priority[item["group"]])
    active = manual["portrait_style"] != "none" and manual["portrait_style_amount"] > 0
    notes = []
    legacy = manual["portrait_style_version"] == 1
    if legacy:
        notes.append("正在重放 0.3 版一键美颜；重新选择风格后使用包含五官轮廓的新方案。")
    if not active:
        notes.append("未应用一键美颜，保留手动调整。")
    elif manual["portrait_style"] == "id_clean":
        notes.append("证件自然保留原有五官比例，不附加脸型或五官形变；已有手动五官参数仍保留。")
    if active and manual["portrait_mode"] == "neutral":
        notes.append("旧版无妆方案不附加眼睛大小、唇妆或腮红，保留少量原唇色增艳。" if legacy else
                     "无妆方案保留风格中的五官调整，不附加唇色、唇色增艳或腮红；手动妆容设置仍保留。")
    if active and manual["lip_color"] == "original":
        notes.append("已选择保留原唇色，风格的唇妆与唇色增艳不会叠加。")
    return {"style_id": manual["portrait_style"], "style_name": PORTRAIT_STYLES[manual["portrait_style"]]["name"],
            "mode": manual["portrait_mode"], "mode_label": _MODE_LABELS[manual["portrait_mode"]],
            "version": manual["portrait_style_version"],
            "amount": manual["portrait_style_amount"], "effects": effects,
            "geometry_changed": any(item["group"] == "五官轮廓" for item in effects),
            "notes": notes, "effective_params": effective}


def apply_filter(rgb_display: np.ndarray, identifier: str, amount: float,
                 original_width: int | None = None, *, source=None, checkpoint=None) -> np.ndarray:
    """Blend a standalone photographic filter over completed portrait edits.

    Adaptive directions measure this frame. Legacy filters continue to
    reuse the existing deterministic color renderer with all portrait, film,
    LUT and filter selections disabled. This child pass cannot recurse into a
    second filter. Applying monochrome last also removes makeup chroma.
    """
    if identifier not in FILTER_STYLES:
        raise ValueError("不支持的滤镜")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not np.isfinite(amount) or not 0 <= amount <= 100:
        raise ValueError("滤镜强度必须在 0～100")
    if identifier == "none" or amount == 0:
        return rgb_display
    if identifier.startswith("auto_"):
        from .auto_grade import apply
        return apply(rgb_display, identifier, amount, source, checkpoint)
    from .engine import Document, render, srgb_to_linear
    from .recipe import default_params
    changes = default_params()
    changes.update(copy.deepcopy(FILTER_STYLES[identifier]["params"]))
    rgb = np.ascontiguousarray(rgb_display, dtype=np.float32)
    document = Document("", srgb_to_linear(rgb), metadata={"original_width": original_width or rgb.shape[1]})
    filtered = render(document, changes)
    return np.ascontiguousarray(rgb + (filtered - rgb) * (amount / 100.0), dtype=np.float32)
