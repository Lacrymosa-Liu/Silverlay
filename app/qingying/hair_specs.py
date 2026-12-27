"""Non-destructive, face-local hair controls, separate from legacy brushes."""
from __future__ import annotations

# Lab a*, b*, target midtone L*. The displayed colour chip is illustrative.
# Colour strength and the original relative light pattern remain independent.
SWATCHES = {
    "tea":       ("蜂蜜茶棕", "#9F7050", 12.,23.,40.),
    "chestnut":  ("栗棕",     "#8F5043", 20.,14.,34.),
    "apricot":   ("暖杏橙",   "#BB6543", 24.,27.,44.),
    "hazel":     ("冷茶棕",   "#795E50",  6.,11.,36.),
    "flax":      ("亚麻棕",   "#9D8F6D",  1.,18.,45.),
    "ebony":     ("自然黑",   "#27262A",  1.,-1.,15.),
    "plum":      ("玫瑰紫",   "#824466", 27.,-9.,31.),
    "ink":       ("蓝黑",     "#34384E",  3.,-13.,21.),
    "iris":      ("鸢尾蓝紫", "#665180", 13.,-22.,32.),
    "berry":     ("树莓粉棕", "#945969", 24., 3.,37.),
    "maple":     ("枫叶红",   "#9E3D39", 32.,17.,35.),
    "olive":     ("雾苔绿",   "#6D7656",-11.,14.,38.),
    "wisteria":  ("藤萝粉",   "#B28190", 20.,-6.,48.),
}
SHAPE = ("hairline_auto","hair_crown","hair_crown_top","hair_volume_left","hair_volume_right")
REPAIR = ("hair_part_fill","hair_stray_face","hair_stray_background")
FINISH = ("hair_lustre","hair_silk","hair_strand","hair_root_balance","hair_dye_amount")
SURFACE = (*REPAIR,*FINISH,"hair_dye")
PERSON = (*SHAPE,*SURFACE)
RANGES = {k:(-100. if k in SHAPE or k=="hair_root_balance" else 0.,100.) for k in (*SHAPE,*REPAIR,*FINISH)}
LABELS = {
    "hairline_auto":"发际线", "hair_crown":"颅顶整体", "hair_crown_top":"仅头顶",
    "hair_volume_left":"左侧发量","hair_volume_right":"右侧发量",
    "hair_part_fill":"发缝填充", "hair_stray_face":"人物区域","hair_stray_background":"背景区域",
    "hair_lustre":"头发光泽","hair_silk":"头发柔顺",
    "hair_strand":"发丝整理","hair_root_balance":"发色统一",
    "hair_dye":"染发色彩","hair_dye_amount":"染发程度",
}
HELP = {
    "hairline_auto":"自动定位可见的发际线。负值向眉毛降低，正值向头顶抬高。刘海盖住边界时保留原样。",
    "hair_crown":"调整从两侧太阳穴至发顶的整体蓬松度。正值增高，负值压低。",
    "hair_crown_top":"仅调整头顶中央。正值向上，负值向下。与颅顶整体叠加时限制总位移。",
    "hair_volume_left":"画面左侧头发外轮廓。正值增加发量，负值减少。",
    "hair_volume_right":"画面右侧头发外轮廓。正值增加发量，负值减少。",
    "hair_part_fill":"用照片中分线两侧的头发弱化透出的头皮。未找到可靠发缝时保留原图。",
    "hair_stray_face":"减淡额头、脸颊及靠近发缘的皮肤上能分辨的散落细丝。保留粗发束、眉毛和睫毛。",
    "hair_stray_background":"沿发型外轮廓清理背景上的散丝。背景纹理复杂时减少修复。",
    "hair_lustre":"沿原片的反光方向提高发束光泽。",
    "hair_silk":"沿毛流平整发束内的杂乱纹理，保留大范围的亮暗层次。",
    "hair_strand":"淡化发束内部横穿正常毛流的零散发丝。",
    "hair_root_balance":"负值参考发尾，正值参考发根。分区取色，保留原图光影。",
    "hair_dye":"选中人物的色调。用染发程度控制强度，none 保留原色。",
    "hair_dye_amount":"仅在已选发色时生效。0 保留原色，增大时加强所选发色。",
}


def active(p, keys=PERSON):
    return any(p.get(k) for k in keys if k not in ("hair_dye","hair_dye_amount")) or (
        "hair_dye_amount" in keys and p.get("hair_dye","none")!="none" and bool(p.get("hair_dye_amount")))


def any_person(p, state, keys=PERSON):
    return active(p,keys) or any(active(r["params"],keys) for r in state.get("people",()))
