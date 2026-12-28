"""Editable photographic film looks using the existing response engine.

A look is a normal film recipe, not a second approximate digital filter.
Selecting a look replaces the named creative filter layer but preserves
manual color and portrait work; the photographer may edit the film sliders.
"""
from __future__ import annotations
from .film import FILM_DEFAULTS

# Low or zero spatial effects keep the actual response legible. The stocks,
# paper pairs and finish are artistic starting points, not a claim that
# any photograph is identical to a real scanned negative.
PRESETS={
    "portrait_portra":("柔和人像 · Portra 400","温和肤色与自然的高光过渡。","kodak_portra_400","kodak_portra_endura",True,85,8,5,0,0,-3),
    "air_400h":("清新写真 · Pro 400H","清亮柔和，适合浅色环境与自然光。","fujifilm_pro_400h","fujifilm_crystal_archive_typeii",True,85,8,3,0,0,-5),
    "gold_200":("暖调生活 · Gold 200","暖色日光摄影，保留负片的色彩分离。","kodak_gold_200","kodak_ektacolor_edge",True,90,12,5,0,0,0),
    "day_250d":("电影日光 · Vision3 250D","电影负片经 2383 冲印，适合有层次的日光场景。","kodak_vision3_250d","kodak_2383",False,85,10,7,0,0,0),
    "night_500t":("电影夜色 · Vision3 500T","适合现场人造光与夜景，保留胶片冷暖关系。","kodak_vision3_500t","kodak_2383",False,85,13,8,0,0,0),
    "chrome_100":("清晰色彩 · Provia 100F","反转片直接扫描的鲜明色彩，不经过相纸。","fujifilm_provia_100f","kodak_portra_endura",False,80,5,0,0,0,0),
}


def patch(identifier):
    if not isinstance(identifier,str) or identifier not in PRESETS:
        raise ValueError("未知胶片预设")
    _,_,stock,paper,auto,amount,grain,halation,warmth,tint,contrast=PRESETS[identifier]
    result={**FILM_DEFAULTS,"film_enabled":True,"film_stock":stock,"film_paper":paper,
            "film_auto_paper":auto,"film_amount":float(amount),"film_grain":float(grain),
            "film_halation":float(halation),"film_print_warmth":float(warmth),
            "film_print_tint":float(tint),"film_contrast":float(contrast),
            "filter_style":"none","filter_amount":0.}
    return result


def catalog():
    return [{"id":name,"name":v[0],"description":v[1],"parameters":patch(name)}
            for name,v in PRESETS.items()]


def selected(params):
    for name in PRESETS:
        if all(params.get(key)==value for key,value in patch(name).items()):
            return name
    return None
