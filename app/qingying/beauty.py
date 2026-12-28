"""Adjustable portrait directions. No LUT, overall colour or camera controls.

These are master values in the same units as hand edits. Face shapes are
independent of the cosmetic palette. A direction never stores landmarks or
copies a face. Resolved recipe values stay valid if the catalog later changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from .portrait_specs import JAW_FLOW
from . import grooming


@dataclass(frozen=True)
class Look:
    name: str
    shape: str
    palette: str
    description: str


LOOKS={
    "signature":Look("精致写真","vline","rose","利落下颌、清透肤质和玫瑰唇。"),
    "petal":Look("元气幼态","round","peach","短下庭、圆眼和柔亮的苹果肌。"),
    "hero":Look("英气质感","strong","cocoa","眉峰上扬、长眼形和清晰下颌。"),
    "muse":Look("清冷骨相","long","mauve","纵向轮廓、平直眉眼和雾面光影。"),
    "velvet":Look("明艳港风","wing","rouge","挑眉、上扬眼尾和饱满深红唇。"),
    "veil":Look("珍珠柔光","oval","apricot","柔和椭圆轮廓、细腻肤光和杏色唇。"),
}
WOMEN_LOOKS=tuple(LOOKS)
MENS_LOOKS={
    "men_clear":Look("清爽本色","oval","groom_clear","均匀肤色，减淡痘印和反光，保留原唇与毛孔。"),
    "men_warm":Look("韩系清透","vline","groom_warm","整理侧颊与下颌，抬亮眼下，柔化面中阴影。"),
    "men_business":Look("商务精英","strong","groom_business","控制油光与眼袋，保留眉骨、胡须和下颌转折。"),
    "men_slate":Look("硬朗型格","strong","groom_slate","保留明暗分界、胡茬和粗细纹理，强调眉弓和颌角。"),
    "men_fashion":Look("冷峻时装","long","groom_fashion","拉开眼部层次和侧颊阴影，收束轮廓并保留主光。"),
    "men_soft":Look("温润肖像","oval","groom_soft","减轻眼下阴影与深纹，保留笑容、面颊和原有比例。"),
}
LOOKS.update(MENS_LOOKS)
AUTO_BY_SCENE={"cover":"signature","natural":"signature","campaign":"hero","bridal":"veil"}
SHAPES={
    "vline":("精致","收下颌与下巴宽度，轻提面颊。"),
    "round":("幼态","下庭略短，眼形更圆，保留面颊宽度。"),
    "strong":("英气","强化眉峰与外眼角，保留下颌棱角。"),
    "long":("清冷","脸型修长，眼形平直，鼻梁更窄。"),
    "wing":("猫系","上扬外眼角，增加眼宽和唇部饱满度。"),
    "oval":("鹅蛋","平衡额头与脸颊宽度，柔化下颌角。"),
}
# Positive eye/brow vertical offsets mean down, positive outer-eye tilt
# means upwards. Use coherent local displacements, never a target face.
_SHAPES={
 "vline":dict(face_slim=26,v_face=63,facial_lift=54,face_width=-13,jaw_width=-22,chin_width=-19,
              temple_width=20,cheekbone_width=-22,eye_size=30,eye_width=13,eye_outer=14,eye_tilt=11,
              nose_width=-31,nose_size=-12,nose_bridge=-17,lip_size=10,brow_angle=10,
              chin_length=-9,forehead_width=5,eye_spacing=-3),
 "round":dict(face_length=-31,face_width=6,face_slim=8,chin_length=-58,chin_width=19,
              forehead_height=32,forehead_width=11,temple_width=17,cheekbone_width=-9,
              v_face=17,facial_lift=23,jaw_width=-9,
              eye_size=45,eye_height=34,eye_width=-5,eye_vertical=17,eye_tilt=-18,lower_lid=32,
              eye_spacing=14,brow_height=-19,brow_angle=-22,brow_spacing=9,
              nose_size=-26,nose_length=-27,nose_width=-18,nose_bridge=-4,
              mouth_width=-24,mouth_vertical=-14,upper_lip=14,lower_lip=22,lip_size=18),
 "strong":dict(face_length=12,face_slim=9,face_width=-7,chin_width=28,chin_length=16,
               v_face=2,facial_lift=43,jaw_width=18,temple_width=12,cheekbone_width=5,
               eye_size=5,eye_width=36,eye_height=-11,eye_tilt=43,eye_outer=28,eye_inner=12,
               eye_spacing=-12,brow_height=20,brow_angle=57,brow_spacing=-20,
               nose_length=15,nose_size=5,nose_bridge=-5,nose_width=-6,
               mouth_width=26,lip_size=3,upper_lip=-5,lower_lip=4),
 "long":dict(face_length=21,face_width=-29,chin_length=30,forehead_height=7,face_slim=19,
             v_face=37,facial_lift=16,cheekbone_width=10,temple_width=-4,chin_width=-18,jaw_width=-13,
             eye_size=8,eye_width=40,eye_height=-15,eye_outer=28,eye_inner=7,eye_spacing=15,
             eye_tilt=12,brow_height=-4,brow_angle=-21,brow_spacing=18,
             nose_width=-30,nose_length=16,nose_bridge=-32,
             mouth_width=3,mouth_vertical=-11,lip_size=-5,upper_lip=12),
 "wing":dict(face_length=-8,face_width=-9,face_slim=22,chin_width=-22,chin_length=14,
             v_face=43,facial_lift=51,cheekbone_width=-4,jaw_width=-19,
             eye_size=22,eye_width=24,eye_outer=29,eye_tilt=61,eye_inner=12,lower_lid=5,
             brow_height=-30,brow_angle=49,brow_spacing=-8,
             nose_width=-23,nose_length=-6,nose_bridge=-18,
             mouth_width=15,upper_lip=29,lower_lip=23,lip_size=28),
 "oval":dict(face_width=-15,face_slim=18,face_length=1,forehead_height=10,
             forehead_width=17,temple_width=33,cheekbone_width=-29,
             v_face=25,facial_lift=22,jaw_width=-27,chin_width=6,chin_length=-12,
             eye_size=23,eye_width=9,eye_height=14,eye_tilt=-10,eye_outer=6,
             eye_spacing=4,brow_height=-9,brow_angle=9,nose_width=-21,nose_bridge=-12,nose_size=-7,
             mouth_width=-7,lip_size=10,lower_lip=9)
}
SHAPE_KEYS=tuple(sorted(set(JAW_FLOW).union(*(v.keys() for v in _SHAPES.values()))))
# Each scheme replaces the same controls, including values which become
# zero when changing between directions. Left/right trims stay independent.
VECTORS=MappingProxyType({name:MappingProxyType({k:row.get(k,0.) for k in SHAPE_KEYS})
                          for name,row in _SHAPES.items()})


@dataclass(frozen=True)
class Makeup:
    name: str
    shade: str
    tint: float
    light: float
    saturation: float
    blush: float
    rose: float
    brow: float
    eye: float


PALETTES={
    "rose":Makeup("玫瑰","rose",59,21,20,29,11,43,37),
    "peach":Makeup("蜜桃","peach",62,28,31,54,23,23,32),
    "cocoa":Makeup("裸棕","milktea",22,6,4,4,1,68,58),
    "mauve":Makeup("莓雾","berry",42,11,12,10,6,38,39),
    "rouge":Makeup("绯红","classic_red",78,9,43,36,12,63,54),
    "apricot":Makeup("柔杏","peach",52,22,17,22,8,30,26),
}
WOMEN_PALETTES=tuple(PALETTES)
PALETTES.update(grooming.PALETTES)
EYE_KEYS=("eye_shadow","eye_liner","lower_lid_light","brow_tone","brow_tail")
_EYE_LOOKS={
    "rose":(43.,55.,38.,8.,45.),
    "peach":(29.,37.,61.,28.,24.),
    "cocoa":(38.,68.,12.,-41.,79.),
    "mauve":(51.,36.,16.,-32.,44.),
    "rouge":(82.,87.,42.,19.,67.),
    "apricot":(24.,42.,41.,16.,32.),
}


def eye_patch(name,strength):
    if name in grooming.PALETTES:
        return grooming.eye_patch(name,strength)
    values=_EYE_LOOKS.get(name,(0.,)*len(EYE_KEYS))
    return {k:v*strength for k,v in zip(EYE_KEYS,values)}


MAKEUP_CHOICES=(("defined","搭配妆感"),("soft","淡妆"),("none","保留原妆"),
                *((k,v.name) for k,v in PALETTES.items()))
# Corrections relative to the measured portrait patch. Keep colour grading
# out of the direction: switching the same portrait never changes its set.
_LIGHT={
    "men_clear":dict(skin_detail=9,skin_smooth=3,skin_uniform=10,skin_redness=8,
                     skin_blemish=6,skin_shine=11,skin_gloss=-10,face_highlight=-7,
                     face_fill=5,under_eye=10,eye_white=-5,skin_sculpt=-5),
    "men_warm":dict(skin_detail=2,skin_smooth=9,skin_even=14,skin_uniform=6,
                    skin_shine=7,skin_texture=-4,skin_sculpt=-7,eye_bags=11,under_eye=15,
                    face_fill=12,face_shadow=-12,eye_brighten=5),
    "men_business":dict(skin_detail=9,skin_smooth=3,skin_redness=4,skin_shine=21,skin_gloss=-9,
                        skin_texture=6,skin_even=8,face_fill=6,under_eye=12,face_highlight=-9,
                        jaw_define=11,skin_sculpt=8,eye_brighten=4,teeth_whiten=7),
    "men_slate":dict(skin_detail=14,skin_smooth=-22,skin_even=-15,skin_uniform=-21,
                     skin_texture=27,skin_sculpt=26,skin_brighten=-9,skin_gloss=-15,
                     face_fill=-10,face_highlight=6,face_shadow=28,jaw_define=28,
                     eye_white=-12,eye_brighten=-8,under_eye=-12),
    "men_fashion":dict(skin_detail=11,skin_smooth=-9,skin_even=6,skin_uniform=-8,
                       skin_texture=17,skin_sculpt=18,skin_brighten=-4,skin_gloss=-11,
                       skin_shine=18,face_shadow=18,face_highlight=13,jaw_define=18,eye_white=-7),
    "men_soft":dict(skin_detail=8,skin_smooth=5,skin_even=6,skin_texture=2,skin_sculpt=-18,
                    skin_gloss=-9,skin_shine=10,face_highlight=-6,face_fill=19,under_eye=16,
                    face_shadow=-14,eye_bags=13,eye_lines=6,nasolabial=6,forehead_lines=4),
    "signature":dict(skin_detail=2,skin_texture=5,skin_gloss=6,skin_even=5,
                     face_highlight=5,skin_sculpt=11,eye_iris=-10),
    "petal":dict(skin_detail=-6,skin_smooth=7,skin_shine=-9,skin_gloss=17,skin_texture=-7,
                 skin_sculpt=-17,skin_brighten=4,face_fill=15,face_highlight=-13,face_shadow=-28,
                 jaw_define=-24,eye_catchlight=15,eye_brighten=12,eye_iris=9,under_eye=11),
    "hero":dict(skin_detail=12,skin_smooth=-25,skin_shine=10,skin_texture=21,skin_gloss=-17,
                skin_even=-20,skin_uniform=-17,skin_sculpt=34,skin_brighten=-6,
                face_fill=-10,face_highlight=25,face_shadow=31,jaw_define=34,eye_white=-8,
                eye_catchlight=-13,eye_brighten=-9,eye_iris=4,under_eye=-8,lip_lines=-10),
    "muse":dict(skin_detail=5,skin_smooth=-7,skin_redness=15,skin_yellow=9,skin_tone=-9,
                skin_gloss=-16,skin_texture=7,skin_sculpt=18,skin_shine=20,face_fill=-3,
                face_shadow=20,jaw_define=10,eye_catchlight=-11,face_highlight=8,skin_uniform=10),
    "velvet":dict(skin_detail=5,skin_smooth=-5,skin_redness=-8,skin_gloss=15,skin_texture=5,
                  skin_sculpt=21,skin_tone=9,face_fill=-6,face_shadow=21,face_highlight=21,
                  jaw_define=14,eye_iris=16,eye_catchlight=8,skin_shine=-8,lip_lines=16),
    "veil":dict(skin_detail=-4,skin_smooth=12,skin_texture=-5,skin_sculpt=-12,skin_even=12,
                skin_gloss=9,skin_uniform=13,skin_brighten=5,face_fill=11,face_highlight=-4,
                face_shadow=-17,jaw_define=-15,eye_catchlight=8,teeth_whiten=10,lip_lines=11),
}


def _valid(key,catalog,extra=()):
    return isinstance(key,str) and (key in catalog or key in extra)


def resolve(intent,look="auto",face_preset="follow",makeup="defined"):
    if not _valid(look,LOOKS,("auto",)):
        raise ValueError("没有该人像风格")
    if not _valid(face_preset,SHAPES,("follow","none")):
        raise ValueError("没有该脸型方案")
    if not _valid(makeup,PALETTES,("defined","soft","none")):
        raise ValueError("妆感设置无效")
    if look=="auto":
        look=AUTO_BY_SCENE.get(intent,"signature")
    profile=LOOKS[look]
    form=profile.shape if face_preset=="follow" else face_preset
    palette=profile.palette if makeup in ("defined","soft") else makeup
    return look,form,palette


def shape_gain(stats,amount):
    if not stats or not stats["shape_ok"]:
        return 0.
    pose=max(0.,min(1.,(.55-stats["yaw_proxy"])/.30))
    visible=1.-.46*min(1.,stats["occlusion_hint"]*13.)
    return amount*.01*pose*visible


def form_patch(form,stats,amount):
    if form=="none":
        return {k:0. for k in SHAPE_KEYS}
    if form not in VECTORS:
        raise ValueError("没有该脸型方案")
    gain=shape_gain(stats,amount)
    if not gain:
        return {k:0. for k in SHAPE_KEYS} if stats and stats["shape_ok"] else {}
    from .portrait_meter import adapt_form
    return adapt_form({k:round(v*gain,1) for k,v in VECTORS[form].items()},stats,form)


def cosmetic_patch(palette,amount,rose=0.):
    if palette=="none" or not amount:
        return dict(lip_tint=0.,lip_brighten=0.,lip_saturation=0.,blush=0.,skin_rose=0.,**eye_patch("none",0.))
    m=PALETTES[palette]
    return dict(lip_color=m.shade,lip_tint=m.tint*amount,lip_brighten=m.light*amount,
                lip_saturation=m.saturation*amount,blush=m.blush*amount,
                skin_rose=m.rose*(1.-.54*rose)*amount,**eye_patch(palette,amount))


def makeup_patch(palette,stats,strength):
    """Cosmetics alone, leaving all existing geometry and light untouched."""
    small=min(1.,stats["width_proxy"]/156.)
    usable=small*(1.-.43*min(1.,stats["occlusion_hint"]*13.))
    rose=max(0.,min(1.,(stats["red"]-.6*stats["yellow"]-3.)/9.))
    gain=strength*.01*usable
    if palette in grooming.PALETTES:
        return grooming.patch(palette,stats,gain,standalone=True)
    patch=cosmetic_patch(palette,gain,rose)
    if palette=="none" or not gain:
        patch.update(brow_define=0.,eye_detail=0.,lip_lines=0.,eye_catchlight=0.,eye_iris=0.)
    else:
        m=PALETTES[palette]
        patch.update(brow_define=m.brow*gain,eye_detail=m.eye*gain,
                     lip_lines=23*gain,eye_catchlight=32*gain,eye_iris=31*gain)
    return patch


def personalize(patch,stats,*,intent,look,face_preset,makeup,shape,emphasis,focused,room,rose,makeup_strength):
    name,form,palette=resolve(intent,look,face_preset,makeup)
    for k,delta in _LIGHT[name].items():
        strength=emphasis
        if k in ("face_fill","face_highlight","face_shadow","jaw_define"):
            strength*=focused
        elif k=="skin_brighten":
            strength*=room*focused
        patch[k]=patch.get(k,0.)+strength*delta
    gain=emphasis*makeup_strength*.01*(.55 if makeup=="soft" else 1.)
    if palette!="none":
        colors=PALETTES[palette]
        patch["brow_define"]=30.*emphasis+(colors.brow-30.)*gain
        patch["eye_detail"]=32.*emphasis+(colors.eye-32.)*gain
    patch.update(cosmetic_patch(palette,gain,rose))
    from .portrait_meter import modeling
    modeling(patch,stats,name,emphasis,makeup)
    if shape and form!="none" and stats["shape_ok"]:
        patch.update(form_patch(form,stats,shape))
    return patch


def catalog():
    """Stable metadata suitable for MCP and tool search."""
    return {"selection_modes":{"auto":"按全图方案固定风格","per_photo":"按各人光线、表情与妆感分别推荐"},
            "looks":[dict(id=k,family="men" if k in MENS_LOOKS else "women",**vars(v)) for k,v in LOOKS.items()],
            "face_presets":[{"id":k,"name":v[0],"description":v[1],"values":dict(VECTORS[k])}
                            for k,v in SHAPES.items()],
            "makeup":[dict(id=k,family="men" if k in grooming.PALETTES else "women",**vars(v),eye_controls=eye_patch(k,1.)) for k,v in PALETTES.items()]}


def recommend(intent,stats,*,median=.5,white=.0):
    """Choose from the same six presets the user can see and edit.

    Only current-frame illumination, expression and pigment are used. Selecting
    a particular look keeps that look stable across the entire selection.
    """
    def pick(key,reason):
        return {"id":key,"name":LOOKS[key].name,"reason":reason}
    if not stats:
        return pick("signature","没有可靠人脸，仅处理可用的画面分组。")
    if intent=="bridal":
        return pick("veil","浅色高调，留住肤光和白衣层次。")
    if intent=="campaign":
        return pick("hero","强调轮廓和光线方向，降低唇妆浓度。")
    lit=stats.get("skin",.54)
    tooth=stats.get("smile_gap",0.)
    ambient=stats.get("colour_lighting",0.)
    warm=stats.get("lip_yellow",13.)
    offset=stats.get("lip_offset",12.)
    saturation=stats.get("lip_density",30.)
    if stats.get("occluded_features"):
        return pick("hero","五官有遮挡，保留原妆和比例。")
    if ambient>.58 or stats.get("hard_side_light",0.)>.82:
        return pick("hero","侧光或彩光明显，突出原有明暗。")
    if white>.5 and median>.56 and stats.get("skin_peak",.8)>.82:
        return pick("veil","保留高光，柔化面部明暗过渡。")
    if saturation>39. and offset>19. and warm>8. and median<.58:
        return pick("velvet","保留原有浓唇，呼应眉峰与眼尾。")
    if offset<12. and (tooth>.08 or stats.get("eye_frame_risk",0.)>.48
                       or stats.get("jaw_ratio",.7)>.779 or lit<.40):
        return pick("hero","原妆对比低，保留肤质，突出眉眼。")
    if lit>.705 or (white>.83 and lit>.635):
        return pick("veil","肤色明亮，平衡颧骨和下颌轮廓。")
    if stats.get("shape_ok") and lit>.50 and (tooth>.10 or
            (stats.get("lower_ratio",.33)>.392 and stats.get("eye_ratio",.2)<.192)):
        return pick("petal","柔化下庭，提亮眼下与苹果肌。")
    if median<.245 and lit>.48 and stats.get("eye_frame_risk",0.)<.35:
        return pick("muse","暗背景衬托面部，突出明暗转折。")
    return pick("signature","均衡面中与下颌，保留原片气色。")
