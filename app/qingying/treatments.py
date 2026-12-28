"""A photographer's per-person direction, independent of the colour grade.

An automatic recommendation is computed for the current frame. Manual choices
take precedence and remain attached to an individual person's settings.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Approach:
    name:str
    tip:str
    suggestion:str
    # jaw, eyes, nose, expression, lift (deltas relative to the user's face)
    morph:tuple[float,...]
    # texture preservation, smoothing, glow, foundation colour, line relief,
    # eye/brow contrast, sculpting, cosmetic density and optical highlights
    finish:tuple[float,...]
    palette:str="defined"


APPROACHES={
 "auto":Approach("智能分型","逐人推荐女士或男士方向，判断不稳时按可见分区自适应修饰。","auto",
                 (1,1,1,1,1),(1,1,1,1,1,1,1,1,1)),
 "f_auto":Approach("女士 · 随片推荐","在女士风格中按妆感、用光、比例与表情选择。","auto",
                 (1,1,1,1,1),(1,1,1,1,1,1,1,1,1)),
 "m_auto":Approach("男士 · 随片推荐","在男士风格中按质感、光位、反光与表情选择。","auto",
                 (.64,.53,.63,.36,.64),(1.12,.75,.53,.61,.75,1.,.94,.15,.89)),
 "adaptive":Approach("自适应 · 原妆保留","按原片的分区光色、妆容、纹理和可见度独立修饰。","auto",
                 (.25,.18,.22,.18,.35),(1.20,.68,.40,.58,.77,.92,.65,0.,.75),"none"),
 "original":Approach("原生质感","保留肌理、雀斑和妆面，重点修饰临时瑕疵。","signature",
                 (.53,.26,.40,.27,.42),(1.31,.49,.57,.48,.55,.91,.74,0,.82),"none"),
 "f_soft":Approach("女士 · 清透甜美","柔化面中阴影，保留面颊宽度，提亮卧蚕。","petal",
                 (.78,1.08,.88,1.08,.93),(.94,1.01,1.13,.90,.99,1.05,.63,.79,1.09)),
 "f_polished":Approach("女士 · 精致上镜","整理颧弓到下颌的过渡，突出眼神和唇峰。","signature",
                 (1.17,1.07,1.08,.92,1.14),(1.,.96,1.04,1.02,1.03,1.15,1.06,1.,1.03)),
 "f_glam":Approach("女士 · 明艳立体","保留原有唇形，加强眼尾与侧颊明暗。","velvet",
                 (.98,1.02,1.02,.77,1.09),(1.09,.83,.94,.86,.93,1.2,1.23,1.08,1.04)),
 "f_business":Approach("女士 · 知性职业","控制额头反光，整洁眉眼，保留自然轮廓。","muse",
                 (.79,.53,.71,.44,.82),(1.11,.78,.61,.73,.89,1.09,.90,.53,.87)),
 "f_classic":Approach("女士 · 优雅熟龄","减轻眼下疲态与深纹，保留笑纹和面颊体积。","veil",
                 (.48,.29,.39,.28,.81),(1.13,.68,.71,.57,1.22,.82,.54,.50,.73)),
 "m_fresh":Approach("男士 · 清爽自然","适度控油和淡痘，留住眉毛、毛孔和原唇色。","men_clear",
                 (.67,.39,.59,.26,.72),(1.13,.76,.45,.54,.63,.95,.79,0.,.85),"none"),
 "m_pop":Approach("男士 · 韩系上镜","适度收整下颌，强化眉峰和眼宽，提亮面中。","men_warm",
                 (1.02,.76,.91,.53,.94),(1.02,.89,.80,.76,.76,1.09,1.03,.26,1.06)),
 "m_business":Approach("男士 · 商务肖像","改善眼袋与眉眼层次，保留下颌棱角和胡须。","men_business",
                 (.39,.31,.50,.23,.59),(1.19,.68,.30,.45,.92,1.13,1.05,0.,.74),"none"),
 "m_defined":Approach("男士 · 硬朗型格","保留胡茬和皮肤颗粒，突出眉骨与下颌转折。","men_slate",
                 (.27,.38,.31,.14,.48),(1.33,.39,.34,.21,.48,1.23,1.39,0.,.67),"none"),
 "m_classic":Approach("男士 · 沉稳熟龄","保留面部比例、胡须和笑纹，适度改善眼下暗沉。","men_soft",
                 (.25,.15,.26,.13,.43),(1.21,.55,.29,.35,.97,.86,.74,0.,.69),"none"),
}
# Old recipe IDs remain readable, but no longer offer or invoke the old
# fixed generic look. New automatic and explicit choices use adaptive.
APPROACHES["natural_general"]=APPROACHES["adaptive"]
APPROACHES["neutral"]=APPROACHES["adaptive"]
CHOICES=tuple((k,v.name) for k,v in APPROACHES.items() if k not in ("natural_general","neutral"))


def get(key):
    if not isinstance(key,str) or key not in APPROACHES:
        raise ValueError("未识别的人物处理方式")
    return APPROACHES[key]


def suggest(key,automatic):
    profile=get(key)
    if profile.suggestion=="auto":
        return automatic
    from .beauty import LOOKS
    k=profile.suggestion
    return {"id":k,"name":LOOKS[k].name,"reason":profile.tip}


def apply(p,stats,key,*,makeup,emphasis):
    """Tune only scopes already requested. No global grade or pose fields."""
    if key in ("auto","f_auto"):
        return
    profile=get(key)
    texture,smooth,glow,tone,lines,eyes,sculpt,paint,shine=profile.finish
    def scale(keys,k):
        for name in keys.split():
            if name in p:
                p[name]*=k
    def amount(name,value):
        if name in p:
            p[name]=value*emphasis
    scale("skin_detail",.73+.27*texture)
    scale("skin_texture",texture)
    scale("skin_smooth skin_uniform skin_even",smooth)
    scale("skin_gloss",glow)
    scale("skin_brighten skin_tone skin_redness skin_yellow body_tone body_brighten",tone)
    scale("eye_bags under_eye forehead_lines eye_lines mouth_lines nasolabial",lines)
    scale("brow_define eye_detail eye_iris eye_brighten",eyes)
    scale("face_shadow jaw_define edge_contour orbital_depth nose_light skin_sculpt",sculpt)
    scale("midface_volume face_highlight",shine)
    if makeup in ("defined","soft","none"):
        scale("lip_tint lip_brighten lip_saturation skin_rose blush eye_shadow eye_liner "
              "lower_lid_light brow_tone brow_tail",paint)
    if key in ("m_business","m_classic","m_defined"):
        amount("skin_detail",98.)
        amount("skin_texture",40 if key=="m_defined" else 26)
        amount("eye_bags",52 if key!="m_defined" else 24)
        amount("brow_define",68 if key!="m_classic" else 46)
        amount("skin_blemish",35 if key!="m_defined" else 20)
        amount("skin_dark_spots",12 if key=="m_business" else 5)
        amount("skin_red_spots",63)
        scale("face_fill",.54 if key=="m_defined" else .85)
        scale("eye_white eye_iris eye_catchlight",.68)
        scale("skin_shine",.60 if key=="m_defined" else .90)
        amount("freckle_guard",100.)
    if key.startswith("m_") or key=="original":
        # The full-frame grade is shared in group portraits. Limit semantic
        # complexion lift for a single sitter who has requested less makeup.
        if not stats.get("multiple_faces"):
            t={"m_fresh":.52,"m_pop":.70,"original":.32}.get(key,.24)
            scale("complexion skin_chroma skin_clarity_tone",t)
            scale("subject_exposure",.71+.29*t)
            scale("bloom",.47+.53*t)
        if key=="m_pop" and makeup in ("defined","soft"):
            scale("lip_tint lip_saturation skin_rose blush",.23)
            scale("lip_brighten",.50)
            scale("eye_liner",1.32)
            scale("eye_detail",1.10)
        if key=="m_defined":
            scale("brow_define",1.12)
            scale("skin_redness",1.36)
        if key=="m_business":
            scale("skin_blemish",1.33)
            scale("under_eye skin_red_spots",1.23)
            scale("skin_even",1.14)
    if key in ("m_fresh","m_pop"):
        amount("skin_red_spots",92)
        amount("brow_define",51)
        scale("under_eye",1.15)
        scale("face_fill",.91 if key=="m_fresh" else 1.04)
        scale("skin_dark_spots",.62)
    if key in ("f_classic","m_classic"):
        amount("freckle_guard",100)
        amount("skin_detail",95)
        amount("under_eye",54)
        amount("skin_dark_spots",19 if key=="f_classic" else 10)
        amount("midface_volume",57 if key=="f_classic" else 34)
        amount("skin_texture",19 if key=="f_classic" else 30)
        scale("mouth_lines eye_lines forehead_lines nasolabial",.68)
        scale("eye_white eye_catchlight",.8)
    if key=="f_business":
        scale("skin_shine",1.15)
        amount("midface_volume",48)
    if key=="f_polished":
        amount("brow_define",54)
        amount("skin_red_spots",85)
        scale("midface_volume",1.08)
    if key=="original":
        amount("skin_detail",97)
        amount("skin_texture",23)
        amount("skin_dark_spots",0)
        amount("freckle_guard",100)
        scale("skin_blemish",.42)
        scale("skin_even skin_uniform",.68)


def catalog():
    return [dict(id=k,name=t.name,description=t.tip,look=t.suggestion,
                 preserves_makeup=t.palette=="none") for k,t in APPROACHES.items() if k not in ("natural_general","neutral")]


def _ramp(v,lo,hi):
    x=max(0.,min(1.,(v-lo)/(hi-lo)))
    return x*x*(3.-2.*x)


def refine_light(p,m,key,strength):
    """Finish a requested treatment in the residual range left by source protection.

    The signed difference comes from the two cheeks in the eye-aligned CIE Lab
    frame. Moving the key toward the dimmer side is a smaller intervention than
    lifting the whole picture. This is only applied to a proposed slider patch.
    """
    if key not in ("m_business","m_defined","m_pop") or not m or not strength:
        return
    if any(m.get(k) for k in ("occluded_features","cut_face","cut_eyes","cut_mouth")):
        return
    gain=(min(1.,strength/92.)*_ramp(m.get("width_proxy",0.),74.,156.)
          *(1.-_ramp(m.get("occlusion_hint",0.),.023,.06))
          *(1.-_ramp(m.get("colour_lighting",0.),.43,.83))
          *(1.-_ramp(m.get("face_overexposed",0.),.08,.35))
          *(1.-.70*m.get("light_pattern",0.)))
    if gain<.045:
        return
    side=m.get("key_difference",0.)
    side_power=m.get("hard_side_light",0.)
    skin=m.get("skin",.52)
    peak=m.get("skin_peak",.70)
    trough=_ramp(m.get("tear_trough",0.),5.,14.)
    # The lower edge of a lens is easily mistaken for a tear trough.
    exposed=(1.-_ramp(m.get("eye_frame_risk",0.),.25,.51))
    visible=max(m.get("eye_visibility_left",1.),m.get("eye_visibility_right",1.))
    exposed*=visible*(1.-_ramp(m.get("hand_eyes",0.),.08,.49))
    trough*=exposed
    relief=(1.-_ramp(m.get("yaw_proxy",0.),.25,.62))*(1.-_ramp(m.get("hand_jaw",0.),.22,.92))
    residual=_ramp(skin,.20,.385)*(1.-_ramp(skin,.69,.82))
    def add(k,delta):
        if k in p and p[k]:
            p[k]+=delta*gain
    def fade(keys,reduction):
        for k in keys.split():
            if k in p:
                p[k]*=1.-gain*reduction
    def fill(ratio,limit,activity):
        delta=max(-limit,min(limit,-side*ratio))*gain*activity*relief
        if abs(delta)>=.6:
            p["face_key"]=delta
    if key=="m_business":
        # Require actual highlights and cheek separation before interpreting
        # low skin luminance as a shadow. Uniformly dark skin is not a cue.
        low=(_ramp(.59-skin,.015,.22)*_ramp(.86-peak,.04,.22)
             *_ramp(peak,.395,.57)*_ramp(abs(side),3.,15.)*residual)
        hot=_ramp(peak,.804,.93)*_ramp(skin,.47,.67)
        spots=_ramp(m.get("red_points",0.),.009,.032)*low
        add("face_fill",25.*low)
        fill(.76,18.,low)
        if not m.get("multiple_faces"):
            add("complexion",12.*low)
            add("subject_exposure",.055*low)
        add("midface_volume",18.*max(low,trough))
        add("skin_red_spots",25.*spots)
        add("skin_blemish",20.*spots*(1.-m.get("repeated_texture",0.)))
        add("skin_shine",34.*hot)
        fade("face_highlight",.56*hot)
        fade("nose_light",.65*hot)
        fade("orbital_depth",.49*trough)
        add("under_eye",15.*trough)
    elif key=="m_defined":
        coarse=_ramp(m.get("micro_noise",0.),.24,.52)
        density=max(trough,.52*side_power)
        fade("orbital_depth",.48*density)
        fade("skin_sculpt",.21*density)
        fade("nose_light",.43*density)
        fade("brow_define",.24*density)
        fade("skin_texture",.31*coarse)
        add("under_eye",20.*trough)
        add("face_fill",8.*density*residual)
        fill(.47,12.,density)
        add("midface_volume",14.*density)
    else:
        # In a polished headshot texture may already be scarce. Do not
        # trade away the remaining detail to get brighter highlights.
        clean=_ramp(.022-m.get("uneven",.022),.002,.010)*_ramp(skin,.48,.61)
        fade("skin_smooth",.48*clean)
        fade("skin_even",.34*clean)
        fade("skin_uniform",.40*clean)
        if not m.get("multiple_faces"):
            fade("complexion",.45*clean)
        fade("skin_tone",.22*clean)
        fade("skin_shine",.27*clean)
        fade("orbital_depth",.42*clean)
        fade("nose_light",.50*clean)
        fade("edge_contour",.26*clean)
        fill(.59,27.,side_power)
        add("face_fill",15.*side_power*residual)
        add("midface_volume",13.*side_power)
