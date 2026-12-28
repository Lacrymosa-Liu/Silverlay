"""A natural-looking, deliberate portrait finish, independent of global grade.

The photographer chooses treatment, shaping and makeup strength. This stage
does not make those choices for them or change geometry. It spends the skin
budget on local unevenness and shadows rather than a uniform diffuse glow.
"""
from __future__ import annotations


def ramp(x, lo, hi):
    f=max(0.,min(1.,(float(x)-lo)/(hi-lo)))
    return f*f*(3.-2.*f)


def polish(p,m,subject,strength,makeup):
    if not strength:
        return
    size=ramp(m.get("width_proxy",0),80,180)
    visibility=(1.-ramp(m.get("occlusion_hint",0),.025,.075))
    gain=strength/100.*size*visibility
    if gain<=.01:
        return
    def at(k,lo,hi):
        return ramp(m.get(k,0),lo,hi)
    def add(k,amount):
        if k in p:
            p[k]+=amount*gain
    def scale(keys,mul):
        for k in keys.split():
            if k in p:
                p[k]*=1.+(mul-1.)*gain
    # Recover a clean surface without masking facial volume or the original
    # key light. Avoid re-smoothing a face which is already low in texture.
    rough=at("uneven",.012,.042)
    redness=at("red_points",.003,.027)
    bright=at("skin_peak",.78,.96)
    side=at("hard_side_light",.25,.85)
    colour=at("colour_lighting",.25,.75)
    frame=at("eye_frame_risk",.22,.62)
    visible=(1.-frame)*(1.-at("hand_eyes",.12,.52))
    # Hair, makeup, geometry and global grades should not be inflated by the
    # surface finish. A strong shape can coexist with credible skin texture.
    add("skin_detail",13.)
    scale("skin_smooth skin_uniform",.67+.23*rough)
    scale("skin_even",.91+.15*rough)
    add("skin_blemish",16.*rough)
    add("skin_red_spots",21.*redness)
    add("skin_texture",5.*(1.-rough))
    scale("skin_gloss",.55)
    scale("skin_tone skin_yellow skin_rose",.76)
    # Face-local relief: improve fatigue and midface shadows rather than
    # artificially whitening the whole face. Leave the original light cue.
    room=(1.-bright)*(1.-colour)*(.52+.48*(1.-side))
    trough=at("tear_trough",4.,14.)*visible
    add("under_eye",(9.+18.*trough)*room*visible)
    add("eye_bags",9.*trough*room)
    add("midface_volume",12.*room)
    add("face_fill",9.*room)
    scale("face_highlight nose_light",1.-.28*bright)
    if subject.startswith("m_"):
        # Maintain beard, stronger brow and cheek contrast. Users wanting a
        # more polished look can select m_pop rather than reducing strength.
        add("brow_define",7.*visible)
        scale("skin_gloss lip_brighten skin_rose blush",.50)
        if subject not in ("m_pop",):
            add("skin_detail",5.)
    if makeup in ("defined","soft"):
        scale("eye_white eye_catchlight",.83)
        scale("lip_tint lip_saturation",.85)
