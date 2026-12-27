"""Share the exposure budget on a very clean complexion under a bright key.

Measurements are from the ungraded photographic source. The interpretation is
deliberately narrow. A blur, sparse blemishes or skin brightness alone are not
evidence of prior retouch. Only suggested sliders may be affected here.
"""
from __future__ import annotations


def _ramp(v,a,b):
    t=max(0.,min(1.,(v-a)/(b-a)))
    return t*t*(3.-2.*t)


def evidence(stats):
    if not stats or not {"dot_density","micro_noise","uneven","skin","width_proxy"}<=stats.keys():
        return 0.
    def at(k,a,b):
        return _ramp(stats.get(k,0.),a,b)
    clear=1.-at("dot_density",12.,32.)
    calm=1.-at("uneven",.014,.021)
    detail=1.-at("micro_noise",.27,.56)
    clean=clear*calm*detail*(1.-at("red_dots",.8,4.))
    confidence=(at("width_proxy",145.,218.)*at("skin",.42,.60)*
                (1.-at("face_overexposed",.08,.50))*(1.-at("colour_lighting",.22,.72))*
                (1.-at("light_pattern",.28,.72))*(1.-at("eye_frame_risk",.24,.66)))
    if stats.get("occluded_features") or stats.get("cut_face"):
        return 0.
    return _ramp(clean*confidence,.14,.90)


def balance(p,stats,look,makeup,subject):
    """Preserve remaining local contrast, high-key lips and tooth gradation."""
    quality=evidence(stats)
    if not quality:
        return
    stats["smooth_surface"]=quality
    # Captured coverage and microcontrast are both scarce. Preserve pores,
    # temporary red blemish correction, brow structure and directional shaping.
    def limit(keys,amount):
        for k in keys.split():
            if k in p:
                p[k]*=1.-amount
    surface=quality*(.73 if look in ("petal","veil") else 1.)
    if "skin_detail" in p:
        p["skin_detail"]+=max(0.,96.-p["skin_detail"])*surface
    limit("skin_smooth skin_uniform skin_even",.59*surface)
    limit("skin_gloss",.78*surface)
    limit("skin_shine",.41*surface)
    limit("skin_blemish skin_dark_spots",.25*surface)
    limit("skin_brighten midface_volume face_fill face_highlight nose_light",.45*surface)
    limit("skin_tone skin_yellow",.27*surface)
    # Do not change a group photograph's global settings on account of one
    # person's texture. Only a single-person portrait may adjust the key.
    solo=not stats.get("multiple_faces")
    if solo:
        limit("bloom complexion subject_exposure",.60*surface)
        limit("skin_chroma skin_clarity_tone",.47*surface)
        if stats.get("smile_gap",0.)>.06:
            whites=_ramp(stats.get("teeth_light",0.),82.,92.)*surface
            limit("contrast whites teeth_whiten",.60*whites)
            if p.get("highlights",0.)<0. and whites:
                p["highlights"]=max(-100.,p["highlights"]-6.*whites)
    # With little native contrast between skin and lip pigment, a rose
    # tint, lip brightening and the key can add up to a bright pink wash.
    # Honour a chosen palette or pronounced red lip in full.
    if (makeup in ("defined","soft") and subject=="auto"
            and look in ("signature","hero","muse","veil")
            and "lip_offset" in stats and "lip_luma" in stats):
        plain=1.-_ramp(stats["lip_offset"],12.,20.)
        risk=max(_ramp(stats["lip_luma"],40.,57.),stats.get("hard_side_light",0.))
        gain=quality*plain*risk
        if gain>.01:
            stats["lip_light_guard"]=gain
            limit("lip_tint lip_brighten lip_saturation",.82*gain)
            limit("lip_lines blush skin_rose",.52*gain)
