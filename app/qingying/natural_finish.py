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

# Deliberate photographic direction: non-generative editable controls, not a
# stronger "keep every ratio" solver. At higher shaping strength the operator
# asks for an appreciable creative change. These directions remain independent
# of the overall finish slider and apply only to sufficiently localized faces.
_SCULPT={
    "feminine":{"face_slim":61,"face_width":-22,"jaw_width":-34,"v_face":53,"chin_width":-18,
                "chin_length":-22,"face_length":-18,"eye_size":45,"eye_width":13,"eye_height":20,
                "mouth_width":10,"nose_width":-31,"nose_bridge":19,"facial_lift":35,"cheekbone_width":-13},
    "masculine":{"face_slim":33,"face_width":-13,"jaw_width":-12,"v_face":18,"chin_width":0,
                 "chin_length":-9,"eye_size":27,"eye_width":15,"eye_height":9,"nose_width":-21,
                 "nose_bridge":18,"facial_lift":21,"cheekbone_width":-6},
    "neutral":{"face_slim":36,"face_width":-15,"jaw_width":-22,"v_face":26,"chin_width":-10,
               "chin_length":-12,"face_length":-10,"eye_size":27,"eye_width":10,"eye_height":10,
               "nose_width":-19,"nose_bridge":12,"facial_lift":20,"cheekbone_width":-8},
}

def _family(subject,look):
    if subject.startswith("m_") or look.startswith("men_"):
        return "masculine"
    if subject.startswith("f_") or (subject=="auto" and not look.startswith("men_")):
        return "feminine"
    return "neutral"


def artistic_finish(p,m,subject,look,form,strength,shape,*,makeup,
                     include_light,include_scene,makeup_strength=100.):
    """Substantial, opt-in by high intensity; use the source pose and style.

    Strong sculpting has a different objective from small measured correction.
    Preserve the original low-strength direction and expose every new value as
    an editable slider. Never inject a second preset or hidden image transform.
    """
    if not m or not strength or subject=="original":
        return False
    size=ramp(m.get("width_proxy",0),85,165)
    occlusion=1.-ramp(m.get("occlusion_hint",0),.025,.075)
    confidence=size*occlusion
    k=ramp(strength,48,96)*confidence
    gender=_family(subject,look)
    men=gender=="masculine"
    direction=subject
    if subject in ("auto","f_auto","m_auto"):
        direction={"petal":"f_soft","velvet":"f_glam","hero":"f_glam","muse":"f_business",
                   "veil":"f_soft","signature":"f_polished","men_clear":"m_fresh",
                   "men_warm":"m_pop","men_business":"m_business","men_slate":"m_defined",
                   "men_fashion":"m_pop","men_soft":"m_classic"}.get(look,subject)
    mature=direction in ("m_classic","f_classic")
    peak=m.get("skin_peak",.75);mid=m.get("skin",.55)
    headroom=1.-.78*ramp(peak,.76,.96)
    color_room=1.-.68*ramp(m.get("colour_lighting",0),.35,.82)
    local_room=headroom*color_room
    # Portrait treatment at 95–100 should do more than change a few slider
    # points. Focus surface corrections in the existing face/skin masks;
    # balance strong light with the scene's highlight headroom.
    target={"skin_detail":84,"skin_smooth":61,"skin_even":76,"skin_uniform":69,
            "skin_blemish":85,"skin_red_spots":88,"skin_dark_spots":32,
            "skin_texture":15,"skin_gloss":9,"skin_shine":45,
            "skin_brighten":29*local_room,"face_fill":51*local_room,
            "face_highlight":43*local_room,"midface_volume":70*local_room,
            "face_shadow":33,"jaw_define":39,"under_eye":83,"eye_bags":76,
            "skin_yellow":32*color_room,"eye_detail":43,"eye_brighten":32,
            "brow_define":49,"teeth_whiten":46}
    if men:
        target.update(skin_detail=94,skin_smooth=46,skin_uniform=58,skin_even=68,
                      skin_gloss=3,skin_texture=24,skin_brighten=12*local_room,
                      face_fill=40*local_room,face_shadow=49,jaw_define=60,
                      face_highlight=46*local_room,brow_define=66)
    if direction=="f_soft":
        target.update(skin_smooth=64,skin_detail=82,skin_gloss=16,
                      face_shadow=17,midface_volume=78*local_room,eye_brighten=43,eye_detail=34,
                      jaw_define=20,brow_define=36)
    elif direction=="f_glam":
        target.update(skin_smooth=48,skin_detail=92,face_shadow=52,face_highlight=58*local_room,
                      jaw_define=49,brow_define=63,eye_detail=56,midface_volume=47*local_room,
                      skin_brighten=19*local_room,face_fill=36*local_room,skin_gloss=5)
    elif direction=="f_business":
        target.update(skin_detail=91,skin_smooth=52,skin_shine=64,skin_texture=19,brow_define=56,
                      face_fill=43*local_room,face_highlight=32*local_room,jaw_define=41,
                      eye_detail=43,skin_gloss=4)
    elif direction=="m_defined":
        target.update(skin_detail=98,skin_smooth=30,skin_texture=38,face_shadow=62,jaw_define=74,
                      skin_brighten=5*local_room,face_fill=25*local_room,brow_define=73)
    elif direction=="m_business":
        target.update(skin_detail=96,skin_smooth=38,skin_shine=63,skin_texture=28,eye_bags=83,
                      face_fill=45*local_room,brow_define=63,jaw_define=61,skin_gloss=1)
    elif direction=="m_fresh":
        target.update(skin_detail=92,skin_smooth=49,skin_red_spots=95,skin_even=73,
                      face_shadow=34,jaw_define=42,brow_define=52)
    if mature:
        target.update(skin_smooth=56,skin_even=72,skin_wrinkles=74,eye_bags=90,
                      under_eye=89,nasolabial=62,forehead_lines=62,eye_lines=62,
                      face_shadow=18,jaw_define=27)
    if makeup!="none" and makeup_strength>0:
        # Respect both the selected palette and its independent strength.
        paint=makeup_strength/100.*(.55 if makeup=="soft" else 1.)
        if "skin_rose" in p and not men:target["skin_rose"]=max(p["skin_rose"],14*local_room*paint)
        if "lip_saturation" in p and not men:
            target["lip_saturation"]=max(p["lip_saturation"],(46. if direction=="f_glam" else 15. if direction=="f_business" else 24.)*paint)
        if "lip_tint" in p and not men and direction=="f_glam":
            target["lip_tint"]=max(p["lip_tint"],42.*paint)
    blocked=m.get("occluded_features") or m.get("cut_eyes")
    eye_visibility=(0. if blocked else max(m.get("eye_visibility_left",1.),m.get("eye_visibility_right",1.)))
    eyes=eye_visibility*(1.-ramp(m.get("hand_eyes",0),.1,.56))*(1.-ramp(m.get("eye_frame_risk",0),.30,.68))
    for name,value in target.items():
        if name not in p:continue
        mix=k
        if name in ("under_eye","eye_bags","eye_detail","eye_brighten","eye_lines","brow_define"):
            mix*=eyes
        if name in ("teeth_whiten","nasolabial") and (m.get("cut_mouth") or m.get("occluded_features") or m.get("hand_lips",0.)>.76):
            mix=0.
        p[name]+=mix*(value-p[name])
    # Explicit global options are separate. Never force background or a
    # secondary color look in portrait-only mode; do not alter group-wide
    # exposure based on the selected person.
    if include_light and not m.get("multiple_faces"):
        global_mix=k*color_room
        goals={"exposure":max(0.,min(.15,(.69-mid)*.75)),
               "highlights":-(9+22*ramp(peak,.76,.95)),
               "shadows":12.,"contrast":5.,"vibrance":9.,
               "temperature":-6. if m.get("yellow",0)>18 else -1.}
        # The optional color section makes the photographic directions
        # distinct. The portrait-only section above remains independent.
        bright_room=1.-ramp(peak,.78,.96)
        color_goals={
            "f_soft":{"contrast":-7.,"black":4.,"shadows":17.,"vibrance":4.,"saturation":-8.,"tint":6.,
                      "exposure":.20*bright_room,"temperature":2.},
            "f_glam":{"contrast":18.,"black":-8.,"shadows":1.,"vibrance":12.,"saturation":5.,"tint":3.,
                      "exposure":.035*bright_room,"temperature":-2.},
            "f_business":{"contrast":9.,"black":-3.,"shadows":6.,"vibrance":3.,"saturation":-14.,
                          "exposure":.09*bright_room,"temperature":-5.},
            "m_fresh":{"contrast":3.,"shadows":15.,"vibrance":10.,"saturation":2.,"temperature":-4.},
            "m_pop":{"contrast":-3.,"black":2.,"shadows":16.,"vibrance":3.,"saturation":-7.,
                     "exposure":.16*bright_room,"temperature":-6.},
            "m_business":{"contrast":13.,"black":-5.,"shadows":5.,"vibrance":3.,"saturation":-13.,
                          "exposure":.06*bright_room,"temperature":-1.},
            "m_defined":{"contrast":18.,"black":-7.,"shadows":-2.,"vibrance":2.,"saturation":-16.,
                         "exposure":0.,"temperature":-4.,"clarity":8.},
        }
        goals.update(color_goals.get(direction,{}))
        if "black" in goals:goals["blacks"]=goals.pop("black")
        for name,value in goals.items():
            p[name]=p.get(name,0.)+global_mix*(value-p.get(name,0.))
    if include_scene and not m.get("multiple_faces"):
        # Use semantic scene correction only when requested. Local portrait
        # sliders remain independent, and the scene's brightest skin guides
        # the total exposure budget. Never automatically re-grade background.
        p.update(complexion=(16 if men else 42)*k*local_room,
                 subject_exposure=(.10 if men else .18)*k*local_room,
                 skin_clarity_tone=-12*k*color_room,skin_chroma=-6*k*color_room)
    # Test observed profile geometry rather than treating any yaw as a hard
    # stop. On partial/cropped geometry, use the existing low-impact solution.
    eligible=(form!="none" and shape>35 and m.get("width_proxy",0)>=105
              and m.get("yaw_proxy",1.)<.69 and m.get("roll_proxy",1.)<.60
              and not any(m.get(x) for x in ("cut_face","cut_eyes","cut_mouth","occluded_features"))
              and m.get("hand_jaw",0.)<.44 and m.get("hand_lips",0.)<.65
              and m.get("hand_eyes",0.)<.48)
    if not eligible:
        return False
    profile=_SCULPT[gender].copy()
    # Keep the visual vocabulary of the selected direction: the sharper
    # jaw or round-cheek treatment should not become the same V-shaped face.
    if form=="strong":
        profile["jaw_width"]*=.27; profile["v_face"]*=.32
        profile["eye_height"]*=.55;profile["chin_width"]=max(0,profile["chin_width"])
    elif form=="round":
        profile["face_width"]*=.65;profile["jaw_width"]*=.70
        profile["v_face"]*=.48;profile["chin_width"]*=.55
    elif form=="long":
        profile["face_length"]*=.50
    if direction=="f_soft":
        profile["v_face"]*=.66;profile["jaw_width"]*=.72
        profile["face_width"]*=.74;profile["eye_height"]*=1.25;profile["eye_size"]*=1.08
    elif direction=="f_glam":
        profile["eye_height"]*=.66;profile["eye_width"]*=1.45
        profile["eye_outer"]=19;profile["brow_angle"]=16
        profile["face_length"]*=.62;profile["cheekbone_width"]*=.66
    elif direction=="f_business":
        profile["eye_size"]*=.69;profile["eye_height"]*=.54
        profile["v_face"]*=.74;profile["nose_width"]*=.75
    elif direction in ("m_defined","m_business"):
        profile["jaw_width"]=max(0.,profile["jaw_width"])
        profile["v_face"]*=.44;profile["eye_size"]*=.62
        profile["eye_width"]*=1.12
    elif direction=="m_fresh":
        profile["v_face"]*=.81;profile["eye_size"]*=.90
        profile["face_slim"]*=.82
    if mature:
        profile={a:v*.78 for a,v in profile.items()}
    yaw=m.get("yaw_proxy",0.)
    pose=1.-.38*ramp(yaw,.27,.66)
    pose*=1.-.37*ramp(m.get("contour_contact",0.),.12,.70)
    geometry_gain=ramp(shape,35,76)*confidence
    amount=shape/94.
    for name,value in profile.items():
        mix=geometry_gain
        if name.startswith("eye_"):
            mix*=eyes
        if name=="mouth_width":
            mix*=1.-.6*ramp(m.get("smile_gap",0.),.12,.30)
        old=p.get(name,0.)
        p[name]=old+mix*(value*pose*amount-old)
    return geometry_gain>.005
