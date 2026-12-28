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
    "masculine":{"face_slim":13,"face_width":-3,"jaw_width":-3,"v_face":7,"chin_width":0,
                 "chin_length":-3,"eye_size":10,"eye_width":6,"eye_height":4,"nose_width":-8,
                 "nose_bridge":10,"facial_lift":15,"cheekbone_width":0},
    "neutral":{"face_slim":8,"face_width":0,"jaw_width":-1,"v_face":2,"chin_width":0,
               "chin_length":-2,"face_length":0,"eye_size":5,"eye_width":3,"eye_height":2,
               "nose_width":-5,"nose_bridge":7,"facial_lift":11,"cheekbone_width":0},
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
    if direction=="m_pop":
        # East-Asian contemporary studio/youth presentation is an explicit
        # creative direction, not an ethnicity classifier. Avoid imposing
        # heavy beard/brow modelling or uniformly whitening skin. Smooth the
        # transitions and refine the silhouette, retain lips and eye definition.
        pale=ramp(mid,.69,.79)
        target.update(skin_detail=87+7*pale,skin_smooth=60-25*pale,
                      skin_even=77,skin_uniform=63-13*pale,skin_texture=14+7*pale,
                      skin_gloss=7-4*pale,skin_shine=47,
                      skin_brighten=18*local_room*(1.-pale),
                      face_fill=55*local_room*(1.-.60*pale),midface_volume=65*local_room,
                      face_shadow=25,jaw_define=36,face_highlight=34*local_room,
                      under_eye=84,eye_bags=76,brow_define=47,eye_detail=48,
                      eye_brighten=36,skin_yellow=(8+32*ramp(m.get("yellow",0),14,36))*color_room)
    if direction=="f_polished" and peak>.86:
        # Bright outdoor portraits need selective definition, not more global
        # whitening. Keep the existing accepted normal-light portraits intact.
        vivid_high=ramp(peak,.86,.95)
        target["skin_even"]+=6*vivid_high
        target["skin_uniform"]+=5*vivid_high
        target["skin_yellow"]+=22*vivid_high
        target["under_eye"]+=7*vivid_high
        target["skin_red_spots"]+=6*vivid_high
        target["face_shadow"]+=11*vivid_high
        target["jaw_define"]+=12*vivid_high
        target["eye_detail"]+=9*vivid_high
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
        target.update(skin_detail=93,skin_smooth=44,skin_shine=63,skin_texture=24,eye_bags=84,
                      face_fill=40*local_room,brow_define=53,jaw_define=44,face_shadow=36,
                      skin_gloss=1,skin_yellow=(10+18*ramp(m.get("yellow",0),16,32))*color_room)
    elif direction=="m_fresh":
        target.update(skin_detail=90,skin_smooth=53,skin_red_spots=95,skin_even=76,
                      skin_uniform=65,face_shadow=27,jaw_define=34,brow_define=48,
                      skin_brighten=17*local_room*(1.-ramp(mid,.69,.79)))
    if mature:
        target.update(skin_smooth=56,skin_even=72,skin_wrinkles=74,eye_bags=90,
                      under_eye=89,nasolabial=62,forehead_lines=62,eye_lines=62,
                      face_shadow=18,jaw_define=27)
    if men:
        # Grooming defaults retain the natural lip colour and cheek bone.
        # A user can still apply an independent custom makeup recipe.
        for name,factor in (("lip_tint",.18),("lip_saturation",.22),
                            ("lip_brighten",.30),("blush",.18),("skin_rose",.25),
                            ("eye_liner",.12),("eye_shadow",.19),("eye_iris",.48)):
            if name in p:
                p[name]*=1.-k*(1.-factor)
        target["skin_redness"]=56*color_room
    if makeup!="none" and makeup_strength>0:
        # Respect both the selected palette and its independent strength.
        paint=makeup_strength/100.*(.55 if makeup=="soft" else 1.)
        if "skin_rose" in p and not men:target["skin_rose"]=max(p["skin_rose"],14*local_room*paint)
        if "lip_saturation" in p and not men:
            target["lip_saturation"]=max(p["lip_saturation"],(46. if direction=="f_glam" else 15. if direction=="f_business" else 24.)*paint)
        if "lip_tint" in p and not men and direction=="f_glam":
            target["lip_tint"]=max(p["lip_tint"],42.*paint)
    # Intact stylized makeup, very even captured skin and low visible eye
    # support need independently protected skin/eye/neck zones, not a
    # uniform brightening pass. A broad threshold is measured on the source.
    pigment=ramp(m.get("existing_pigment",0),.28,.68)
    cast=ramp(m.get("red",0)-m.get("yellow",0),7.,18.)
    thin_detail=1.-ramp(m.get("skin_detail_span",99),10.,28.)
    creative=pigment*max(cast, 1.-max(m.get("eye_visibility_left",1.),m.get("eye_visibility_right",1.)))
    finish=max(creative,thin_detail*m.get("smooth_surface",0)*pigment)
    if finish:
        for name,factor in (("skin_smooth",.38),("skin_uniform",.58),("skin_even",.58),
                            ("skin_blemish",.48),("skin_red_spots",.45),("skin_dark_spots",.46),
                            ("skin_shine",.40),("skin_gloss",.25),("skin_brighten",.40),
                            ("face_fill",.38),("face_highlight",.45),("midface_volume",.35),
                            ("face_shadow",.40),("jaw_define",.42),("skin_yellow",.45),
                            ("under_eye",.68),("eye_bags",.64)):
            value=target.get(name)
            if value is not None:target[name]=value*(1.-finish*(1.-factor))
        target["skin_detail"]=max(target["skin_detail"],94*finish+target["skin_detail"]*(1.-finish))
        for name in ("lip_tint","lip_saturation","skin_rose","blush","eye_shadow","eye_liner",
                     "skin_sculpt","edge_contour","orbital_depth","nose_light"):
            if name in p:p[name]*=1.-.67*finish
    if direction=="adaptive":
        # No fixed generic look: select the captured surface state. Use
        # stronger local cleanup only when measurable defects are present.
        rough=ramp(m.get("uneven",0),.008,.034)
        spots=ramp(m.get("red_points",0),.004,.020)
        target["skin_smooth"]*=.54+.46*rough
        target["skin_even"]*=.61+.39*rough
        target["skin_blemish"]*=.48+.52*max(rough,spots)
        target["skin_red_spots"]*=.45+.55*spots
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
        # Global color is requested separately from local retouching.
        # The size of a distant face should not turn off the photo's
        # illumination correction; its local geometry still obeys confidence.
        global_mix=max(k,.42*ramp(strength,48,96))*color_room
        scene_median=m.get("median",.5)
        face_light_confidence=ramp(m.get("width_proxy",0),70,155)*occlusion
        subject_mid=mid*face_light_confidence+scene_median*(1.-face_light_confidence)
        low_subject=1.-ramp(subject_mid,.40,.58)
        deep_subject=(1.-ramp(subject_mid,.27,.48))*headroom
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
            "m_fresh":{"contrast":4.,"shadows":20.+12.*low_subject,"vibrance":8.,"saturation":-4.,"temperature":-4.,
                       "exposure":(.26+.51*low_subject)*bright_room*(1.-ramp(mid,.65,.80))},
            "m_pop":{"contrast":4.,"black":-1.,"shadows":17.,"vibrance":5.,"saturation":-3.,
                     "exposure":(.15+.45*low_subject)*bright_room*(1.-ramp(mid,.65,.79)),
                     "temperature":-2.5-6.*ramp(m.get("yellow",0),15,38)},
            "m_business":{"contrast":8.-4.*(1.-ramp(mid,.46,.63)),
                          "black":-2.,"shadows":8.+25.*(1.-ramp(mid,.46,.63)),
                          "vibrance":3.,"saturation":-8.,
                          "exposure":(.04+.68*(1.-ramp(mid,.46,.63)))*bright_room,
                          "temperature":-1.},
            "m_defined":{"contrast":18.,"black":-7.,"shadows":-2.,"vibrance":2.,"saturation":-16.,
                         "exposure":0.,"temperature":-4.,"clarity":8.},
        }
        goals.update(color_goals.get(direction,{}))
        if direction=="f_polished":
            # A dark subject with isolated highlights needs a modest
            # shadow lift rather than arbitrary whitening of the background.
            goals["exposure"]+=.27*deep_subject
            goals["shadows"]+=15.*deep_subject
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
        if finish:
            p["complexion"]*=1.-.62*finish
            p["subject_exposure"]*=1.-.52*finish
            p["skin_clarity_tone"]*=1.-finish
            p["skin_chroma"]*=1.-.65*finish
        if direction=="f_polished" and peak>.86:
            p["skin_chroma"]-=18*k*color_room*ramp(peak,.86,.95)
            p["skin_clarity_tone"]-=8*k*color_room*ramp(peak,.86,.95)
        if direction=="m_pop":
            pale=ramp(mid,.69,.79)
            p.update(complexion=24*k*local_room*(1.-pale),
                     subject_exposure=.055*k*local_room*(1.-pale),
                     skin_clarity_tone=0.,skin_chroma=-23*k*color_room)
        elif direction in ("m_fresh","m_business"):
            p.update(complexion=14*k*local_room,subject_exposure=.055*k*local_room,
                     skin_clarity_tone=0.,skin_chroma=-22*k*color_room)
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
    if men or gender=="neutral":
        # Do not inherit unlisted stylized face geometry from an earlier
        # beauty preset. In particular, widening the eye distance makes the
        # whole face appear narrower even if jaw width is unchanged.
        profile.update(eye_spacing=0.,eye_tilt=0.,eye_outer=0.,
                       forehead_width=0.,temple_width=0.,mouth_width=0.,
                       face_length=0.,nose_length=0.,nose_size=0.)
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
    elif direction=="m_pop":
        # Face shape is a user-selected stylistic choice; scale the taper
        # where the measured jaw leaves room, not by race or assumed identity.
        jaw=ramp(m.get("jaw_ratio",.77),.72,.86)
        slender=1.-ramp(m.get("face_ratio",1.2),1.27,1.51)
        profile.update(face_slim=(4+5*jaw)*slender,face_width=0,
                       jaw_width=-2*jaw*slender,v_face=2*slender,
                       chin_width=0,chin_length=-2,
                       face_length=0,eye_size=6,eye_width=3,eye_height=2,
                       nose_width=-7,nose_bridge=9,facial_lift=11,cheekbone_width=0)
        if m.get("yaw_proxy",0)>.50:
            # The visible side still supports a pose-aligned local edit.
            profile["nose_width"]*=.88
            profile["mouth_width"]=5
    elif direction=="m_defined":
        profile["jaw_width"]=max(0.,profile["jaw_width"])
        profile["v_face"]*=.44;profile["eye_size"]*=.62
        profile["eye_width"]*=1.12
    elif direction=="m_business":
        profile.update(face_slim=14,face_width=-3,jaw_width=-2,v_face=7,
                       chin_length=-3,face_length=-2,facial_lift=15,
                       eye_size=8,eye_width=5,eye_height=3,nose_width=-7)
    elif direction=="m_fresh":
        profile.update(face_slim=7,face_width=0,jaw_width=0,v_face=3,
                       eye_size=6,eye_width=4,eye_height=2,facial_lift=12)
    if direction=="f_polished" and peak>.86:
        high=ramp(peak,.86,.95)
        profile["face_slim"]*=1.+.22*high
        profile["jaw_width"]*=1.+.25*high
        profile["v_face"]*=1.+.19*high
        profile["eye_size"]*=1.+.15*high
    if mature:
        profile={a:v*.78 for a,v in profile.items()}
    yaw=m.get("yaw_proxy",0.)
    pose=1.-.38*ramp(yaw,.27,.66)
    pose*=1.-.37*ramp(m.get("contour_contact",0.),.12,.70)
    geometry_gain=ramp(shape,35,76)*confidence*(1.-.72*finish)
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



def finish_harmony(p,m,subject,look,strength,*,include_light,include_scene,makeup):
    """Final source-aware allocation across the independent edit controls.

    A strong creative finish is not permission to add the same saturation,
    softening and lift on every face. Earlier direction values remain
    editable; this only allocates the automatic finish using measurements.
    """
    if not m or strength<=0 or subject=="original":
        return
    k=ramp(strength,40.,96.)*ramp(m.get("width_proxy",0),80.,165.)
    if k<=.01:
        return
    def at(name,lo,hi):return ramp(m.get(name,0.),lo,hi)
    def reduce(keys,factor):
        for name in keys.split():
            if name in p:p[name]*=1.-k*(1.-factor)
    def goal(name,value,amount=1.):
        if name in p:p[name]+=k*amount*(value-p[name])
    men=_family(subject,look)=="masculine"
    # Eyeshadow and vivid lipstick are different material from complexion.
    # Do not reapply a second full make-up without losing the selected look.
    eye=m.get("eye_pigment",0.)*(1.-at("eye_frame_risk",.22,.66))*(1.-.85*at("colour_lighting",.25,.85))
    lip=at("lip_density",38.,57.)*at("lip_offset",14.,29.)
    paint=max(eye,.84*lip)
    colour=at("colour_lighting",.2,.80)
    richness=at("chroma_median",23.,38.)
    hot=at("bright_channel",.012,.12)
    key=max(at("hard_side_light",.3,.85),at("key_difference",17.,40.),at("light_pattern",.32,.80))
    key=max(key,ramp(-m.get("key_difference",0.),17.,40.))
    if paint:
        reduce("eye_shadow eye_liner lower_lid_light brow_tone",1.-.87*eye)
        reduce("lip_tint lip_saturation lip_brighten blush skin_rose",1.-.84*max(lip,.45*eye))
        reduce("skin_uniform skin_even skin_smooth",1.-.28*paint)
        reduce("skin_blemish skin_dark_spots skin_shine",1.-.35*paint)
        # Avoid visibly stacking diffuse brightening on top of a bridal or
        # editorial key. Correct blotches rather than repainting material.
        reduce("skin_brighten face_fill midface_volume",1.-.35*paint)
        if include_scene and not m.get("multiple_faces"):
            reduce("complexion subject_exposure",1.-.47*paint)
    # Strong directional shadows have intentional structure. Correct
    # localized fatigue, not the entire dark side, and avoid making a
    # contrast-heavy style muddy or crushing the dark clothes/background.
    if key:
        reduce("face_fill midface_volume face_shadow jaw_define",1.-.36*key)
        if include_scene and not m.get("multiple_faces"):
            reduce("complexion subject_exposure",1.-.40*key)
        if include_light and not m.get("multiple_faces") and p.get("contrast",0)>6.:
            goal("contrast",6.,.74*key)
    # Retain real texture on complex lighting or naturally patterned skin,
    # but correct observed red spots independently where credible.
    patterned=max(m.get("repeated_texture",0.),.76*m.get("light_pattern",0.))
    if patterned>.05:
        reduce("skin_even skin_smooth skin_uniform",1.-.55*patterned)
        reduce("skin_dark_spots",1.-.76*patterned)
        goal("skin_detail",97.,.72*patterned)
        reduce("skin_texture",1.-.20*patterned)
    # Source-adaptive local colour refinement, stronger when the face
    # really has excessive yellow/orange chroma; skip under theatrical light.
    warmth=at("yellow",18.,33.)*(1.-colour)*(1.-.70*paint)
    red=at("red",17.,31.)*(1.-colour)*(1.-.82*paint)
    if warmth:
        goal("skin_yellow",min(66.,max(p.get("skin_yellow",0.),35.+29.*warmth)),warmth)
    if red:
        goal("skin_redness",min(65.,max(p.get("skin_redness",0.),32.+26.*red)),red)
    # Do not globally boost rich makeup or saturated skin into orange/red.
    # Preserve the scene's colour direction; no mandatory overall desaturation.
    if include_light and not m.get("multiple_faces"):
        risk=max(paint*.95,richness*.75,colour*.70)
        if p.get("vibrance",0)>0.:reduce("vibrance",1.-.82*risk)
        if p.get("saturation",0)>0.:reduce("saturation",1.-.88*risk)
        if hot>.1 and p.get("exposure",0)>0.:reduce("exposure",1.-.34*hot)
        if p.get("contrast",0)>9. and paint:goal("contrast",9.,.58*paint)
    # Retouching should be visible where the source actually needs it:
    # improve local eye hollows on a usable face without whitening the eye.
    trough=at("tear_trough",5.,15.)*(1.-colour)*(1.-.6*paint)
    visibility=max(m.get("eye_visibility_left",0.),m.get("eye_visibility_right",0.))
    if visibility>.5 and not m.get("occluded_features") and m.get("eye_frame_risk",0.)<.4:
        goal("under_eye",min(96.,max(p.get("under_eye",0.),76.+20.*trough)),.50*trough*visibility)
    # Native texture control operates on the captured fine band, unlike
    # the former low-resolution pass. Use it to recover photographic detail
    # from a strong polish, with a separate budget for smooth makeup.
    detail_room=(1.-.68*paint)*(1.-.45*colour)*(1.-.48*hot)
    if men:
        goal("skin_texture",max(p.get("skin_texture",0.),36.+15.*patterned),.77*detail_room)
    else:
        goal("skin_texture",max(p.get("skin_texture",0.),28.+10.*patterned),.72*detail_room)
    # For makeup/material on a narrow highlight field the available
    # source detail matters more than adding another smoothing pass.
    if men:
        reduce("skin_gloss skin_rose blush",.78)
