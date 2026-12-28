"""Measure light, pigment and scale on the photographed face.

Only measurements needed to place light or set editable strengths are
returned. No recognition, demographic scoring or preference classifier.
"""
from __future__ import annotations
import numpy as np
import cv2


def _unit(x):
    return max(0.,min(1.,float(x)))


def _part(lab,points,outer,inner=None):
    h,w=lab.shape[:2]
    pts=np.rint(points).astype(np.int32)
    mask=np.zeros((h,w),np.uint8)
    cv2.fillPoly(mask,[pts[list(outer)]],1)
    if inner is not None:
        cv2.fillPoly(mask,[pts[list(inner)]],0)
    return lab[mask!=0]


def clipped_features(point,width,height):
    from .portrait import _LIPS,_LEFT_EYE,_RIGHT_EYE
    def clipped(indices):
        pts=point[list(indices)]
        return int(np.sum((pts[:,0]<1)|(pts[:,1]<1)|(pts[:,0]>width-2)|(pts[:,1]>height-2)))
    return dict(cut_mouth=clipped(_LIPS)>=9,cut_eyes=max(clipped(_LEFT_EYE),clipped(_RIGHT_EYE))>=10,
                cut_face=clipped(range(468))>=56)


def eye_pigment(lab,point,reference):
    """Source-relative chromatic pigment in the upper lid, excluding the eye.

    Lip colour alone cannot identify green or pink eyeshadow. Sample a
    roll-aligned lid band and compare hue/chroma to its own cheek, not a
    canonical skin hue. Dark hair/liner and neutral reflections cannot
    trigger the colour signal. This observes existing pigment, not identity.
    """
    from .eye_makeup import _basis
    scores=[]
    for i in range(2):
        centre,across,down,width=_basis(point,i)
        if width<12.:
            continue
        step=width/64.
        offset=centre-(40*across+34*down)*step
        mat=np.column_stack((across*step,down*step,offset))
        tile=cv2.warpAffine(lab,mat,(80,40),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
        # Between upper lid and brow, with enough width for a wing.
        pixels=tile[6:28,5:75]
        light=pixels[...,0]
        ab=pixels[...,1:]
        ref=np.asarray(reference[i][1:],np.float32)
        norm=max(5.,float(np.linalg.norm(ref)))
        chroma=np.linalg.norm(ab,axis=2)
        cdist=np.linalg.norm(ab-ref,axis=2)
        perpendicular=np.abs(ab[...,0]*ref[1]-ab[...,1]*ref[0])/norm
        colored=((chroma>14.)&(cdist>13.)&
                 ((perpendicular>9.)|(chroma-norm>15.))&
                 (light>max(16.,reference[i][0]-27.))&(light<95.))
        # Broad contiguous pigment, rather than isolated JPEG noise or a stud.
        colored=cv2.morphologyEx(colored.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        area=float(colored.mean())
        scores.append(_unit((area-.025)/.25))
    return max(scores,default=0.)


def measure(rgb,lab,selected,points):
    from .portrait import _LIPS,_LEFT_EYE,_RIGHT_EYE
    from .portrait_features import _INNER_LIPS
    point=np.asarray(points,np.float32)
    indices=np.flatnonzero(selected)
    subset=indices[::max(1,len(indices)//16000)]
    values=lab.reshape(-1,3)[subset]
    pixels=rgb.reshape(-1,3)[subset]
    out={}
    if len(values)<20:
        return out
    y,x=np.unravel_index(subset,selected.shape)
    left,right=(point[33]+point[133])*.5,(point[362]+point[263])*.5
    axis=right-left
    axis/=max(1.,float(np.linalg.norm(axis)))
    down=np.array([-axis[1],axis[0]],np.float32)
    if down@(point[152]-point[10])<0:
        down*=-1.
    def distance(a,b):
        return float(np.linalg.norm(point[a]-point[b]))
    span=max(12.,distance(234,454))
    height=max(12.,distance(10,152))
    center=(left+right)*.5
    u=((x-center[0])*axis[0]+(y-center[1])*axis[1])/span
    v=((x-center[0])*down[0]+(y-center[1])*down[1])/span
    lip=_part(lab,point,_LIPS,_INNER_LIPS)
    med=np.median(values,axis=0)
    teeth=_part(lab,point,_INNER_LIPS)
    if len(teeth)>14:
        select=(teeth[:,0]>44.) & (np.hypot(teeth[:,1],teeth[:,2])<25.)
        if select.sum()>7:
            tooth=teeth[select]
            out["teeth_light"]=float(np.percentile(tooth[:,0],82))
            out["teeth_warmth"]=float(np.median(tooth[:,2]))
    out.update(
        face_ratio=height/span,
        eye_ratio=.5*(distance(33,133)+distance(362,263))/span,
        jaw_ratio=distance(172,397)/span,
        lower_ratio=distance(2,152)/height,
        nose_ratio=distance(98,327)/span,
        mouth_ratio=distance(61,291)/span,
        smile_gap=distance(13,14)/max(1.,distance(61,291)))
    sides=[]
    for sign in (-1,1):
        pick=(sign*u>.09)&(sign*u<.41)&(v>-.19)&(v<.42)
        sides.append(np.median(values[pick],axis=0) if pick.sum()>=14 else med)
    dv=sides[1]-sides[0]
    out["eye_pigment"]=eye_pigment(lab,point,sides)
    peak=np.max(pixels,axis=1)
    sat=np.ptp(pixels,axis=1)
    chroma=np.linalg.norm(values[:,1:],axis=1)
    q=np.percentile(values[:,1:],[8,92],axis=0)
    out.update(
        key_difference=float(dv[0]),ab_difference=float(np.linalg.norm(dv[1:])),
        ab_range=float(np.linalg.norm(q[1]-q[0])),
        bright_channel=float(np.mean(peak>=.978)),
        peak_channel=float(np.percentile(peak,90)),
        intense_fraction=float(np.mean(sat>.47)),
        chroma_median=float(np.median(chroma)),
        chroma_high=float(np.percentile(chroma,88)),
        colour_ratio=float(np.median(sat/np.maximum(.19,peak))),
        skin_detail_span=float(np.percentile(values[:,0],84)-np.percentile(values[:,0],16)))
    if len(lip)>6:
        a,b=np.median(lip[:,1:],axis=0)
        out.update(lip_red=float(a),lip_yellow=float(b),lip_offset=float(a-med[1]),
                   lip_density=float(np.hypot(a,b)),lip_luma=float(np.median(lip[:,0])))
    # Darker troughs just below the lower-lid rim, and mild broad cheek
    # concavities, can benefit from light. The eyelid itself stays out.
    hollows=[]
    aperture=[]
    for n,(ids,eye) in enumerate(((_LEFT_EYE,left),(_RIGHT_EYE,right))):
        target=float((eye-center)@axis)/span
        near=np.abs(u-target)<.082
        under=values[near&(v>.062)&(v<.119)]
        cheek=values[near&(v>.136)&(v<.242)]
        if min(len(under),len(cheek))>5:
            hollows.append(float(np.median(cheek[:,0])-np.median(under[:,0])))
        eye_pixels=_part(lab,point,ids)
        if len(eye_pixels)>8:
            # A genuinely visible iris should include a dark anchor even in
            # strong colored light. Use a graded risk, not a skin-tone cutoff.
            dark=np.percentile(eye_pixels[:,0],18)
            pupil_shade=np.percentile(eye_pixels[:,0],86)-dark
            aperture.append((float(dark),float(pupil_shade)))
    if aperture:
        out.update(eye_darkest=min(s[0] for s in aperture),eye_lightest=max(s[0] for s in aperture),
                   eye_internal_contrast=min(s[1] for s in aperture))
    if hollows:
        out["tear_trough"]=float(np.median(hollows))
    out.update(clipped_features(point,lab.shape[1],lab.shape[0]))
    from .texture_meter import observe
    out.update(observe(lab,selected,center,axis,down,span))
    out["contour_contact"]=_contact(lab,pt=point,span=span,median=med,axis=axis)
    return out


def _contact(lab,pt,span,median,axis):
    """Measure skin continuing *outside* a cheek. A resting hand or another
    face can follow the same boundary. Avoid pulling that region inward."""
    h,w=lab.shape[:2]
    contacts=[]
    for sign,ids in ((-1.,[93,132,58,172,136,150]),(1.,[323,361,288,397,365,379])):
        edge=pt[ids]
        tracks=[]
        for t in (-.073,.051,.101,.168):
            xy=np.rint(edge+axis*(sign*span*t)).astype(int)
            v=lab[np.clip(xy[:,1],0,h-1),np.clip(xy[:,0],0,w-1)]
            tracks.append(v)
        inner,*outside=tracks
        field=np.stack(outside,axis=0)
        tone=np.linalg.norm(field[...,1:]-median[1:],axis=2)
        ring=np.linalg.norm(field[...,1:]-inner[None,:,1:],axis=2)
        bright=np.abs(field[...,0]-inner[None,:,0])
        # Require colour support beyond the immediate feather band. Deep
        # shadows, hair and neutral walls should not look like skin.
        plausible=(tone<13.)&(ring<12.)&(bright<27.)&(field[...,0]>19.)
        confidence=float(np.mean(np.sum(plausible,axis=0)>=2))
        contacts.append(confidence)
    return _unit((max(contacts)-.31)/.57)


def conditions(stats):
    """Decide when a palette in diffuse light would look painted on."""
    if not stats:
        return {}
    def at(key,lo,hi):
        t=_unit((stats.get(key,0.)-lo)/(hi-lo))
        return t*t*(3.-2.*t)
    cast=max(at("ab_range",35.,61.),at("colour_ratio",.57,.77),
             at("chroma_median",34.,56.)*.86)
    # Under orange rim light one cheek may be nearly black, so that even
    # the median saturation fails to see the dramatically split lighting.
    split=at("ab_difference",10.,19.)*at("ab_range",29.,46.)
    darkness=1.-at("skin",.18,.40)
    hot=at("bright_channel",.012,.15)
    side=at("skin_detail_span",31.,68.)
    colored=max(cast,split*(.65+.35*darkness))
    covered=((stats.get("eye_lightest",0.)>58. and stats.get("eye_internal_contrast",50.)<11.)
             or (stats.get("lip_offset",2.)<-6. and stats.get("eye_internal_contrast",50.)<10.
                  and stats.get("ab_range",0.)>40.))
    from .texture_meter import profile
    return dict(**profile(stats),colour_lighting=colored,hard_side_light=side,
                face_overexposed=hot,occluded_features=bool(covered),
                existing_pigment=max(at("lip_density",33.,52.),at("lip_offset",19.,34.)))


def adapt_form(values,stats,form):
    """Vary contour gain with the photographed proportions and expression."""
    if not stats or not stats.get("face_ratio"):
        return values
    def ramp(key,lo,hi):
        a=_unit((float(stats[key])-lo)/(hi-lo))
        return a*a*(3.-2.*a)
    narrow=ramp("face_ratio",1.145,1.31)
    broad=ramp("jaw_ratio",.722,.812)
    large_eyes=ramp("eye_ratio",.172,.221)
    long_chin=ramp("lower_ratio",.344,.417)
    wide_nose=ramp("nose_ratio",.205,.272)
    smile=max(ramp("smile_gap",.075,.29),ramp("mouth_ratio",.398,.48))
    def scale(keys,amount):
        for key in keys:
            if key in values:
                values[key]=round(values[key]*amount,1)
    scale(("eye_size","eye_height","lower_lid"),(1.23-.59*large_eyes)*(1.-.31*smile))
    scale(("eye_width","eye_inner","eye_outer"),1.11-.23*large_eyes)
    scale(("nose_width","nose_bridge","nose_size"),.76+.55*wide_nose)
    scale(("mouth_width","lip_size","upper_lip","lower_lip","mouth_vertical"),1.-smile*.86)
    if form not in ("strong","round"):
        scale(("v_face","jaw_width","chin_width"),.86+.46*broad-.17*narrow)
        scale(("face_slim","face_width","cheekbone_width"),1.27-.60*narrow)
    elif form=="round":
        scale(("chin_length","face_length"),.51+.68*long_chin)
        scale(("eye_vertical","nose_length"),1.-.21*smile)
    elif form=="strong":
        scale(("jaw_width","chin_width"),1.20-.66*broad)
        scale(("chin_length","face_length"),1.18-.68*long_chin)
    return values


# Relative emphasis in four independently editable lighting areas.
_MODEL={
    "signature":(55.,62.,64.,62.),
    "petal":(79.,38.,32.,22.),
    "hero":(29.,78.,91.,90.),
    "muse":(40.,83.,74.,79.),
    "velvet":(62.,66.,92.,65.),
    "veil":(76.,53.,47.,38.),
    "men_clear":(49.,39.,38.,34.),
    "men_warm":(66.,54.,42.,39.),
    "men_business":(46.,54.,52.,56.),
    "men_slate":(17.,46.,73.,76.),
    "men_fashion":(28.,70.,86.,75.),
    "men_soft":(60.,32.,25.,24.),
}


def modeling(p,stats,look,emphasis,makeup):
    """Preserve the photographer's key while making the features read."""
    from .face_modeling import KEYS
    volume,nose,orbit,edge=_MODEL[look]
    yaw=_unit((stats["yaw_proxy"]-.12)/.52)
    side=stats.get("hard_side_light",0.)
    hard=stats.get("face_overexposed",0.)
    colored=stats.get("colour_lighting",0.)
    visible=max(stats.get("eye_visibility_left",1.),stats.get("eye_visibility_right",1.))
    rims=stats.get("eye_frame_risk",0.)
    trough=_unit((stats.get("tear_trough",3.)-1.)/11.)
    full=emphasis*(1.-.46*side)*(1.-.48*hard)*(1.-.39*colored)
    gain=(full*(.79+.48*trough)*(1.-.40*yaw),
          full*(1.-.82*yaw)*(1.-.52*rims),
          full*(1.-.44*yaw)*visible*(1.-.79*rims),
          full*(1.-.36*yaw))
    p.update({k:float(g*x) for k,g,x in zip(KEYS,gain,(volume,nose,orbit,edge))})
    # Add definition to a flat key instead of lifting the whole face.
    p["face_shadow"]*=.74
    p["jaw_define"]*=.90
    p["face_highlight"]*=.82
    p["face_fill"]*=1.-.39*hard
    p["skin_brighten"]*=.86*(1.-.54*hard)
    p["under_eye"]*=.69+.28*trough
    if look in ("signature","hero","muse","velvet"):
        p["brow_define"]*=1.18
        p["eye_detail"]*=1.14
        p["eye_liner"]*=1.14
        p["eye_white"]*=.53
        p["eye_brighten"]*=.71
        p["eye_iris"]*=.76
        p["eye_catchlight"]*=.65
        p["skin_smooth"]*=.87
        p["skin_detail"]+=5.0
        p["skin_even"]*=1.10
    # Keep the camera's pigment when the model already wears a saturated
    # shade. An explicit palette still takes precedence over the suggestion.
    if makeup in ("defined","soft"):
        dominant=stats.get("existing_pigment",0.)
        pale=_unit((10.-stats.get("lip_offset",12.))/7.)
        transparent=(1.-.61*dominant)*(1.-.44*pale)
        if look=="signature":
            # A neutral portrait can keep its own lip pigment. A small
            # lift on a dark lip is more useful than a uniform pink wash.
            warmth=_unit((stats.get("lip_yellow",12.)-7.)/10.)
            pigment=_unit((stats.get("lip_offset",15.)-8.)/13.)
            transparent*=.23+.27*warmth+.14*pigment
            p["blush"]*=.45+.35*pigment
            p["skin_rose"]*=.36+.38*pigment
        if look=="hero":
            transparent*=.64
        if look=="velvet":
            transparent=.56+.44*transparent
        p["lip_tint"]*=transparent
        p["lip_saturation"]*=transparent
        p["lip_brighten"]*=min(1.,transparent+.14)
        p["blush"]*=1.-.65*pale
        p["skin_rose"]*=1.-.78*pale
    # When the reference patch is already white, bleaching it further
    # destroys the modelling of individual teeth.
    top=stats.get("teeth_light")
    if top is not None:
        headroom=_unit((92.-top)/25.)
        yellow=_unit((stats.get("teeth_warmth",0.)-1.2)/12.)
        p["teeth_whiten"]*=headroom*(.36+.58*yellow)
        if top>87.:
            p["lip_brighten"]*=.48
    elif stats.get("smile_gap",0.)<.065:
        p["teeth_whiten"]=0.
    # Preserve pores in bright, already polished skin. Increase local
    # definition, not uniform facial contrast or the size of the whites.
    processed=_unit((stats["skin"]-.57)/.18)*_unit((.025-stats["uneven"])/.017)
    p["skin_texture"]+=processed*17.
    p["skin_smooth"]*=1.-processed*.38
    p["skin_uniform"]*=1.-processed*.31
    p["skin_even"]*=1.-processed*.18
    p["skin_shine"]*=1.-processed*.25
    # Stop alternating bright and dark wedges where several lighting
    # controls meet a naturally strong directional key.
    direction=max(side,_unit((abs(stats.get("key_difference",0.))-6.)/21.))
    p["nose_light"]*=1.-.37*direction
    p["face_shadow"]*=1.-.39*direction
    p["edge_contour"]*=1.-.32*direction
    p["face_highlight"]*=1.-.31*direction
    p["eye_shadow"]*=1.-.25*direction


def respect_light(p,stats,*,makeup,recommended=False):
    """Scale conflicting changes only. Manual edits are never run through this."""
    if not stats:
        return
    def scale(keys,gain):
        for k in keys.split():
            if k in p:
                p[k]*=gain
    from .texture_meter import preserve
    preserve(p,stats)
    light=stats.get("colour_lighting",0.)
    hard=stats.get("face_overexposed",0.)
    side=stats.get("hard_side_light",0.)
    tint=max(light,.54*hard)
    if makeup in ("defined","soft"):
        # A selected style may take the image in a new direction. An automatic
        # recommendation should stay closer to the makeup artist's existing work.
        offset=stats.get("lip_offset",12.)
        concentration=_unit((stats.get("lip_density",23.)-29.)/14.)
        contrast=_unit((offset-14.)/10.)
        existing=max(stats.get("existing_pigment",0.),concentration*contrast)
        if existing>.01:
            scale("lip_tint",1.-(.74 if recommended else .32)*existing)
            scale("lip_saturation",1.-(.91 if recommended else .56)*existing)
            scale("lip_brighten",1.-.41*existing)
            scale("skin_rose blush",1.-(.52 if recommended else .27)*existing)
            scale("brow_tone eye_shadow eye_liner",1.-(.38 if recommended else .11)*existing)
            if recommended and existing>.55:
                stats["preserve_pigment"]=True
        if recommended and p.get("lip_tint",0.)>32.:
            p["lip_tint"]=32.+.39*(p["lip_tint"]-32.)
    # Compensate for the upstream exposure lift, especially on hard keys
    # and finished high-key photos that still have one dark side.
    skin=stats.get("skin",.55)
    contrast=_unit((stats.get("skin_detail_span",20.)-25.)/35.)
    warm=_unit((stats.get("yellow",12.)-12.)/15.)
    lightness=_unit((skin-.59)/.19)
    scale("subject_exposure complexion",1.-.22*contrast-.28*lightness)
    scale("skin_clarity_tone skin_chroma",.69+.22*warm)
    scale("skin_redness skin_yellow skin_tone",1.-.29*lightness)
    scale("vibrance",.76)
    if stats.get("teeth_light",0.)>86.:
        scale("whites",.45)
        if "highlights" in p:
            p["highlights"]=min(-13.,p["highlights"])
    if "tint" in p and p["tint"]>.5:
        p["tint"]*=.60
    scale("skin_chroma skin_clarity_tone skin_redness skin_yellow skin_tone body_tone body_match",1.-tint*.91)
    scale("temperature tint saturation vibrance grade_shadows_sat grade_midtones_sat grade_highlights_sat",1.-light*.92)
    scale("bg_temperature bg_saturation hair_tone hair_uniform",1.-light*.84)
    scale("skin_uniform complexion skin_brighten face_fill",1.-light*.73)
    scale("subject_exposure bloom",1.-max(light*.67,hard*.69))
    scale("contrast whites",1.-max(light*.78,hard*.84))
    if p.get("exposure",0)>0:
        scale("exposure",1.-max(light*.72,hard*.87))
    if makeup in ("soft","defined"):
        scale("lip_tint lip_brighten lip_saturation skin_rose blush brow_tone eye_shadow lower_lid_light",1.-tint*.986)
    else:
        scale("lip_tint lip_brighten lip_saturation skin_rose blush brow_tone eye_shadow lower_lid_light",1.-tint*.58)
    scale("eye_white teeth_whiten eye_redness",1.-.91*light)
    scale("eye_catchlight eye_brighten",1.-.67*light)
    scale("skin_shine skin_even skin_smooth",1.-light*.34)
    scale("jaw_define face_shadow face_highlight",1.-.32*side)
    if stats.get("cut_mouth") or stats.get("cut_face"):
        scale("lip_tint lip_saturation lip_brighten teeth_whiten lip_lines",0.)
    if stats.get("cut_eyes") or stats.get("cut_face"):
        scale("eye_brighten eye_detail eye_white eye_iris eye_catchlight eye_redness "
              "eye_liner eye_shadow lower_lid_light brow_tone brow_tail brow_define orbital_depth",0.)
    if stats.get("occluded_features"):
        scale("lip_tint lip_brighten lip_saturation skin_rose blush brow_tone eye_shadow lower_lid_light "
              "eye_white teeth_whiten eye_redness eye_detail eye_catchlight eye_brighten eye_iris "
              "brow_tail brow_define eye_liner jaw_define face_shadow face_highlight midface_volume "
              "nose_light orbital_depth edge_contour",0.)
        scale("skin_smooth skin_uniform skin_blemish skin_red_spots skin_dark_spots",.23)


def respect_source(p,stats,scene,*,intent,median,bright,vivid,makeup):
    """Limit the sum of automatic lifts. Dark diffuse skin is not evidence
    of wrong exposure. Keep highlights, deliberate colour and low-key sets.

    This modifies suggested numbers only, never subsequent manual grading.
    """
    def smooth(lo,hi,x):
        a=_unit((x-lo)/(hi-lo))
        return a*a*(3.-2.*a)
    def scale(keys,multiplier):
        for k in keys.split():
            if k in p:
                p[k]*=multiplier
    s=stats or {}
    diffuse=s.get("skin",scene.get("skin_median"))
    span=s.get("skin_high",.6)-s.get("skin_low",.3)
    if diffuse is not None:
        # Allocate the available lift only once across exposure, semantic
        # complexion, facial fill, and neck/body correction.
        mid=smooth(.275,.68,diffuse)
        high=smooth(.67,.865,diffuse)
        deep=1.-mid
        room=.056+.80*mid
        if intent=="bridal":
            room+=.125*mid
        # Never flatten the darkest scenes or paint lipstick on dim detail.
        saturation_room=smooth(.18,.565,diffuse)
        key=smooth(.36,.64,span)
        if p.get("exposure",0)>0:
            # Use white/near-white evidence, not a fixed face value, to
            # decide whether the *capture* was truly underexposed.
            slight=.025+.10*_unit((.865-bright)/.32)+.055*_unit((.40-median)/.32)*mid
            if intent=="bridal":
                slight+=.065*mid
            p["exposure"]=min(slight,p["exposure"]*(.026+.50*mid))
        elif p.get("exposure",0)<0:
            p["exposure"]*=1.-.89*high
        scale("subject_exposure complexion face_fill skin_brighten body_brighten",room)
        scale("skin_tone skin_yellow skin_redness skin_clarity_tone skin_chroma body_tone",
              (.18+.82*mid)*(1.-.18*high))
        scale("skin_gloss",.25+.75*saturation_room)
        scale("body_match",.42+.58*mid)
        scale("shadows",.11+.82*mid)
        scale("vibrance saturation",.45+.55*mid)
        scale("temperature tint",.36+.64*mid)
        scale("grade_shadows_sat grade_midtones_sat grade_highlights_sat",.31+.69*mid)
        scale("contrast blacks",.56+.44*mid)
        scale("bloom",.18+.82*mid)
        # Retain relief with local contour and pore contrast. Avoid boosting
        # white teeth, oily highlights or light makeup on an already dark key.
        scale("eye_white teeth_whiten eye_brighten lip_brighten",.18+.82*saturation_room)
        scale("lip_lines",.58+.42*saturation_room)
        scale("skin_shine",1.-.39*deep-.42*high)
        scale("skin_uniform skin_smooth skin_even",(1.-.27*deep)*(1.-.31*high)*(1.-.14*key))
        scale("midface_volume face_highlight",.48+.52*mid)
        scale("jaw_define edge_contour face_shadow",1.-.26*deep)
        if makeup in ("defined","soft"):
            scale("lip_tint lip_saturation skin_rose blush",.095+.905*saturation_room**1.44)
            scale("brow_tone eye_shadow lower_lid_light",.25+.75*saturation_room)
        if high:
            scale("highlights highlight_rolloff whites",1.-.78*high)
            scale("skin_redness skin_yellow skin_uniform",1.-.31*high)
            # On a beauty close-up with a pale product or dewy highlight,
            # retain the small bright speculars which describe the material.
            polished=high*(1.-smooth(13.,32.,s.get("skin_detail_span",40.)))
            scale("skin_shine skin_smooth skin_even",1.-.61*polished)
            scale("complexion skin_brighten subject_exposure",1.-.77*polished)
            scale("eye_white eye_brighten face_fill",1.-.57*polished)
            scale("vignette",1.-.78*polished)
        if stats is not None:
            stats["diffuse_lift_factor"]=room
    if intent in ("cover","bridal") and scene:
        # A white dress against a bright location can dominate the
        # histogram when the face is turned away. Retain the setting's
        # light, and avoid adding a second fall-off around a diffuse key.
        fabrics=smooth(.27,.69,scene.get("white_fabric",0.))*smooth(.007,.029,scene.get("fabric_area",0.))
        air=smooth(.32,.59,scene.get("bg_median",0.))*smooth(.04,.32,scene.get("bg_area",0.))
        white=max(fabrics*smooth(.46,.61,median),smooth(.70,.94,median))
        confidence=white*air*(.79 if stats else 1.)
        if p.get("exposure",0)<0:
            scale("exposure",1.-.95*confidence)
        if p.get("bg_exposure",0)<0:
            scale("bg_exposure",1.-.86*confidence)
        scale("bg_temperature bg_saturation backdrop_focus bg_contrast",1.-.71*confidence)
        scale("vignette",1.-.93*confidence)
        scale("highlights highlight_rolloff",1.-.57*confidence)
        if confidence>.36:
            scene["preserve_high_key"]=True
    if median>.69:
        # White cycloramas and hazy backlight are often intentional. Do not
        # make the background grey or treat studio whites as a grey card.
        airy=smooth(.68,.90,median)
        if p.get("exposure",0)<0:
            p["exposure"]*=1.-.80*airy
        scale("highlights highlight_rolloff",1.-.61*airy)
        scale("backdrop_focus bg_contrast",1.-.7*airy)
    if vivid==0. and s.get("chroma_median",100.)<4.1 and s.get("chroma_high",100.)<8.:
        # A toned monochrome portrait may have small channel differences. Do
        # not add unrelated local pigments or tri-tone colour to a grey print.
        scale("temperature tint lip_tint lip_saturation skin_redness skin_yellow skin_tone "
              "skin_clarity_tone skin_chroma body_tone body_match skin_rose blush brow_tone "
              "eye_shadow hair_tone hair_uniform bg_temperature bg_saturation "
              "grade_shadows_sat grade_midtones_sat grade_highlights_sat",0.)
        if stats is not None:
            stats["preserve_monochrome"]=True
