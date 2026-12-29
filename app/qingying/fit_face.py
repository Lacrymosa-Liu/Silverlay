"""Fit a direction to a photographed face by probing Silverlay's inverse warp.

The generator only proposes slider values. It never swaps, symmetrizes or
saves a target face. A bounded, regularized solve uses the current subject's
own contour, eye openings and expression. It then measures the combined warp
again so overlapping tools cannot silently stack into an extreme change.
"""
from __future__ import annotations

import math
import hashlib
from collections import OrderedDict
from threading import Lock
import numpy as np

from . import beauty
from .geometry import _checked_values,_OVAL
from .face_shape import detail_fields


def _smooth(a,b,x):
    t=min(1.,max(0.,float(x-a)/(b-a)))
    return t*t*(3.-2.*t)


def _warp(positions,fields,width,height):
    """Sample just the observed landmarks, using the renderer's local fields."""
    from .contour import displacement
    if not fields:
        return positions.copy()
    xy=positions.copy()
    margin=max(1.,min(width,height)*.015)
    for step in range(4):
        offset=np.zeros_like(xy)
        ex=np.minimum(xy[:,0],width-1-xy[:,0])
        ey=np.minimum(xy[:,1],height-1-xy[:,1])
        edge=np.clip(np.minimum(ex,ey)/margin,0.,1.)
        edge=edge*edge*(3.-2.*edge)
        for f in fields:
            a,b=f.axes
            uv=(xy-f.center)@f.axes.T
            u,v=uv.T
            if f.kind=="contour":
                x,y=displacement(f,u,v)
                offset+=x[:,None]*a+y[:,None]*b
                continue
            d=np.sqrt((u/f.radii[0])**2+(v/f.radii[1])**2)
            t=np.clip((d-f.inner)/(1.-f.inner),0.,1.)
            border=edge
            if f.edge_feather>margin:
                r=np.clip(np.minimum(ex,ey)/f.edge_feather,0.,1.)
                border=r*r*(3.-2.*r)
            weight=(1.-t*t*(3.-2.*t))*border
            if f.side:
                t=np.clip(.5+f.side*u/max(2.,f.radii[0]*.175),0.,1.)
                weight*=t*t*(3.-2.*t)
            if f.kind=="translate":
                offset-=weight[:,None]*np.float32(f.values)
            else:
                if f.kind=="scale":
                    du,dv=u*(1./f.values[0]-1.),v*(1./f.values[1]-1.)
                elif f.kind=="rotate":
                    c=math.cos(f.values[0])-1.
                    s=math.sin(f.values[0])
                    du,dv=u*c+v*s,v*c-u*s
                else:
                    raise ValueError("Unknown portrait projection")
                offset+=(du*weight)[:,None]*a+(dv*weight)[:,None]*b
        xy=positions-offset
    return xy


def _frame(face,width,height,*,local=False):
    p=np.asarray(face.get("landmarks",[]),np.float32)
    if p.shape!=(478,2) or not np.isfinite(p).all():
        return None
    if local and (np.any(p < 0.) or np.any(p > 1.)):
        return None
    p=p*np.float32([width-1,height-1])
    right=(p[263]+p[362])-(p[33]+p[133])
    axis=right/max(1.,float(np.linalg.norm(right)))
    down=np.float32([-axis[1],axis[0]])
    if down@(p[152]-p[10])<0:
        down*=-1.
    basis=np.stack([axis,down])
    aligned=p@basis.T
    w=float(aligned[454,0]-aligned[234,0])
    h=float(aligned[152,1]-aligned[10,1])
    if w<65 or not .77*w<h<1.70*w:
        return None
    # Full and lower-face fits need a visible chin and both side anchors.
    # For isolated interior fields, keep the feature checks in force.
    ids=[33,263,61,291] if local else [152,234,454,33,263,61,291]
    if np.any((p[ids,:]<1.)|(p[ids,:]>np.float32([width-2,height-2]))):
        return None
    return p,basis,w,h


def _iris_shape(pts, i):
    """Relative diameters and shear, independent of size or roll."""
    x = pts[i]-pts[i+2]
    y = pts[i+1]-pts[i+3]
    a, b = math.hypot(*x), math.hypot(*y)
    if min(a, b) < 1.:
        return 0., 0.
    return math.log(a/b), float(x @ y)/(a*b)


def _measure(pts,basis,fw,fh):
    """Widths are projected on the photographed eye line, not canvas x."""
    x,y=(pts@basis.T).T
    def span(i,j):
        return (x[j]-x[i])/fw
    def depth(i,j):
        return (y[j]-y[i])/fh
    lw=span(33,133)
    rw=span(362,263)
    eyes=(lw+rw)*.5
    open_l=(y[145]-y[159])/fw
    open_r=(y[374]-y[386])/fw
    return np.array([
        span(127,356),span(234,454),span(93,323),span(132,361),span(58,288),
        span(172,397),span(136,365),span(176,400),span(148,377),
        depth(10,152),depth(17,152),depth(2,152),
        eyes,(open_l+open_r)*.5,span(133,362),span(98,327),
        depth(168,2),span(61,291),depth(0,17),depth(13,14),
        (y[61]-y[291])/fw,(lw-rw),(open_l-open_r),
        # Pin the side-to-side relationships of the nose, mouth and chin.
        (x[152]-(x[61]+x[291])*.5)/fw,
        (x[1]-(x[133]+x[362])*.5)/fw,
        (x[61]+x[291]-x[133]-x[362])*.5/fw,
        # Preserve each photographed iris, including off-axis projection.
        *_iris_shape(pts,469), *_iris_shape(pts,474),
    ],np.float64)


# Each row describes a different *direction* in normalized measurements.
# (overall, jaw, chin, cheek lift, eye width, eye height, bridge, nose width,
#  lower-third shortening, fullness). Identity and expression constrain these
# changes before fitting. Values are NOT raw slider positions.
_POLICIES={
    "vline":(1.00,1.00,.90,.87, .87,.69,.82,.93, .36,.28),
    "round":(.41,.48,-.38,.68, .25,1.25,.41,.67,1.00,.62),
    "strong":(.33,-.18,-.32,.81,1.10,-.20,.36,.20,-.30,.00),
    "long":(.95,.62,.46,.48,1.16,-.34,1.00,.98,-.45,.03),
    "wing":(.57,.72,1.04,1.00, 1.54,.17,.68,.83,-.02,1.32),
    "oval":(.49,.48,.11,.58, .37,.59,.55,.48, .14,.18),
}
# Tolerances are fractions of the source width or height. Limits on paired
# differences protect expression and do not force anatomical symmetry.
_TOL=np.array([.008,.006,.007,.009,.009,.007,.008,.006,.006,
               .009,.004,.006,.003,.0021,.0038,.0026,.004,.0037,.0028,.002,
               .002,.0025,.002,.004,.003,.0038,.012,.016,.012,.016])
_ACTIVE=("face_width","face_slim","v_face","jaw_width","chin_width","cheekbone_width",
         "temple_width","facial_lift","face_length","chin_length",
         "eye_size","eye_width","eye_height","eye_spacing","nose_width","nose_size",
         "nose_length","mouth_width","lip_size","eye_outer","eye_inner","lower_lid")
# Keep all magnitudes in plausible editable ranges even if two operators
# have almost identical derivatives, e.g. face_width and face_slim.
_LO=np.array([-38,0,-9,-38,-38,-35,-12,0,-32,-61,0,-22,-30,-26,-45,-29,-29,-23,-5,-6,-6,-8],float)
_HI=np.array([10,48,74,23,34,15,36,68,20,25,47,48,39,22,8,10,19,24,35,39,26,32],float)
_PRIOR=np.array([11,18,25,17,24,15,15,19,14,22,15,20,18,12,17,15,14,15,11,15,12,13],float)
_NAMES=("temples","upper","cheek","mid","lower","jaw","angle","chin","point",
        "height","chin_length","lower_length","eyes","lid","spacing","nose","nose_length",
        "mouth","lip","smile","mouth_skew","eye_skew","lid_skew","chin_skew","nose_skew","lip_skew",
        "iris_ratio_left","iris_shear_left","iris_ratio_right","iris_shear_right")


def _breadth(direction):
    """Limits for the selected treatment, never an estimate of identity."""
    if direction.startswith("m_"):
        return (.013, .024 if direction == "m_pop" else .018)
    if direction in ("adaptive", "neutral", "natural_general", "original"):
        return (.012, .018)
    return (.034, .055)


# Relative to the existing spatial and treatment policy. A horizontal
# emphasis should not automatically open the lids by the same percentage.
# Keep stronger options reachable above the regular desktop range.
_EYE_PROFILE = {
    # common width and aperture, then the corresponding strong settings
    "m_pop":      (.82, .60, .88, .68),
    "m_fresh":    (.94, .76, 1., .86),
    "m_business": (.95, .70, 1., .82),
    "m_defined":  (.98, .64, 1., .73),
    "m_classic":  (.94, .74, .98, .82),
    "f_soft":     (.83, .78, .96, .96),
    "f_polished": (.86, .82, .98, .95),
    "f_glam":     (.96, .82, 1., .93),
    "f_business": (.95, .80, .99, .90),
    "f_classic":  (.93, .80, .97, .89),
}


def _eye_profile(direction, form):
    # Per-photo suggestions already resolved a form. Follow it without
    # inferring any attributes from the face or changing neutral recipes.
    if direction in ("auto", "f_auto"):
        direction = {"oval": "f_classic", "round": "f_soft", "wing": "f_glam",
                     "vline": "f_polished", "long": "f_business"}.get(form)
    return _EYE_PROFILE.get(direction)


def _eye_targets(direction, form, gain):
    profile = _eye_profile(direction, form)
    if profile is None:
        return 1., 1.
    width, lid, high_width, high_lid = profile
    strong = _smooth(.70, 1., gain)
    return width + (high_width-width)*strong, lid + (high_lid-lid)*strong


def _goal(ori,aspect,style,stats,gain,policy=None,*,direction=""):
    side,lower,point,lift,eye,opening,bridge,nose,short,full=_POLICIES[style]
    jaw_factor,eye_factor,nose_factor,expression_factor,lift_factor=policy or (1.,)*5
    # These smooth bands temper ratios only where the *direction* is useful.
    # A face with a long lower third can be shortened and a narrow one can
    # retain its breadth, even when both use a slimming preset.
    compact=1.-_smooth(1.09,1.285,aspect)
    width_room=_smooth(.736,.815,ori[5])
    angle_room=_smooth(.629,.700,ori[6])
    chin_room=_smooth(.285,.328,ori[7])
    thin_base=1.-_smooth(.161,.186,ori[8])
    long_chin=_smooth(.131,.209,ori[10])
    long_lower=_smooth(.334,.419,ori[11])
    eye_room=1.-_smooth(.17,.22,ori[12])
    open_ratio=ori[13]/max(.06,ori[12])
    lid_room=1.-_smooth(.27,.45,open_ratio)
    nose_room=_smooth(.205,.27,ori[15])
    nose_len=_smooth(.276,.341,ori[16])
    wide_mouth=_smooth(.352,.453,ori[17])
    opening_hint=_smooth(.06,.23,stats.get("smile_gap",0.))
    smile=max(wide_mouth*(.56+.44*opening_hint),opening_hint)
    yaw=_smooth(.14,.47,stats["yaw_proxy"])
    delta=np.zeros_like(ori)
    # Preserve the smile: a naturally wider lower face during laughter is
    # not a reason to compress the corners or make the teeth narrower.
    capacity=(.32*width_room+.31*angle_room+.37*compact)*(1.-.37*smile)
    if lower<0:
        jaw=.020*(1.-width_room)*jaw_factor
    else:
        jaw=-lower*(.004+.082*capacity)*jaw_factor
    change=-side*(.004+.032*compact)*jaw_factor
    support=.52+.48*chin_room
    chin=-(.004+.025*chin_room)*point*jaw_factor*support
    if thin_base>.75 and chin<0:
        chin*=.52
    if style=="oval":
        # Fill in a shallow temple and keep lower-cheek width. V-line and
        # oval should not converge just because both lift the jaw a little.
        jaw*=.74+.25*width_room
        chin+=.005*(1.-chin_room)*jaw_factor
    if style=="round":
        change+=.010*(1.-compact)*jaw_factor
        jaw+=.009*(1.-width_room)*jaw_factor
    delta[:9]=[.22*change+.005*(1.-_smooth(.985,1.014,ori[0])),
               change,1.08*change,.48*change+.50*jaw,.21*change+.82*jaw,
               jaw, .87*jaw+.16*chin, chin, .37*chin]
    if style=="oval":
        delta[0]+=.009*(1.-_smooth(.985,1.025,ori[0]))*jaw_factor
        delta[2]-=.013*_smooth(.963,1.008,ori[2])*jaw_factor
    if style=="wing":
        # The cat-eye direction keeps cheekbones defined. Contrast comes
        # from the eye tails and the transition just below the zygoma.
        delta[2]*=.42
    head_limit, jaw_limit = _breadth(direction)
    # Budget the *combined* movement of adjacent fields. A requested
    # tapered jaw on a full lower face has more room than on a narrow one.
    delta[:3] = np.clip(delta[:3], -head_limit, head_limit)
    delta[3:7] = np.clip(delta[3:7], -jaw_limit*ori[3:7], jaw_limit*ori[3:7])
    # Shift only a small portion of the chin to keep the lower-lip groove.
    vertical=(.55*long_chin+.45*long_lower)
    if short>=0:
        lower_change=-(.002+.032*vertical)*short
    else:
        lower_change=.027*(1.-vertical)*(-short)
    lower_change*=1.-.57*smile
    h_change=.015*(compact-.38)*side
    if style=="round":
        h_change=-.027*_smooth(1.10,1.27,aspect)
    if style=="long":
        h_change=.024*compact
    delta[9:12]=[lower_change+h_change,.78*lower_change+.12*h_change,lower_change+.34*h_change]
    # A change measured relative to the whole head can be barely visible
    # on a wide eye or disproportionate on a small nose. Target fractions
    # of each original span, then solve for the interacting sliders.
    width_bias, lid_bias = _eye_targets(direction, style, gain)
    delta[12] = ori[12]*(.079+.014*eye_room)*(.86+.18*eye)*eye_factor*width_bias
    aperture = _smooth(.11,.245,open_ratio)
    lid = (.065+.042*opening)*(.79+.21*lid_room)*aperture
    delta[13] = ori[13]*lid*eye_factor*(1.-.38*smile)*lid_bias
    # Opening both eyes moves their inner corners. Keep the eye centres
    # near their original locations instead of pushing them apart.
    position = np.clip((.250-ori[14])*.11,-.003,.003)
    delta[14] = -.79*delta[12]+position*eye_factor
    delta[15] = -ori[15]*(.054+.021*nose_room)*(.85+.16*nose)*nose_factor
    delta[16] = -ori[16]*(.009+.020*nose_len*bridge+(.013 if style=="round" else 0.))*nose_factor
    # Keep a broad smile, and preserve the opening between the lips.
    width = {"strong":.025,"round":-.024,"wing":.017,"long":.009}.get(style,-.018)
    delta[17] = ori[17]*width*(1.-smile)*expression_factor
    fullness = (.048+.026*full)*(1.-.48*_smooth(.115,.159,ori[18]))
    delta[18] = ori[18]*fullness*(1.-.78*smile)*expression_factor
    delta[9:12]*=expression_factor
    delta[:12]*=1.-.45*yaw
    delta[12:20]*=1.-.21*yaw
    return ori+delta*gain,dict(broad=width_room,compact=compact,narrow_chin=1.-chin_room,
                             eyes=eye_room,mouth=smile,yaw=yaw,lower=vertical,nose=nose_room,
                             head_limit=head_limit,jaw_limit=jaw_limit)


# Reuse a local derivative across six look thumbnails and strength drags.
# No source path, landmark arrays, images or per-person choices are retained.
_DERIVATIVES=OrderedDict()
_DERIVATIVES_LOCK=Lock()


def _responses(face,width,height,position,basis,fw,fh,origin):
    key=(width,height,hashlib.blake2s(position.tobytes(),digest_size=16).digest())
    with _DERIVATIVES_LOCK:
        J=_DERIVATIVES.get(key)
        if J is not None:
            _DERIVATIVES.move_to_end(key)
            return J
    columns=[]
    for k in _ACTIVE:
        amount=10.
        fields=detail_fields(face,_checked_values({k:amount}),width,height)
        xy=_warp(position,fields,width,height)
        columns.append((_measure(xy,basis,fw,fh)-origin)/amount)
    J=np.column_stack(columns)
    J.setflags(write=False)
    with _DERIVATIVES_LOCK:
        _DERIVATIVES[key]=J
        while len(_DERIVATIVES)>16:
            _DERIVATIVES.popitem(last=False)
    return J


def _solve(J,rhs,pref,lower,upper,sigma,tolerance=_TOL):
    """Regularized, box-constrained least squares on the actual warp responses."""
    A=J/tolerance[:,None]
    y=rhs/tolerance
    penalty=1./np.maximum(.5,sigma)
    weights=A.T@A+np.diag(penalty*penalty)
    target=A.T@y+pref*(penalty*penalty)
    # A small system; use projected coordinate sweeps after the first solve
    # to bring a constrained variable's neighbours back toward the data.
    x=np.clip(np.linalg.solve(weights,target),lower,upper)
    for _ in range(8):
        old=x.copy()
        for i in range(len(x)):
            new=x[i]+(target[i]-weights[i]@x)/weights[i,i]
            x[i]=min(upper[i],max(lower[i],new))
        if max(abs(x-old))<.001:
            break
    return x


def _guard(old,after,basis,fw,fh,demand,stats,form):
    """Bound the joint result in landmark space, not individual slider units."""
    p=old@basis.T
    q=after@basis.T
    width_room=demand["broad"]
    smile=demand["mouth"]
    narrow=demand["narrow_chin"]
    contact=stats.get("contour_contact",0.)
    def rel(l,s,fn):
        a=fn(p)
        b=fn(q)
        return abs(b-a)/max(l,abs(a))/s
    jaw_room=(.067+.025*width_room-.013*narrow)*(1.-.34*smile)*(1.-.40*contact)
    jaw_room=min(jaw_room,demand["jaw_limit"])
    limits={
        "jaw":max(rel(.4*fw,jaw_room,lambda a:a[j,0]-a[i,0])
                  for i,j in ((58,288),(172,397),(136,365))),
        "chin":max(rel(.12*fw,.071,lambda a:a[400,0]-a[176,0]),
                   rel(.11*fh,.079,lambda a:a[152,1]-a[17,1])),
        "smile":max(rel(.2*fw,.031-.012*smile,lambda a:a[291,0]-a[61,0]),
                    rel(.05*fh,.07,lambda a:a[14,1]-a[13,1]),
                    rel(.05*fh,.09,lambda a:a[17,1]-a[0,1])),
        "open":max(rel(.042*fw,.116-.040*smile,lambda a:a[j,1]-a[i,1])
                   for i,j in ((159,145),(386,374))),
        "eyes":max(rel(.145*fw,.098,lambda a:a[j,0]-a[i,0])
                   for i,j in ((33,133),(362,263))),
        "nose":rel(.18*fw,.078,lambda a:a[327,0]-a[98,0]),
        "balance":abs((q[172,0]+q[397,0]-2*q[1,0])-
                      (p[172,0]+p[397,0]-2*p[1,0]))/fw/.026,
        "head":max(rel(.75*fw,demand["head_limit"],lambda a:a[j,0]-a[i,0])
                   for i,j in ((234,454),(93,323))),
    }
    return {k:float(v) for k,v in limits.items()}


def fit(face,width,height,form,stats,amount,policy=None):
    """Return a full replacement vector plus a short, non-identifying explanation."""
    empty={k:0. for k in beauty.SHAPE_KEYS}
    if form=="none" or not amount:
        return empty,{"reason":"保留原有比例","applied":False}
    gain=beauty.shape_gain(stats,amount)
    frame=_frame(face,width,height) if gain else None
    if frame is None or not gain:
        return {},{"reason":"局部缺失或姿态受限，保留比例","applied":False}
    old,basis,fw,fh=frame
    ori=_measure(old,basis,fw,fh)
    if not (.41<ori[5]<1.12 and .11<ori[12]<.33 and .075<ori[15]<.47
            and .135<ori[17]<.68 and .019<ori[13]<.18):
        return {},{"reason":"部分五官比例无法可靠测量","applied":False}
    x,y=(old@basis.T).T
    eye_level=(y[33]+y[133]+y[362]+y[263])*.25
    projection=(y[1]-eye_level)/fh
    chin_up=_smooth(.043,.074,(y[2]-y[1])/fh)*(1.-_smooth(.115,.224,projection))
    looking_down=_smooth(.291,.362,projection)*_smooth(.243,.352,(y[1]-.5*(y[234]+y[454]))/fh)
    tilt=max(chin_up,looking_down)
    min_view=min(stats.get("eye_visibility_left",1.),stats.get("eye_visibility_right",1.))
    if (stats["yaw_proxy"]>.42 and (min_view<.6 or fh>1.42*fw)) or tilt>.94:
        return {},{"reason":"仰俯角度或侧转过大，保留比例","applied":False}
    # A strongly projected or partially closed eye is not a small eye.
    canthus=(y[133]+y[362]-y[33]-y[263])/(2.*fw*ori[12])
    aperture=min(y[145]-y[159],y[374]-y[386])/(fw*ori[12])
    eye_room=_smooth(.108,.259,aperture)
    brow_gap=(eye_level-.5*(y[105]+y[334]))/(fw*ori[12])
    brow_space=(x[336]-x[107])/fw
    bridge_room=_smooth(.081,.130,(x[417]-x[193])/fw)
    tone=policy or (1.,)*5
    jaw_factor,eye_factor,nose_factor,expression_factor,lift_factor=tone
    contact=stats.get("contour_contact",0.)
    fingers=stats.get("hand_jaw",0.)
    chin_block=max(stats.get("chin_contact",0.),.65*fingers)
    # Separate feature definition from jaw taper. Even the restrained
    # directions have a usable eye/nose range when the user asks for it.
    direction=stats.get("fit_direction","")
    head_limit,_=_breadth(direction)
    if head_limit<.02:
        jaw_factor=min(jaw_factor,.40 if direction=="m_pop" else .30)
    eye_factor=.56+.44*eye_factor
    nose_factor=.55+.45*nose_factor
    expression_factor=.46+.54*expression_factor
    jaw_factor*=1.-.54*tilt
    eye_factor*=(1.-.43*tilt)*(.51+.49*eye_room)
    expression_factor*=1.-.64*tilt
    nose_factor*=1.-.61*tilt
    frontal=(1.-_smooth(.18,.42,stats["yaw_proxy"]))*(1.-.53*contact)*(1.-tilt)
    target,bands=_goal(ori,fh/fw,form,stats,gain,
                     (jaw_factor*(1.-.60*contact),eye_factor,nose_factor,expression_factor,lift_factor),
                     direction=direction)
    initial=beauty.form_patch(form,stats,amount)
    # Independent parameters not part of the ratio solver can still move
    # measured anatomy. Probe them first and subtract that response.
    prior=dict(initial)
    def mod(keys,factor):
        for k in keys.split():
            prior[k]*=factor
    mod("v_face chin_width jaw_width face_width cheekbone_width face_slim",
        jaw_factor*(1.-.45*bands["mouth"])*(1.-.68*contact))
    mod("facial_lift",lift_factor*(1.-.37*bands["mouth"])*(1.-.68*contact))
    mod("eye_size eye_width eye_height eye_tilt eye_outer eye_inner lower_lid eye_vertical eye_spacing",
        eye_factor*(1.-.39*bands["mouth"]))
    mod("nose_width nose_bridge nose_size nose_length",nose_factor)
    mod("nose_bridge",.52+.76*bridge_room)
    mod("brow_height brow_angle brow_spacing",eye_factor**.65*(1.-.38*bands["yaw"]))
    mod("brow_height",(.45+.80*_smooth(.79,1.06,brow_gap) if prior["brow_height"]>0
                        else 1.28-.78*_smooth(.85,1.15,brow_gap)))
    mod("brow_spacing",(.50+.66*_smooth(.189,.241,brow_space) if prior["brow_spacing"]<0
                         else 1.1-.71*_smooth(.211,.253,brow_space)))
    rise=1.-_smooth(.114,.246,canthus)
    if form=="wing":
        mod("eye_tilt",.32+.48*rise+frontal*(.19+.49*rise))
        mod("eye_outer",.84+.79*frontal)
        mod("brow_angle",.75+.59*frontal)
    elif form=="strong":
        mod("eye_tilt",.44+.52*rise)
    elif form=="round":
        mod("eye_tilt",.20+_smooth(.06,.198,canthus))
        mod("lower_lid",eye_room)
    elif prior["eye_tilt"]>0:
        mod("eye_tilt",.46+.70*rise)
    if form=="oval":
        mod("jaw_width v_face",.67)
        mod("temple_width",.72+.57*(1.-_smooth(.967,1.014,ori[0])))
    if form=="long":
        mod("face_length chin_length",.36+.72*bands["compact"])
    mod("facial_lift",1.-.34*tilt)
    mod("mouth_width lip_size upper_lip lower_lip mouth_vertical",
        expression_factor*(1.-.83*bands["mouth"]))
    mod("face_length chin_length forehead_height",expression_factor)
    mod("temple_width forehead_width",jaw_factor*(1.-.52*contact))
    if head_limit<.02:
        mod("upper_lip lower_lip eye_tilt eye_outer eye_inner brow_angle",.68)
    for k,v in prior.items():
        prior[k]=float(np.clip(v,-100.,100.))
    static={k:v for k,v in prior.items() if k not in _ACTIVE}
    def projection(values):
        return _warp(old,detail_fields(face,_checked_values(values),width,height),width,height)
    def observe(values):
        return _measure(projection(values),basis,fw,fh)
    fixed=observe(static)
    response=_responses(face,width,height,old,basis,fw,fh,ori)
    preference=np.array([prior[k] for k in _ACTIVE])
    sigma=_PRIOR*max(.12,gain)*1.5
    lo=_LO*gain
    hi=_HI*gain
    for name in ("jaw_width","face_width","v_face","chin_width","cheekbone_width"):
        idx=_ACTIVE.index(name)
        lo[idx]*=1.-.51*contact
        hi[idx]*=1.-.51*contact
    # Lid height is just a fraction of eye width. Use a relative error
    # budget for this short span, otherwise uniform scale follows width
    # alone, even for a style with a deliberately smaller lid target.
    tol=_TOL
    if _eye_profile(direction, form) is not None:
        tol=tol.copy()
        tol[13]=np.clip(.014*ori[13],.00068,.0016)
    val=_solve(response,target-fixed,preference,lo,hi,sigma,tol)
    def unpack(v):
        return {**static,**{k:float(x) for k,x in zip(_ACTIVE,v)}}
    # Evaluate the non-linear field composition, then update around this
    # solution once. The prior limits antagonistic corrections.
    now=observe(unpack(val))
    update=_solve(response,target-now+response@val,preference,lo,hi,sigma,tol)
    values=unpack(val*.31+.69*update)
    limited=set()
    if fingers>.10:
        # Let the eyes, nose and makeup carry the style if the jaw touches
        # bare fingers. A broad squeeze would bend the entire hand with it.
        keep=1.-.83*_smooth(.19,1.,fingers)
        for key in ("v_face","face_slim","jaw_width","face_width","cheekbone_width","facial_lift"):
            values[key]*=keep
        for key in ("chin_length","chin_width","face_length"):
            values[key]*=1.-.92*_smooth(.18,.92,chin_block)
        limited.add("contact")
    for _ in range(3):
        result=projection(values)
        bounds=_guard(old,result,basis,fw,fh,bands,stats,form)
        if max(bounds.values())<=1.015:
            break
        def cap(labels,keys):
            peak=max(bounds[k] for k in labels.split())
            if peak>1.:
                limited.update(k for k in labels.split() if bounds[k]>1.)
                for k in keys.split():
                    values[k]*=.95/peak
        cap("jaw chin head balance","v_face face_slim jaw_width chin_width face_width cheekbone_width facial_lift temple_width")
        cap("chin","chin_length face_length")
        cap("eyes open","eye_size eye_height eye_width lower_lid eye_tilt eye_inner eye_outer")
        cap("smile","mouth_width mouth_vertical upper_lip lower_lip lip_size jaw_width")
        cap("nose","nose_bridge nose_width nose_size nose_length")
    # A difficult overlapping configuration may still violate the joint
    # envelope. Apply one final conservative attenuation to this person only.
    bounds=_guard(old,projection(values),basis,fw,fh,bands,stats,form)
    if max(bounds.values())>1.035:
        factor=.95/max(bounds.values())
        values={k:v*factor for k,v in values.items()}
    adjusted={k:float(round(v,1)) if abs(v)>.15 else 0. for k,v in values.items()}
    from .jaw_edge import recommend
    flow=recommend(stats,adjusted["v_face"])
    if flow:
        candidate={**adjusted,**flow}
        if max(_guard(old,projection(candidate),basis,fw,fh,bands,stats,form).values())<=1.035:
            adjusted=candidate
    measured=observe(adjusted)
    deltas={_NAMES[i]:round(float((measured[i]-ori[i])/max(.01,ori[i])*100),2)
            for i in (1,5,7,10,12,13,15,17)}
    notes=[]
    if tilt>.36:
        notes.append("减弱仰俯视角拉伸")
    if bands["mouth"]>.51:
        notes.append("保留笑容宽度")
    if fingers>.47:
        notes.insert(0,"保护托腮处的手指")
    elif contact>.46:
        notes.append("减弱贴脸边缘位移")
    if bands["compact"]<.26:
        notes.append("避免拉长脸型")
    elif bands["broad"]>.56:
        notes.append("整理下颌转角")
    if bands["narrow_chin"]>.76:
        notes.append("保留下巴宽度")
    if bands["eyes"]<.24:
        notes.append("限制眼部放大")
    if not notes:
        notes.append("按面颊宽度与下庭调整")
    return adjusted,dict(applied=True,reason="、".join(notes[:2]),limited=sorted(limited),
                         predicted_delta_pct=deltas)


def predicted(face,width,height,before,after,*,local=False):
    """Estimate the change between two actual recipes, including user trims."""
    frame=_frame(face,width,height,local=local)
    if not frame:
        return None
    old,basis,fw,fh=frame
    def observe(p):
        fields=detail_fields(face,_checked_values(p),width,height)
        return _measure(_warp(old,fields,width,height),basis,fw,fh)
    a,b=observe(before),observe(after)
    # The inspector always reads jaw, eyes and nose. For a cropped
    # outline, report the displacement of the two observed jaw samples,
    # even though no contour control is enabled in this mode.
    indices = (5,12,13,15,17) if local else (1,5,7,10,12,13,15,17)
    return {_NAMES[i]:round(float((b[i]-a[i])/max(.01,a[i])*100),2) for i in indices}


OUTLINE_KEYS=("v_face","chin_width","chin_length")


def outline_eligible(stats):
    """Explicit lower-contour mode can operate without an unobstructed iris."""
    return bool(stats and stats.get("width_proxy",0.)>=70. and
                stats.get("yaw_proxy",1.)<.374 and stats.get("roll_proxy",1.)<.55
                and .88<stats.get("face_ratio",0.)<1.43
                and stats.get("occlusion_hint",1.)<.069
                and stats.get("hand_lips",0.)<.76 and stats.get("hand_jaw",0.)<.57
                and not stats.get("cut_mouth") and not stats.get("cut_face") and not stats.get("cut_outline")
                and not stats.get("occluded_features"))


def caution(stats,*,outline=False):
    """Explain the measured limits of automatic geometry without diagnosing the subject."""
    if not stats or not stats.get("width_proxy"):
        return "未找到可靠的面部区域"
    if (stats.get("cut_face") or stats.get("cut_mouth") or stats.get("cut_outline")
            or (not outline and stats.get("cut_eyes"))):
        return "部分轮廓超出画面"
    if stats.get("hand_eyes",0.)>.58 or stats.get("hand_lips",0.)>.76:
        return "手部可能挡住五官"
    if outline and stats.get("hand_jaw",0.)>=.57:
        return "手部靠近下颌"
    if stats.get("occluded_features"):
        return "五官有明显遮挡"
    if stats["width_proxy"]<(70 if outline else 100):
        return "人脸在画面中过小"
    if stats.get("yaw_proxy",0.)>=(.374 if outline else .49):
        return "侧脸轮廓不完整"
    if stats.get("roll_proxy",0.)>=(.55 if outline else .38):
        return "头部倾斜幅度较大"
    if not outline:
        if stats.get("eye_frame_risk",0.)>=.45:
            return "镜框或发丝影响眼周定位"
        if not stats.get("eye_geometry_ok",True):
            return "眼睛开合或角度影响定位"
    return "下颌轮廓定位受限" if outline else "局部轮廓定位受限"


def outline(face,width,height,form,stats,amount,policy=None):
    """Only three lower-face sliders. Do not propose eye, nose or lip edits."""
    empty={k:0. for k in OUTLINE_KEYS}
    if form=="none" or not amount:
        return empty,{"reason":"保留原有下颌","applied":False}
    frame=_frame(face,width,height) if outline_eligible(stats) else None
    unavailable={"reason":"下颌有遮挡或定位不稳定","applied":False}
    if frame is None:
        return {},unavailable
    pos,basis,fw,fh=frame
    x,y=(pos@basis.T).T
    eyes=(y[33]+y[133]+y[263]+y[362])*.25
    if ((y[1]-eyes)/fh<.165 or (y[1]-eyes)/fh>.332 or
            (y[2]-y[1])/fh>.065 or (y[17]-eyes)/fh<.275):
        return {},unavailable
    ori=_measure(pos,basis,fw,fh)
    if not (.53<ori[5]<1.03 and .196<ori[7]<.457 and .085<ori[10]<.26
            and .15<ori[17]<.61):
        return {},unavailable
    gain=(amount*.01*(.65+.35*_smooth(68.,160.,fw))*
          (1.-.44*_smooth(.12,.38,stats["yaw_proxy"]))*(1.-.49*stats.get("contour_contact",0.)))
    goal,demand=_goal(ori,fh/fw,form,stats,gain,policy)
    jaw,_,_,expr,_=policy or (1.,)*5
    base={"vline":(42.,-17.,-6.),"round":(13.,15.,-29.),"strong":(-11.,18.,8.),
          "long":(22.,-16.,12.),"wing":(29.,-21.,2.),"oval":(16.,3.,-5.)}[form]
    pref=np.float64(base)*[jaw,jaw,expr]*gain
    # Lower-face-only directions favour small, smooth changes. The solve
    # uses the same target as the complete look and a distinct response.
    matrix=_responses(face,width,height,pos,basis,fw,fh,ori)[:,[_ACTIVE.index(k) for k in OUTLINE_KEYS]]
    v=_solve(matrix,goal-ori,pref,np.array([-15.,-37.,-34.])*gain,
             np.array([57.,34.,18.])*gain,np.array([14.,23.,16.])*max(.08,gain))
    limited=set()
    for i in range(3):
        values={k:round(float(x),1) for k,x in zip(OUTLINE_KEYS,v)}
        q=_warp(pos,detail_fields(face,_checked_values(values),width,height),width,height)
        # Even where a lens passes below an eye, no automatic field may
        # reach the eyelid or the bridge of a frame.
        if np.max(np.linalg.norm((q-pos)[y<=eyes+.115*fh],axis=1),initial=0.)>.001:
            return {},unavailable
        checks=_guard(pos,q,basis,fw,fh,demand,stats,form)
        peak=max(checks.values())
        if peak<=1.008:
            break
        limited.update(k for k,d in checks.items() if d>1.)
        v*=.92/peak
    else:
        return {},unavailable
    return values,dict(applied=True,reason="仅调下颌和下巴，保留眉眼比例",limited=sorted(limited),
                       predicted_delta_pct=predicted(face,width,height,{},values))
