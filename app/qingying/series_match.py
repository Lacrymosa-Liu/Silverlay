"""Reference-guided light and colour for a series under the same lighting.

Use robust samples, not face matching. Never copy the reference's landmarks,
skin, expression, cosmetics, masks, timestamps, crop or local brush geometry.
Corrections become ordinary bounded, editable slider values.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import engine,recipe
from .portrait_specs import EXTRA_GEOMETRY
from .segmentation import _semantic
from .styles import materialize_portrait_style

_LUMA=np.array([.2126,.7152,.0722],np.float32)
_NON_TONE=frozenset((*recipe.GEOMETRY_PARAMS,*EXTRA_GEOMETRY,*recipe.hair_specs.SHAPE,"hairline_shift","lens_distortion"))


def _colors(rgb,area):
    ix=np.flatnonzero(area)
    if len(ix)<max(64,area.size*.0015):
        return None
    values=rgb.reshape(-1,3)[ix[::max(1,len(ix)//26000)]]
    lum=values@_LUMA
    q25,median,q75,q94=np.percentile(lum,[25,50,75,94])
    diffuse=values[(lum>=q25)&(lum<=q75)]
    if not len(diffuse):
        return None
    rgb_med=np.median(diffuse,axis=0).astype(np.float32)
    lab=cv2.cvtColor(rgb_med.reshape(1,1,3),cv2.COLOR_RGB2Lab)[0,0]
    return dict(y=round(float(.78*median+.22*q75),5),peak=round(float(q94),5),
                chroma=[float(lab[1]),float(lab[2])],rgb=[round(float(x),5) for x in rgb_med],
                area=round(float(len(ix)/area.size),5))


def observations(doc,params,state,*,edge=676,cancel=lambda:False):
    """Evaluate colour before geometric relocation, including existing edits."""
    proxy=engine.prepare_preview(doc,edge)
    h,w=proxy.height,proxy.width
    p=materialize_portrait_style(params)
    p.update({k:0. for k in _NON_TONE})
    p.update(film_date=False,film_border="none",film_grain=0.,sharpness=0.)
    s=recipe.validate_portrait_state(state)
    for person in s.get("people",[]):
        person["params"]={k:v for k,v in person["params"].items() if k not in _NON_TONE}
    for key in ("liquify","liquify_protect","frame","hairline"):
        s.pop(key,None)
    image,_=engine.render_with_alpha(proxy,p,portrait_state=s,cancel_check=cancel)
    base=engine.linear_to_srgb(proxy.rgb)
    stack,_=_semantic(proxy)
    conf=cv2.resize(stack,(w,h),interpolation=cv2.INTER_LINEAR)
    allowed=(proxy.alpha>.98) if proxy.alpha is not None else np.ones((h,w),bool)
    hairline=(conf[...,2].astype(np.uint16)+conf[...,3])>204
    span=np.ptp(base,axis=2)
    y=base@_LUMA
    skin=hairline & allowed & (y>.095)&(y<.925)&(span<.52)
    white=allowed & (conf[...,4]>176) & (y>.5) & (span<.17)
    background=allowed & (conf[...,0]>228)
    groups=dict(skin=skin,face=skin&(conf[...,3]>195),body=skin&(conf[...,2]>195),
                white=white,background=background)
    if skin.mean()<.008:
        # Landscapes and product photography: allow neutral samples without
        # inventing people. Exclude the brightest specular reflections.
        groups["neutral"]=allowed & (y>.45)&(y<.88)&(span<.086)
    stats={}
    for key,region in groups.items():
        before=_colors(base,region)
        after=_colors(image,region)
        if before and after:
            stats[key]={"before":before,"after":after}
    return stats


def _clamp(value,limit):
    return max(-limit,min(limit,float(value)))


def _color_distance(a,b):
    return math.dist(a["before"]["chroma"],b["before"]["chroma"])


def _neutral_confidence(left,right):
    """A small strip of a top and a full-length dress may be different fabrics.

    Reduce the influence of tiny, cropped, differently coloured or clipped
    samples instead of forcing the set to match the darkest visible swatch.
    Confidence depends on region geometry and light, not the sitter.
    """
    sa,sb=(x["before"].get("area",.025) for x in (left,right))
    small,large=sorted((max(0.,sa),max(0.,sb)))
    support=math.sqrt(min(1.,small/.012))
    framing=min(1.,2.5*small/max(.001,large))**.56
    cast=min(1.,max(0.,(15.-_color_distance(left,right))/11.))
    peak=max(left["before"]["peak"],right["before"]["peak"])
    headroom=max(.20,min(1.,(.999-peak)/.055))
    return support*framing*cast*headroom


def _log_ratio(rgb,channel):
    r,g,b=map(lambda x:max(.08,x),rgb)
    return math.log(r/b) if channel=="rb" else math.log(math.sqrt(r*b)/g)


def _luma(ref,measured):
    return ref["after"]["y"]-measured["after"]["y"]


def _logit(y):
    y=max(.04,min(.96,y))
    return math.log(y/(1-y))


def fit(params,reference,measured,*,strength=85.,light=True,scene=True):
    """Bounded light balancing. Skip incompatible colours and missing groups."""
    values=recipe.validate_params(params)
    a=recipe._number(strength,0,100,"match_strength")*.01
    changes={}
    used=[]
    def adjust(key,offset):
        lo,hi=recipe._RANGES[key]
        before=values[key]
        delta=round(float(offset),2 if "exposure" in key else 1)
        if not delta:
            return 0.
        values[key]=max(lo,min(hi,round(before+delta,6)))
        if values[key]!=before:
            changes[key]=values[key]
        return values[key]-before
    if not a:
        return values,dict(groups=[],patch={})
    common=set(reference).intersection(measured)
    global_ev=0.
    shift=tint=0.
    reference_white=next((x for x in ("white","neutral") if x in common
                          and _color_distance(reference[x],measured[x])<15.),None)
    confidence=(_neutral_confidence(reference[reference_white],measured[reference_white])
                if reference_white else 0.)
    if confidence<.05:
        reference_white=None
    if light and reference_white:
        left=reference[reference_white]["after"]
        right=measured[reference_white]["after"]
        # Estimate only a small residual cast from diffuse whites. Never use
        # skin as white, especially for mixed people or low-key portraits.
        shift=a*_clamp((_log_ratio(left["rgb"],"rb")-_log_ratio(right["rgb"],"rb"))*193.,8.)
        tint=a*_clamp((_log_ratio(left["rgb"],"gm")-_log_ratio(right["rgb"],"gm"))*312.,8.)
        shift=adjust("temperature",shift*math.sqrt(confidence))
        adjust("tint",tint*math.sqrt(confidence))
        used.append("neutral_cast")
        global_ev=a*_clamp(math.log2(max(left["y"],.08)/max(right["y"],.08))*.92,.23)
        if (right["peak"]>.95 or
                ("skin" in measured and measured["skin"]["after"]["peak"]>.935)):
            global_ev=min(0.,global_ev)
        global_ev=adjust("exposure",global_ev*confidence)
    if scene and "skin" in common and _color_distance(reference["skin"],measured["skin"])<15:
        ref,current=reference["skin"],measured["skin"]
        # Restrict balancing to small variations of the same light, never
        # normalize complexion across a mixed group of different people.
        delta=_luma(ref,current)
        original_delta=abs(ref["before"]["y"]-current["before"]["y"])
        # Even in a matching set do not force one person's skin toward
        # another person's absolute brightness. Large differences can be
        # the subject's actual complexion, not exposure error.
        reliability=max(.0,min(1.,(.108-original_delta)/.074))
        same_light=(ref["after"]["y"]-ref["before"]["y"])-(current["after"]["y"]-current["before"]["y"])
        relative=_clamp(same_light,.025)
        delta=delta*reliability+relative*(1.-reliability)
        lift_headroom=max(.09,min(1.,(current["before"]["y"]-.23)/.25))
        residual=a*_clamp(delta,.069)*(lift_headroom if delta>0 else 1.)-global_ev*current["after"]["y"]*.30
        correction=_clamp(residual*7.4,.44)
        if current["after"]["peak"]>.925:
            correction=min(correction,0.)
            residual=min(residual,0.)
        correction=adjust("subject_exposure",correction)
        adjust("complexion",_clamp(residual*205.,14.))
        used.append("skin")
    else:
        correction=0.
    if scene and reference_white=="white":
        ref=reference["white"]["after"]
        now=measured["white"]["after"]
        # EV here uses the garment pass's photographic highlight shoulder.
        projected=now["y"]*(2**(.445*global_ev))
        ev=(_logit(ref["y"])-_logit(projected))/(math.log(2)*.48)
        amount=_clamp(a*ev*confidence-correction,.84*a*math.sqrt(confidence))
        if now["peak"]>=.965:
            amount=min(amount,0.)
        adjust("fabric_exposure",amount)
        used.append("white")
    if scene and "background" in common:
        ref,target=reference["background"],measured["background"]
        left,right=ref["after"],target["after"]
        if (min(left["y"],right["y"])>.08 and _color_distance(ref,target)<18
                and abs(ref["before"]["y"]-target["before"]["y"])<.105):
            exposure=math.log2(left["y"]/right["y"])*1.90
            adjust("bg_exposure",a*_clamp(exposure,.34)-global_ev)
            adjust("bg_temperature",a*_clamp((_log_ratio(left["rgb"],"rb")-
                    _log_ratio(right["rgb"],"rb"))*130.,9.)-shift)
            used.append("background")
    return recipe.validate_params(values),{"groups":used,"patch":changes,
                                          "neutral_confidence":round(confidence,4)}


def reference_for(item,*,cancel=lambda:False):
    from .batch import _open
    if cancel():
        raise engine.RenderCancelled()
    doc=_open(item,False)
    stats=observations(doc,item.params,item.state,cancel=cancel)
    if not stats:
        raise ValueError("主图中没有可用的光色参考区域")
    return dict(regions=stats,sha256=doc.source_hash,path=item.path)


def match(doc,params,state,anchor,*,strength=85.,options=None,cancel=lambda:False):
    options=options or {}
    current=observations(doc,params,state,cancel=cancel)
    p,report=fit(params,anchor["regions"],current,strength=strength,light=options.get("include_light",True),
                 scene=options.get("include_scene",True))
    report["reference_hash"]=anchor["sha256"]
    report["strength"]=strength
    report["measured"]=current
    return p,report
