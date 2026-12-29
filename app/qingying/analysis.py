"""Per-image edit suggestions. ML localizes features, measurements set amounts.

The optional men's/women's style recommendation may be overridden per sitter.
The resulting edits are absolute repeatable recipe values, without identities.
"""
from __future__ import annotations

from copy import deepcopy
from collections import OrderedDict
import json
import threading
import math

import cv2
import numpy as np

from . import engine, recipe, commercial, beauty, treatments, grooming, person_style
from .portrait import make_skin_mask
from .styles import materialize_portrait_style

INTENTS = {**commercial.INTENTS,"balance":"光色校正","portrait":"质感精修","studio":"写真精修","glow":"清透柔光","editorial":"光影塑形"}
Y = np.array([.2126,.7152,.0722],np.float32)


def _clamp(x,a=0.,b=1.):
    return max(a,min(float(x),b))


def _wb(rgb,lum,valid):
    # Trust a cast only when it repeats across well-exposed low-chroma patches.
    mx = rgb.max(axis=2)
    span = mx-rgb.min(axis=2)
    neutral = valid & (lum>.34) & (mx<.95) & (span < (.105*lum+.022))
    count = int(neutral.sum())
    fraction = count/max(1,int(valid.sum()))
    if count<100 or fraction<.006:
        return 0.,0.,0.
    pix = rgb[neutral]
    diff = np.stack([pix[:,2]-pix[:,0],pix[:,1]-.5*(pix[:,0]+pix[:,2])],axis=1)
    median = np.median(diff,axis=0)
    mad = np.median(np.abs(diff-median),axis=0).mean()
    confidence = _clamp(fraction/.065)*_clamp(1.2-float(mad)*26)
    return (_clamp(median[0]*315,-11,11)*confidence,
            _clamp(median[1]*520,-9,9)*confidence,confidence)


def _noise(rgb,y,valid):
    # Flat area MAD, excluding edge responses, deep shadows and clipping.
    smooth = cv2.GaussianBlur(y,(5,5),1.25)
    edges = np.abs(cv2.Sobel(smooth,cv2.CV_32F,1,0))+np.abs(cv2.Sobel(smooth,cv2.CV_32F,0,1))
    pick = valid & (edges<.055) & (y>.075) & (y<.9)
    high = y-cv2.GaussianBlur(y,(3,3),.8)
    if int(pick.sum())<120:
        return 0.,0.,0.
    noise = float(np.median(np.abs(high[pick]))*1.4826*255)
    chroma = rgb[...,0]-rgb[...,2]
    hc = chroma-cv2.GaussianBlur(chroma,(5,5),1.25)
    color = float(np.median(np.abs(hc[pick]))*1.4826*255)
    focus = float(np.percentile(edges[valid],95)) if valid.any() else 0.
    return noise,color,focus


def _skin_stats(rgb,y,skin,face):
    points = np.asarray(face["landmarks"],np.float32)*[rgb.shape[1],rgb.shape[0]]
    from .eye_makeup import eye_safety
    from .portrait_meter import measure,conditions
    eyes=eye_safety(rgb,face)
    # Bounds and posture decide whether *optional* reshaping is appropriate.
    left = np.linalg.norm(points[1]-points[234])
    right = np.linalg.norm(points[1]-points[454])
    yaw = abs(left-right)/max(1.,left+right)
    width = np.linalg.norm(points[234]-points[454])
    pitch = abs(points[33,1]-points[263,1])/max(1.,np.linalg.norm(points[33]-points[263]))
    selected = skin>.62
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2Lab)
    light = y[selected]
    p10,p50,p90,p98 = np.percentile(light,[10,50,90,98])
    y0 = cv2.GaussianBlur(y,(0,0),max(1.,width*.012))
    y1 = cv2.GaussianBlur(y,(0,0),max(.5,width*.002))
    uneven = np.percentile(np.abs(y1-y0)[selected],80)
    a,b = np.median(lab[selected,1:],axis=0)
    red = lab[...,1]-cv2.GaussianBlur(lab[...,1],(0,0),max(1.,width*.032))
    spots = float(((red[selected]>3.)&((y-y0)[selected]<-.008)).mean())
    line = cv2.morphologyEx(y,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(5,5)))
    obstruction = float((line[selected]>.091).mean())
    stats=dict(skin=float(p50),skin_low=float(p10),skin_high=float(p90),skin_peak=float(p98),
                uneven=float(uneven),red_points=spots,occlusion_hint=obstruction,red=float(a),yellow=float(b),
                yaw_proxy=float(yaw),roll_proxy=float(pitch),width_proxy=float(width),
                shape_ok=bool(width>=112 and yaw<.23 and pitch<.34 and obstruction<.06 and eyes["eye_geometry_ok"]),
                **eyes,**measure(rgb,lab,selected,points))
    stats.update(conditions(stats))
    stats.update(grooming.brow_measure(lab,points))
    from .jaw_edge import observe
    stats.update(observe(rgb,face,stats))
    return stats


def _protect_gaze(proposal,stats):
    if stats is None:
        return
    visible=max(stats.get("eye_visibility_left",1.),stats.get("eye_visibility_right",1.))
    eye_obstruction=_clamp((stats.get("hand_eyes",0.)-.1)/.49)
    mouth_obstruction=_clamp((stats.get("hand_lips",0.)-.18)/.58)
    if stats.get("covered_nose") or stats.get("hand_nose",0.)>.38:
        for k in ("nose_light","nose_lines","nasolabial"):
            if k in proposal:
                proposal[k]=0.
    if stats.get("cut_mouth") or stats.get("occluded_features") or stats.get("covered_lips"):
        mouth_obstruction=1.
    if (stats.get("cut_eyes") or stats.get("occluded_features") or
            stats.get("covered_left_eye") or stats.get("covered_right_eye")):
        eye_obstruction=1.
    if mouth_obstruction:
        for k in ("lip_brighten","lip_saturation","lip_tint","lip_lines","teeth_whiten","mouth_lines","marionette_lines"):
            if k in proposal:
                proposal[k]*=1.-mouth_obstruction
        if mouth_obstruction>=1.:
            proposal.pop("lip_color",None)
    visible*=1.-eye_obstruction
    for k in ("eye_liner","eye_shadow","lower_lid_light","brow_tail","brow_tone"):
        if k in proposal:
            proposal[k]*=min(1.,visible*1.65)
    for k in ("eye_brighten","eye_detail","eye_white","eye_redness","eye_iris","eye_catchlight"):
        if k in proposal:
            proposal[k]*=visible
    if "brow_define" in proposal:
        proposal["brow_define"]*=(1.-eye_obstruction)*(1.-.5*stats.get("eye_frame_risk",0.))
    if eye_obstruction>=1.:
        for k in ("orbital_depth","under_eye","eye_bags"):
            if k in proposal:
                proposal[k]=0.


def _portrait_patch(stats,intent,strength):
    beauty = intent in ("glow","studio")
    soft = intent=="glow"
    sculpt = intent=="editorial"
    gain = {"portrait":.79,"studio":1.12,"glow":1.02,"editorial":.91}[intent]*strength/85
    g = min(1.32,gain)
    light = stats["skin"]
    # Keep low-key scenes low-key. Focus the lift on uneven local shadows.
    darkness = _clamp((.64-light)*2.2)
    rough = _clamp((stats["uneven"]-.008)*20)
    freckles = _clamp(stats["occlusion_hint"]*16)
    red = _clamp(stats["red_points"]*40)
    shine = _clamp((stats["skin_peak"]-light-.12)*4.7)
    harsh = _clamp((stats["skin_high"]-stats["skin_low"]-.22)*2.7)
    direct = 1.-.5*freckles
    strong_side = _clamp((stats["skin_high"]-stats["skin_low"]-.35)*3.4)
    # On side-lit faces the forehead can be 4–5 stops above the cheek.
    # Reserve that contrast and avoid a second exposure correction on skin.
    room = _clamp((.90-stats["skin_peak"])*5.)
    face_light = (5+darkness*17+harsh*8)*(1. if not sculpt else .57)
    face_light *= (1.-.40*strong_side)*(.55+.45*room)
    surface_gain = 1.-.24*strong_side
    eye_gain = (1.-.35*strong_side)*(1.-.30*freckles)
    yaw_gain = _clamp(1.3-stats["yaw_proxy"]*1.9,.34,1.)
    p = {
        "skin_algorithm_version":3, "skin_guard":95, "freckle_guard":65+freckles*28,
        "skin_detail":78+11*freckles+(6 if sculpt else 0),
        "skin_smooth":(41+25*rough+4*harsh+(10 if soft else 0))*g*surface_gain,
        "skin_even":(38+21*rough+5*harsh)*g*surface_gain,
        "skin_uniform":(32+16*rough+(9 if beauty else 0))*g*surface_gain,
        "skin_shine":(17+45*shine)*g,
        "skin_blemish":(21+12*rough)*g*direct, "skin_red_spots":(28+30*red)*g,
        "skin_dark_spots":(10+9*rough)*g*direct,
        "skin_redness":(8+_clamp((stats["red"]-12.)/16)*24)*g,
        "skin_yellow":(3+_clamp((stats["yellow"]-15.)/14)*30)*g,
        "skin_brighten":(2+darkness*(9 if beauty else 5))*g*(1.-.68*strong_side)*(.4+.6*room),
        "skin_rose":(6+_clamp((15.-stats["red"])/12.)*12)*g if beauty else 0.,
        "skin_gloss":((14. if soft else 6.)-shine*16.)*g,
        "skin_texture":(13. if not soft else 3.)*g,
        "skin_sculpt":(39 if sculpt else (13 if soft else 25))*g,
        "face_fill":face_light*g,"face_highlight":(38 if sculpt else 28 if not soft else 18)*g*surface_gain*(.62+.38*room),
        "face_shadow":(42 if sculpt else 24 if not soft else 13)*g*(1.-.48*harsh)*yaw_gain,
        "jaw_define":(32 if sculpt else 22)*g*direct*yaw_gain,
        "under_eye":(26+16*harsh)*g,"eye_bags":(22+13*harsh)*g,
        "nasolabial":(13+11*harsh)*g,"eye_lines":17*g,"forehead_lines":15*g,
        "eye_brighten":(13+9*darkness)*g*eye_gain,"eye_detail":20*g*eye_gain,
        "eye_iris":(30+10*darkness)*g*eye_gain,"eye_white":20*g*eye_gain,
        "eye_redness":16*g,"eye_catchlight":(26+10*darkness)*g*eye_gain,
        "brow_define":(21+7*darkness)*g,"teeth_whiten":38*g,
        "lip_brighten":(10+10*darkness)*g,"lip_saturation":(15 if beauty else 7)*g,
        "lip_lines":13*g,"blush":(12 if beauty else 0)*g,
    }
    return p


_cache=OrderedDict()
_cache_lock=threading.Lock()


def _measure(doc,proxy,state,select_visible=True):
    # Profile selection on the same source must not re-detect its face or
    # re-measure skin six times. Only immutable source observations are shared.
    cache_key=None
    face=state.get("face")
    use_support=bool(face and select_visible and not state.get("strokes") and len(doc.source_hash)==64)
    others=[row["face"] for row in state.get("people",())] if use_support else []
    if len(doc.source_hash)==64:
        cache_key=(doc.source_hash,doc.width,doc.height,doc.metadata.get("preview_only",False),
                   use_support,json.dumps([face,state.get("strokes",[]),others],separators=(",",":"),sort_keys=True))
        with _cache_lock:
            if cache_key in _cache:
                _cache.move_to_end(cache_key)
                return deepcopy(_cache[cache_key])
    rgb = np.clip(engine.linear_to_srgb(proxy.rgb),0.,1.)
    y = rgb@Y
    valid = np.ones(y.shape,bool) if proxy.alpha is None else proxy.alpha>.35
    if not valid.any():
        raise ValueError("没有足够的不透明像素供自动分析")
    skin = None
    stats = None
    if face and len(face["landmarks"])>=468:
        skin = make_skin_mask(y.shape,face,state.get("strokes",[]))
        skin[~valid] = 0.
        # Keep the old exclusion for global white balance. A bright face
        # covering must not become a newly admitted white reference.
        observed=skin
        if use_support:
            try:
                from .face_partition import source_support
                support=source_support(doc,face,others)
                # If the segmenter found no local face at all, keep the mesh
                # meter and explicit per-person direction. The render guard
                # and feature veto still honour strong contrary evidence.
                if np.any((support.oval>0)&(support.semantic>.35)):
                    observed=support.select(skin)
            except (ImportError,OSError,RuntimeError,ValueError,cv2.error):
                pass
        if (observed>.62).sum()>=100:
            stats = _skin_stats(rgb,y,observed,face)
            if stats is not None:
                from .beauty_marks import detect
                marks=detect(doc,face)
                stats["mark_candidates"]=len(marks)
                stats["mark_confidence"]=max((m.confidence for m in marks),default=0.)
    p01,p10,med,p90,p99 = np.percentile(y[valid],[1,10,50,90,99])
    bright = float(np.percentile(rgb[valid].max(axis=1),99.6))
    clip = float((rgb[valid].max(axis=1)>.995).mean())
    wb = valid & (skin<.1) if skin is not None else valid
    temp,tint,confidence = _wb(rgb,y,wb)
    noise,color_noise,focus = _noise(rgb,y,valid)
    vivid = _clamp((float(np.mean(rgb[valid].max(axis=1)-rgb[valid].min(axis=1)))-.08)*5.)
    metrics=(stats,p01,p10,med,p90,p99,bright,clip,temp,tint,confidence,noise,color_noise,focus,vivid)
    if cache_key and len(cache_key[-1])<128000:
        with _cache_lock:
            _cache[cache_key]=deepcopy(metrics)
            while len(_cache)>24:
                _cache.popitem(last=False)
    return metrics


def analyze_document(doc, state=None, *, strength=85.,intent="portrait",shape=0.,
                     include_light=True, include_face=True, include_detail=True, include_hair=False,
                     include_scene=True,makeup="defined",look="auto",face_preset="follow",makeup_strength=100.,scope="full",
                     subject="auto",hair_faces=()):
    """Suggest absolute values. Never modify a document or a caller's records."""
    from .recipe import _number
    strength = _number(strength,0,100,"strength")
    shape = _number(shape,0,100,"shape")
    makeup_strength = _number(makeup_strength,0,100,"makeup_strength")
    if not isinstance(intent,str) or intent not in INTENTS:
        raise ValueError("未识别的精修方案")
    profile=treatments.get(subject)
    if scope=="full" and profile.palette=="none" and makeup in ("defined","soft"):
        makeup="none"
    per_photo=look=="per_photo" or (look=="auto" and subject!="auto")
    style_id,form,palette=beauty.resolve(intent,"auto" if per_photo else look,face_preset,makeup)
    extras=dict(look=look,face_preset=face_preset,makeup_strength=makeup_strength)
    if form=="none":
        shape=0.
    state = recipe.validate_portrait_state(state)
    face = state.get("face")
    if scope not in ("full","shape","makeup","outline"):
        raise ValueError("未识别的精修范围")
    if intent=="balance" and scope=="full" and strength and (include_light or include_detail):
        from .auto_meter import editor_reference
        doc=editor_reference(doc)
    proxy = engine.prepare_preview(doc,1100)
    portrait_request=(scope!="full" or (include_face and intent!="balance"))
    (stats,p01,p10,med,p90,p99,bright,clip,temp,tint,confidence,
     noise,color_noise,focus,vivid)=_measure(doc,proxy,state,portrait_request)
    warnings=[]
    coverage={}
    if face and portrait_request and len(getattr(doc,"source_hash","") or "")==64:
        try:
            from .face_visibility import observe
            from .segmentation import _semantic
            from .skin_guard import semantic_location_reliable
            if not semantic_location_reliable(doc,face):
                stats=None
                include_hair=False
                warnings.append("人脸关键点与可见面部区域不一致，已跳过自动人像局部修饰")
            elif stats:
                coverage=observe(_semantic(doc)[0],face)
        except (ImportError,OSError,RuntimeError,ValueError,cv2.error):
            pass
    if stats:
        # The same cached face can be opened solo or in a multi-person recipe.
        stats["multiple_faces"]=bool(state.get("people") or face.get("face_count",1)>1)
    if stats and (intent in commercial.INTENTS or scope!="full" or (shape and portrait_request)):
        stats["shape_ok"]=(stats["yaw_proxy"]<.49 and stats["roll_proxy"]<.38
                           and stats["width_proxy"]>=100. and stats["occlusion_hint"]<.045
                           and stats.get("eye_geometry_ok",True) and not stats.get("occluded_features")
                           and not stats.get("cut_face") and not stats.get("cut_eyes") and not stats.get("cut_mouth"))
        if include_face or scope!="full":
            from .face_contact import inspect,adapt
            try:
                adapt(stats,inspect(doc,face))
            except (ImportError,OSError,RuntimeError):
                stats["hand_unavailable"]=True
    if stats and portrait_request:
        from .face_visibility import adapt as adapt_visibility
        adapt_visibility(stats,coverage)
    if stats and scope=="outline":
        from .fit_face import outline_eligible
        stats["outline_only"]=True
        stats["shape_ok"]=(outline_eligible(stats) and not stats.get("covered_chin")
                           and not stats.get("covered_lips"))
    suggestion=beauty.recommend(intent,stats,median=med)
    route={}
    if stats and include_face and intent in commercial.INTENTS and strength and scope=="full":
        suggestion,route=person_style.choose(doc,face,stats,intent,subject,med)
    elif stats:
        suggestion=treatments.suggest(subject,suggestion)
    if per_photo:
        if (route.get("family")=="neutral" and route["automatic"]
                and makeup in ("defined","soft")):
            makeup="none"
        style_id,form,palette=beauty.resolve(intent,suggestion["id"],face_preset,makeup)
        extras["look"]=style_id
    selected=person_style.treatment(subject,style_id,route,per_photo)
    if intent=="natural" and selected in ("neutral","natural_general"):
        selected="adaptive"
    profile=treatments.get(selected)
    fitted=None
    fit_summary={}
    check_partial=(stats and not stats["shape_ok"] and coverage and scope in ("full","shape"))
    if (stats and portrait_request and form!="none" and strength and scope!="makeup"
            and ((shape and stats["shape_ok"]) or check_partial)):
        from .fit_face import outline
        from .face_visibility import exposed_eye,visible_fit
        if check_partial:
            side=exposed_eye(proxy,face,stats)
            if side:
                stats["exposed_eye"]=side
        solve=outline if scope=="outline" else visible_fit
        context={**stats,"fit_direction":selected}
        fitted,fit_summary=solve(face,proxy.width,proxy.height,form,context,shape,profile.morph)
        if fit_summary.get("partial"):
            # The desktop uses shape_ok to enable the preview and slider.
            # Report the active subset, but never run a full-face form on it.
            stats["shape_ok"]=True
            stats["partial_shape"]=True
            if shape:
                warnings.append(fit_summary["reason"]+"，保留其余比例")
            elif scope=="full":
                fitted={}
        elif not fit_summary["applied"]:
            stats["shape_ok"]=False
    a = strength/85.
    if stats:
        # A high-key set should still look high-key. A neutral EV band avoids
        # darkening bright portraits to a single grey target.
        light = stats["skin"]
        lower = .555 if intent in ("studio","glow") else .51
        upper = .79 if intent in ("studio","glow") else .755
        goal = _clamp(light,lower,upper)
        exposure = _clamp(math.log2(goal/max(.085,light))*.84,-.19,.46)
        if intent in ("studio","glow") and light<.67:
            exposure += .065

        if med<.16 and stats["skin"]>.42:
            exposure *= .70
    else:
        exposure = _clamp(math.log2(.46/max(.09,.55*med+.45*p90))*.48,-.30,.55)
    if exposure>0:
        exposure *= 1.-.77*_clamp((bright-.88)/.125)
    if exposure<0 and bright<.91:
        exposure *= .58
    if p90<.46 and med>.08 and (not stats or stats["skin"]<.48):
        exposure = max(exposure,min(.66,(.46-p90)*2.))
    if stats and exposure>0:
        contrast_risk=_clamp((stats["skin_high"]-stats["skin_low"]-.33)*3.2)
        highlight_risk=_clamp((stats["skin_high"]-.55)*4.5)
        exposure *= 1.-.67*contrast_risk*highlight_risk
        if med<.24 and stats["skin_peak"]<.65:
            exposure *= .68
        if med<.20:
            exposure = min(.27,exposure)
        if stats["width_proxy"]<100:
            exposure *= .62
    if p99-p01<.025:
        exposure = 0.
    target = (stats["skin"] if stats else float(med))
    high = _clamp((bright-.86)*7.)
    low = _clamp((.48-target)*3.)
    proposal = {}
    scene = "逆光" if stats and stats["skin"]+.21<med else "低调" if med<.22 else "高调" if med>.68 else "均衡"
    if scope!="full":
        if not strength:
            pass
        elif not stats:
            warnings.append("没有可靠的人脸区域，保留原片")
        elif scope in ("shape","outline"):
            if scope=="outline" and (form=="none" or not shape):
                from .fit_face import OUTLINE_KEYS
                proposal={k:0. for k in OUTLINE_KEYS}
            elif form=="none":
                proposal=beauty.form_patch(form,stats,0.)
            elif fit_summary.get("partial"):
                proposal=fitted
            elif not stats["shape_ok"]:
                from .fit_face import caution
                warnings.append(caution(stats,outline=scope=="outline")+"，已保留原比例")
            else:
                proposal=fitted if fitted is not None else beauty.form_patch(form,stats,shape)
        else:
            proposal=beauty.makeup_patch(palette,stats,makeup_strength*(.55 if makeup=="soft" else 1.))
            _protect_gaze(proposal,stats)
            proposal={k:(round(_clamp(v,*recipe._RANGES[k]),1) if k in recipe._RANGES else v)
                      for k,v in proposal.items()}
        recipe.validate_params(proposal)
        return {"intent":intent,"strength":strength,"shape":shape,"scope":scope,"patch":proposal,
                "recommendation":suggestion,"fit":fit_summary,"subject":subject,
                "direction":{"look":style_id,"face_preset":form,"makeup":palette,"makeup_strength":makeup_strength},
                "measurements":{"scene":scene,"portrait_available":bool(stats),**(stats or {})},"warnings":warnings}
    if intent=="balance" and include_light and strength:
        from .auto_meter import balance as meter_light
        proposal,confidence=meter_light(doc,strength)
    elif include_light and strength:
        proposal.update(exposure=exposure*a,temperature=temp*a,tint=tint*a,
            shadows=(4+low*18+(10 if scene=="逆光" else 0) if p10<.35 else 0)*a,
            highlights=-(high*7+min(8,clip*125))*a,
            highlight_rolloff=high*(9+max(0,exposure)*32)*a,
            whites=(2 if bright<.92 else 0)*a,
            contrast=_clamp((.76-(p90-p10))*15,-3.,10.)*a,
            blacks=-(2 if p01>.09 else 0)*a,vibrance=(7.-vivid*6.)*a)
    if include_detail and strength:
        iso = float(doc.metadata.get("iso_speed") or 0.)
        noise_hint = max(_clamp((noise-1.)/5),_clamp(math.log2(max(iso,400)/400)/6))
        # A very high ISO alone can overstate noise in clean or preprocessed
        # files. Raise the ceiling for RAW only when the flat-area probe also
        # measures appreciable residuals. Keep low ISO and JPEG curves intact.
        pressure = (_clamp(math.log2(max(iso,6400.)/6400.)/2.)
                    if doc.metadata.get("raw") else 0.)
        observed = max(_clamp((noise-1.25)/2.75), _clamp((color_noise-2.)/6.))
        boost = pressure * observed
        proposal.update(denoise_luma=noise_hint*(43+18*boost)*a,
                        denoise_chroma=max(noise_hint,_clamp((color_noise-1.4)/6))*(58+20*boost)*a,
                        sharp_mask=(42+noise_hint*37)*a,
                        sharpness=(12+_clamp((.35-focus)*3.)*11)*(1-.65*noise_hint)*a)
    if include_face and intent!="balance" and strength:
        if stats:
            if intent in commercial.INTENTS:
                proposal["skin_algorithm_version"]=3
            else:
                proposal.update(_portrait_patch(stats,intent,strength))
                if fitted:
                    proposal.update(fitted)
            if shape and not stats["shape_ok"]:
                from .fit_face import caution
                warnings.append(caution(stats,outline=scope=="outline")+"，已保留原比例")
        else:
            warnings.append("没有可靠人脸区域，本次仅调整可用的全图项目")
    if include_hair and strength and intent!="balance":
        proposal.update(hair_gloss=(24+12*low)*a,hair_smooth=28*a,hair_detail=15*a,hair_uniform=22*a)
    scene_data={}
    if intent in commercial.INTENTS and strength:
        frame=dict(median=float(med),p90=float(p90),clip=clip,exposure=exposure,
                   temperature=temp if include_light else 0.,tint=tint if include_light else 0.)
        planned_shape=0. if fitted else shape
        try:
            extra,scene_data=commercial.plan(proxy,stats,frame,intent=intent,strength=strength,shape=planned_shape,
                include_light=include_light,include_face=include_face,include_detail=include_detail,
                include_hair=include_hair,include_scene=include_scene,makeup=makeup,**extras)
        except (OSError,RuntimeError,ImportError) as e:
            # No segmentation: the other studio controls must still function.
            warnings.append(f"人物分割不可用，跳过语义分区修饰。{e}")
            extra,_=commercial.plan(proxy,stats,frame,intent=intent,strength=strength,shape=planned_shape,
                include_light=include_light,include_face=include_face,include_detail=include_detail,
                include_hair=False,include_scene=False,makeup=makeup,**extras)
            for key in (*recipe.HAIR_RANGES,"skin_guard","freckle_guard","body_match","body_tone","body_uniform","body_brighten"):
                proposal.pop(key,None)
                extra.pop(key,None)
        proposal.update(extra)
        if fitted:
            proposal.update(fitted)
        if stats:
            from .portrait_meter import respect_light
            if include_face:
                emphasis=strength*.01*min(1.,stats["width_proxy"]/156.)*(1.-.43*min(1.,stats["occlusion_hint"]*13.))
                treatments.apply(proposal,stats,selected,makeup=makeup,emphasis=emphasis)
                if palette in grooming.PALETTES:
                    gain=emphasis*makeup_strength*.01*(.55 if makeup=="soft" else 1.)
                    amounts=grooming.patch(palette,stats,gain)
                    for name in grooming.CONTOUR_KEYS:
                        proposal[name]=proposal.get(name,0.)+amounts.pop(name)
                    proposal.update(amounts)
                    proposal["skin_rose"]=0.
                # Persist the operator's choice only. Automatic selection
                # is re-measured for each image, person and future request.
                proposal["subject_treatment"]=subject
            respect_light(proposal,stats,makeup=makeup,recommended=per_photo)
            if stats.get("hand_unavailable") and include_face and shape:
                warnings.append("手部检测不可用，请核对接触脸部的区域")
            if stats.get("occluded_features") and include_face:
                warnings.append("五官有明显遮挡，已跳过妆容和自动塑形")
            elif stats.get("hand_lips",0.)>.76 and include_face:
                warnings.append("嘴部被遮挡，已跳过唇部妆感")
            elif stats.get("colour_lighting",0.)>.67:
                warnings.append("彩色或分区光线较强，已减弱自动改色")
    if intent=="natural" and include_light:
        for name in ("temperature","tint","vibrance","contrast","blacks","whites","shadows"):
            if name in proposal:
                proposal[name]*=.45
    if strength and intent!="balance":
        from .portrait_meter import respect_source
        respect_source(proposal,stats,scene_data,intent=intent,median=med,bright=bright,
                       vivid=vivid,makeup=makeup)
        if include_face and intent in commercial.INTENTS:
            treatments.refine_light(proposal,stats,selected,strength)
            if stats:
                from .finish_meter import balance
                balance(proposal,stats,style_id,makeup,selected)
        if stats and include_face and stats.get("mark_candidates"):
            proposal["mark_guard"]=98.
    if intent=="natural" and strength and stats and include_face:
        from .natural_finish import polish,artistic_finish,finish_harmony
        polish(proposal,stats,selected,strength,makeup)
        # The photographed mesh has already been solved (or rejected).
        # Apply the finishing light and surface without a second taper.
        artistic_finish(proposal,stats,selected,style_id,form,strength,0.,
                        makeup=makeup,include_light=include_light,include_scene=include_scene,
                        makeup_strength=makeup_strength)
        finish_harmony(proposal,stats,selected,style_id,strength,include_light=include_light,
                       include_scene=include_scene,makeup=makeup)
    if intent=="natural" and include_hair and strength and face and stats and scope=="full":
        from .hair_auto import plan as plan_hair
        from .commercial import scene_stats
        others=[r["face"] for r in state.get("people",[])]+list(hair_faces)
        try:
            hair_patch,hair_report=plan_hair(doc,face,others,scene_stats(doc),strength)
            # Natural profiles use the real per-person repair and flow
            # controls, not a second generic full-frame brightness pass.
            for name in recipe.HAIR_RANGES:
                if name in proposal:proposal[name]=0.
            for name in ("hair_part_fill","hair_stray_face","hair_stray_background",
                         "hair_lustre","hair_silk","hair_strand"):
                proposal[name]=hair_patch.get(name,0.)
            stats.update(hair_report)
        except (ImportError,OSError,RuntimeError,ValueError):
            warnings.append("头发分区不可用，已保留原图发质")
            for name in recipe.HAIR_RANGES:
                if name in proposal:proposal[name]=0.
    _protect_gaze(proposal,stats)
    if per_photo and route.get("automatic") and route["family"]=="neutral":
        warnings.append("人物分型有限，按可见分区自适应修饰")
    if confidence<.22 and include_light:
        warnings.append("缺少可靠中性色，白平衡以原始色调为主")
    if clip>.015:
        warnings.append("已有高光截断，请检查白衣和面部反光")
    measurements = {"scene":scene,"median":med,"light_p01":p01,"light_p99":p99,
        "highlight_clip":clip,"wb_confidence":confidence,"noise":noise,"chroma_noise":color_noise,
        "edge_contrast":focus,"portrait_available":bool(stats),**(stats or {}),**scene_data}
    metrics = {k:(v if isinstance(v,(bool,str)) else round(float(v),5)) for k,v in measurements.items()}
    patch = {}
    for key,value in proposal.items():
        if key in ("lip_color","subject_treatment"):
            patch[key]=value
        elif key=="skin_algorithm_version":
            patch[key]=int(value)
        else:
            bounds = recipe._RANGES[key]
            patch[key] = round(_clamp(value,*bounds),2 if key in ("exposure","subject_exposure","bg_exposure") else 1)
    recipe.validate_params(patch)
    direction={}
    if stats and intent in commercial.INTENTS and include_face and strength:
        direction={"look":style_id,"subject":subject,"face_preset":form if shape and fit_summary.get("applied") else "none",
                   "makeup":palette if makeup_strength and not stats.get("occluded_features") else "none",
                   "makeup_strength":makeup_strength if not stats.get("occluded_features") else 0.}
    return {"intent":intent,"strength":strength,"shape":shape,"patch":patch,"direction":direction,"scope":scope,
            "recommendation":suggestion,"fit":fit_summary,"subject":subject,
            "style_route":route,"treatment":selected,"measurements":metrics,"warnings":warnings}


def respect_pins(params,report):
    """Preserve an existing directional key or a photographer's original-lip choice.

    Both analysis-only and edit paths must expose the same actionable patch.
    The predictor has no access to the current editor's manual settings.
    """
    patch=report["patch"]
    skip=set()
    if report.get("scope")=="full":
        if params.get("face_key"):
            skip.add("face_key")
        # Trims used to belong exclusively to the photographer. Preserve a
        # prior choice on full auto. A dedicated shape pass can set/reset it.
        side=report.get("measurements",{}).get("exposed_eye")
        if side in ("left","right"):
            key="eye_size_"+side
            if key in patch and params.get(key) and params[key]!=patch[key]:
                from .face_visibility import keep_eye_trim
                report=keep_eye_trim(report,key)
                patch=report["patch"]
    if params.get("lip_color")=="original" and report.get("scope")!="makeup":
        skip.update(("lip_tint","lip_color","lip_saturation","lip_brighten","lip_lines"))
    if skip.intersection(patch):
        return {**report,"patch":{k:v for k,v in patch.items() if k not in skip}}
    return report


def apply_suggestion(params,report):
    """Bake the old portrait layer once so a manual slider is never double-applied."""
    if not report["patch"]:
        return deepcopy(params)
    values = materialize_portrait_style(params) if params.get("portrait_style","none")!="none" else deepcopy(params)
    patch=deepcopy(respect_pins(values,report)["patch"])
    values.update(patch)
    return recipe.validate_params(values)
