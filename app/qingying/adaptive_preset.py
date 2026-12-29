"""Directional .qypreset v2. Re-measure only the selected person groups.

A file contains no source geometry or person policy. The fixed portion uses
the same group validation and target preflight as v1. Relative tweaks depend
on the new measurement, never the previous slider value on the target.
"""
from __future__ import annotations

from copy import deepcopy

from . import beauty, commercial, mix, recipe, sync, treatments
from .people import match_face, photo_faces, person_patch
from .styles import materialize_portrait_style

DEFAULT = {"intent":"cover","look":"signature","strength":85., "shape":65.,
           "face_preset":"follow","makeup":"defined","makeup_strength":80.,
           "scope":"full","include_light":False,"include_scene":False,
           "include_hair":False,"include_detail":False}
_COSMETICS = {"blush","skin_rose","lip_tint","lip_brighten","lip_color","lip_saturation",
              *beauty.EYE_KEYS}
_LIPS = {"lip_tint","lip_brighten","lip_color","lip_saturation","lip_lines"}
_EYES = {*beauty.EYE_KEYS,"eye_brighten","eye_detail","eye_white","eye_iris","eye_redness",
         "eye_catchlight","brow_define","eye_bags","under_eye","eye_lines","orbital_depth"}
_OUTLINE = {"v_face","chin_width","chin_length"}
_MANUAL = set(recipe._RANGES).intersection(sync.group_keys(tuple(sync.FACE_GROUPS)))
_MANUAL = {k for k in _MANUAL if not k.endswith(("_left","_right"))}
# These controls have no absolute estimate to which a relative edit could be
# applied. Leave each target's own adjustments intact instead of guessing.
_MANUAL.difference_update({"body_blemish","body_smooth","cheek_lines","face_key",
                          "glabella_lines","lip_chroma","lip_hue","marionette_lines",
                          "nose_lines","skin_wrinkles"})
_MANUAL.difference_update(sync.SHAPE.difference(beauty.SHAPE_KEYS))
_NEUTRAL = recipe.default_params()


def strategy(options, *, complete=False):
    recipe._keys(options,set(DEFAULT),"strategy")
    if complete and set(options)!=set(DEFAULT):
        raise ValueError("智能预设缺少完整的适配策略")
    result={**DEFAULT,**options}
    if not isinstance(result["intent"],str) or result["intent"] not in commercial.INTENTS:
        raise ValueError("智能适配支持商业精修、高调柔光和时尚大片")
    if result["scope"] not in ("full","shape","outline","makeup"):
        raise ValueError("智能适配范围无效")
    beauty.resolve(result["intent"],"auto" if result["look"]=="per_photo" else result["look"],
                   result["face_preset"],result["makeup"])
    for key in ("strength","shape","makeup_strength"):
        result[key]=recipe._number(result[key],0,100,key)
    if not result["strength"]:
        raise ValueError("请先将智能整体强度调到 0 以上")
    for key in ("include_light","include_scene","include_hair","include_detail"):
        if type(result[key]) is not bool:
            raise ValueError("智能适配的分析选项必须为开关")
    return result


def supported(options):
    if options["scope"]=="makeup":
        return {"skin","features"} if options["makeup"]!="none" and options["makeup_strength"] else set()
    available=set() if options["scope"] in ("shape","outline") else {"skin","features","body"}
    if options["shape"] and options["face_preset"]!="none":
        available.add("shape")
    return available


def _check_groups(groups,policy):
    selected=sync.FACE_GROUPS.intersection(groups)
    if not selected or not selected.issubset(supported(policy)):
        raise ValueError("请勾选此策略支持的人像分组。其他参数可按固定数值保存。")
    return selected


def _manual_keys(selected,policy):
    keys=_MANUAL.intersection(sync.group_keys(tuple(selected)))
    if policy["scope"]=="outline":
        keys.intersection_update(_OUTLINE)
    elif policy["scope"]=="makeup":
        keys.intersection_update(_COSMETICS | {"brow_define","eye_detail","lip_lines",
                                               "eye_catchlight","eye_iris"})
    elif policy["makeup"]=="none" or not policy["makeup_strength"]:
        keys.difference_update(_COSMETICS)
    return keys


def mix_groups(groups,policy):
    selected=sync.FACE_GROUPS.intersection(groups)
    return {mix.category(k) for k in _manual_keys(selected,policy)} if selected else set()


def subset_mix(amounts,groups,policy):
    valid=mix_groups(groups,policy)
    return {k:v for k,v in amounts.items() if k in valid and v!=100.}


def muted(groups,policy,amounts):
    """A zero-only set of person groups must never write or queue edits."""
    if not amounts:
        return False
    eligible=mix_groups(groups,policy)
    return bool(eligible) and all(amounts.get(k,100.)==0 for k in eligible)


def scaled(key,value,amounts):
    """Always blend the fresh estimate from a neutral origin for stable replay."""
    if key not in _MANUAL or not amounts:
        return value
    fraction=amounts.get(mix.category(key),100.)
    if fraction==100.:
        return value
    start=_NEUTRAL[key]
    lo,hi=recipe._RANGES[key]
    return round(min(hi,max(lo,start+(value-start)*fraction*.01)),1)


def differences(current,baseline,groups,policy,amounts=None):
    """A post-application snapshot is evidence of a manual edit, not a new face."""
    if baseline is None or not sync.FACE_GROUPS.intersection(groups):
        return {}
    now=materialize_portrait_style(current)
    then=materialize_portrait_style(baseline)
    keys=_manual_keys(sync.FACE_GROUPS.intersection(groups),policy)
    return {key:round(now[key]-then[key],6) for key in sorted(keys) if now[key]!=then[key]
            and (not amounts or amounts.get(mix.category(key),100.))}


def make(name,params,groups,options,baseline=None,adjustments=None,amounts=None):
    params=recipe.validate_params(params)
    policy=strategy(options)
    _check_groups(groups,policy)
    if baseline is not None and adjustments is not None:
        raise ValueError("手动微调与基准快照只能指定一个")
    if amounts is not None and not isinstance(amounts,dict):
        raise ValueError("分项力度应为一组百分比")
    if adjustments is None:
        adjustments=differences(params,baseline,groups,policy,amounts)
    fixed=[g for g in groups if g not in sync.FACE_GROUPS]
    values=sync.make_preset(name,params,fixed)["values"] if fixed else {}
    obj={"format":"qingying-preset","version":2,"name":name,
         "groups":list(dict.fromkeys(groups)),"values":values,
         "strategy":policy,"adjustments":adjustments}
    if amounts is not None:
        obj["mix"]=amounts
    return sync.validate_preset(obj)


def validate(obj):
    if len(set(obj["groups"]))!=len(obj["groups"]):
        raise ValueError("智能预设中不能重复选择参数分组")
    options=strategy(obj.get("strategy"),complete=True)
    selected=_check_groups(obj["groups"],options)
    keys=_manual_keys(selected,options)
    raw=recipe._keys(obj.get("mix",{}),mix_groups(selected,options),"mix")
    amounts={k:recipe._number(v,0.,mix.maximum(k),"mix."+k) for k,v in raw.items()}
    changes=recipe._keys(obj.get("adjustments"),keys,"adjustments")
    accepted={}
    for key,value in changes.items():
        if not amounts.get(mix.category(key),100.):
            raise ValueError("已关闭的分项不能叠加微调")
        lo,hi=recipe._RANGES[key]
        accepted[key]=recipe._number(value,lo-hi,hi-lo,key)
    validated={**obj,"strategy":options,"adjustments":accepted}
    if "mix" in obj:
        validated["mix"]=amounts
    return validated


def describe(policy, *, compact=False):
    form=policy["face_preset"]
    shape=beauty.SHAPES[form][0] if form in beauty.SHAPES else ("跟随风格" if form=="follow" else "原比例")
    makeup=dict(beauty.MAKEUP_CHOICES)[policy["makeup"]]
    if policy["scope"]=="outline":
        return f"仅下颌   {shape}  ·  {policy['shape']:g}"
    if policy["scope"]=="shape":
        return f"脸型   {shape}  ·  {policy['shape']:g}"
    if policy["scope"]=="makeup":
        return f"妆容   {makeup}  ·  {policy['makeup_strength']:g}"
    look=policy["look"]
    direction=("逐人推荐" if look=="per_photo" else "场景推荐" if look=="auto"
               else beauty.LOOKS[look].name)
    form_text="原比例" if not policy["shape"] or form=="none" else (
        ("塑形" if form=="follow" else shape)+f" {policy['shape']:g}")
    paint_text="保留原妆" if policy["makeup"]=="none" or not policy["makeup_strength"] else (
        ("妆感" if policy["makeup"]=="defined" else makeup)+f" {policy['makeup_strength']:g}")
    sep="\n" if compact else "   ·   "
    return f"{direction}   整体 {policy['strength']:g}"+sep+form_text+"   ·   "+paint_text


def _delta(key,base,delta,fit):
    """A tweak can refine a fitted target without reversing its geometry."""
    if not delta:
        return base
    lo,hi=recipe._RANGES[key]
    if key in sync.SHAPE:
        # Do not re-open an anatomical limit the fitter already found.
        limit=min(5.,abs(base)*.20)
        if not base or (fit.get("limited") and delta*base>0):
            return base
        delta=min(limit,max(-limit,delta))
    elif not base and key in (_COSMETICS | {"skin_dark_spots","teeth_whiten","eye_white",
                                         "eye_brighten","eye_catchlight","eye_iris","eye_redness"}):
        return base
    return round(min(hi,max(lo,base+delta)),6)


def _measure(doc,p,s,obj,selected,baseline_out=None,hair_faces=()):
    from . import batch
    options=dict(obj["strategy"])
    if "shape" not in selected:
        options["shape"]=0.
    if treatments.get(p["subject_treatment"]).palette=="none":
        if options["scope"]=="makeup":
            return {},["当前人物指定保留原妆，已跳过妆容"]
        options["makeup"]="none"
    measured,_,report=batch.auto_pair(doc,p,s,faces=hair_faces,subject="stored",include_face=True,**options)
    stats=report["measurements"]
    if not stats.get("portrait_available"):
        return {},["没有可靠人脸区域，已保留人像调整"]
    keys=set(sync.group_keys(tuple(selected))).intersection(report["patch"])
    warnings=[]
    outline=options["scope"]=="outline" and stats.get("outline_only",False)
    if options["scope"]=="outline":
        keys.intersection_update(_OUTLINE)
    if "shape" in selected and (not stats.get("shape_ok") or not report.get("fit",{}).get("applied")):
        keys.difference_update(sync.SHAPE)
        warnings.append("姿态、遮挡或尺寸不适合塑形，已保留原比例")
    if (stats.get("occluded_features") or stats.get("cut_eyes") or stats.get("hand_eyes",0.)>.6 or
            max(stats.get("eye_visibility_left",1.),stats.get("eye_visibility_right",1.))<=.02):
        if keys.intersection(_EYES):
            warnings.append("眼部可见度不足，保留眼部调整")
        keys.difference_update(_EYES)
        if not outline:
            if keys.intersection(sync.SHAPE):
                warnings.append("眼部可见度不足，保留原比例")
            keys.difference_update(sync.SHAPE)
    if (stats.get("cut_mouth",stats.get("occluded_features",False) and not outline)
            or stats.get("hand_lips",0.)>.76):
        if keys.intersection(_LIPS):
            warnings.append("嘴部不完整，保留唇妆与牙齿调整")
        if keys.intersection(sync.SHAPE):
            warnings.append("嘴部有遮挡，保留原比例")
        keys.difference_update(_LIPS | sync.SHAPE | {"mouth_lines","teeth_whiten"})
    if (treatments.get(p["subject_treatment"]).palette=="none" or
            options["makeup"]=="none" or not options["makeup_strength"]):
        keys.difference_update(_COSMETICS)
    if p["lip_color"]=="original":
        keys.difference_update(_LIPS)
    if report.get("warnings"):
        warnings.extend(w for w in report["warnings"] if "分割不可用" in w)
    values={}
    # An opted-in smart preset with repair/finish groups remeasures
    # each target photo. The saved dye and shape remain explicit fixed edits.
    if options["scope"]=="full" and options["include_hair"]:
        hair_keys=set()
        if "hair_cleanup" in obj["groups"]:
            hair_keys.update(recipe.hair_specs.REPAIR)
        if "hair_colour" in obj["groups"]:
            hair_keys.update(("hair_lustre","hair_silk","hair_strand"))
        values.update({k:measured[k] for k in hair_keys if k in report["patch"]})
    amounts=obj.get("mix",{})
    for key in keys:
        if not amounts.get(mix.category(key),100.):
            # A disabled group leaves this subject's own edit in place.
            continue
        base=scaled(key,measured[key],amounts)
        if baseline_out is not None:
            baseline_out[key]=base
        delta=obj["adjustments"].get(key)
        value=_delta(key,base,delta,report.get("fit",{}))
        if delta and abs(value-base-delta)>.00001:
            warnings.append("已按目标人物限制部分微调")
        values[key]=value
    return values,list(dict.fromkeys(warnings))


def apply(params,state,obj,faces,*,all_people,doc,cancel=None,skip_active=False,baseline_out=None):
    """Keep the active face, stored treatment, strokes and sparse person records."""
    p=recipe.validate_params(params)
    s=recipe.validate_portrait_state(state)
    fixed=[g for g in obj["groups"] if g not in sync.FACE_GROUPS]
    notes=[]
    if fixed:
        v1={"format":"qingying-preset","version":1,"groups":fixed,
            "name":obj["name"],"values":obj["values"]}
        # Never transfer an inferred repair when the target has no evidence
        # for it. Dye and geometry remain explicit fixed edits.
        policy=obj["strategy"]
        dynamic=(*recipe.hair_specs.REPAIR,"hair_lustre","hair_silk","hair_strand") if (
            policy["scope"]=="full" and policy["include_hair"]) else ()
        p,s,notes=sync._apply_fixed(p,s,sync.validate_preset(v1),faces,
                                    all_people=all_people,doc=doc,exclude=dynamic)
    selected=sync.FACE_GROUPS.intersection(obj["groups"])
    if muted(selected,obj["strategy"],obj.get("mix")):
        return p,s,notes+["所选人像分项力度均为 0，已保留原有调整"]
    candidates=photo_faces(s,list(faces))
    active=s.get("face") or next((f for f in candidates if len(f.get("landmarks",[]))==478),None)
    if not active:
        return p,s,notes+["未定位到可靠人脸，跳过人像分组"]
    if doc is None:
        raise ValueError("智能适配需要目标照片的原始画面")
    saved=list(s.get("people",[]))
    targets=[active]
    if all_people:
        for face in [*(row["face"] for row in saved),*candidates]:
            if not any(match_face(face,f) for f in targets):
                targets.append(face)
    if len(targets)>5:
        notes.append("已保留现有定位，每张照片最多适配 5 人")
    for index,face in enumerate(targets[:5]):
        if cancel and cancel():
            from .engine import RenderCancelled
            raise RenderCancelled("已取消预设适配")
        if not index and skip_active:
            continue
        row=next((r for r in saved if match_face(r["face"],face)),None) if index else None
        current=p if not index else recipe.validate_params(row["params"] if row else {})
        strokes=s["strokes"] if not index else row["strokes"] if row else []
        source=recipe.validate_portrait_state({"face":face,"strokes":strokes})
        if len(face.get("landmarks",()))!=478:
            notes.append("人物定位不完整，已保留原有调整")
            continue
        patch,warnings=_measure(doc,current,source,obj,selected,None if index else baseline_out,hair_faces=candidates)
        number=next((i for i,candidate in enumerate(candidates,1) if match_face(face,candidate)),index+1)
        prefix=f"人物 {number} · " if len(targets)>1 else ""
        notes.extend(prefix+w for w in warnings)
        if not patch:
            continue
        if not skip_active and p.get("portrait_style","none")!="none":
            p=materialize_portrait_style(p)
        if not index:
            p.update(patch)
            s["face"]=deepcopy(active)
        elif row:
            # Do not insert a new default on every replay of a sparse row.
            row["params"].update({k:v for k,v in patch.items() if v!=current[k]})
        else:
            sparse=person_patch({**current,**patch})
            if sparse:
                saved.append(dict(face=deepcopy(face),strokes=[],params=sparse))
    if saved:
        if not s.get("face"):
            s["face"]=deepcopy(active)
        s["people"]=saved
    if obj["strategy"]["include_hair"]:
        from .hair_pipeline import with_context
        s=with_context(p,s,candidates)
    return recipe.validate_params(p),recipe.validate_portrait_state(s),list(dict.fromkeys(notes))
