"""Serial, cancellable studio runner, shared by desktop, CLI and MCP.

A job snapshots parameters and source hashes, never a proxy raster. The caller
may keep editing while the queue renders its snapshots. Failed and cancelled
items keep stable sequence numbers on retry.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from copy import deepcopy
from pathlib import Path
import re
import hashlib
import json
import time
from typing import Callable

from . import engine, recipe
from .analysis import analyze_document,apply_suggestion,respect_pins
from .catalog import UNVERIFIED_SOURCE, check_source, matches_stamp, protect_sources
from .framing import final_size
from .people import match_face,select_person,photo_faces,with_neighbours
from .sync import apply_preset,PERSON_GROUPS


@dataclass(frozen=True)
class Item:
    path: str
    sha256: str
    params: dict
    state: dict
    number: int=1
    rating: int=0
    requires_relink: bool=False
    import_stamp: tuple | None=None

    def require_source(self):
        """A fresh import can be fingerprinted. A lost source needs a decision."""
        if self.requires_relink or (not self.sha256 and not matches_stamp(self.path,self.import_stamp)):
            error=ValueError(UNVERIFIED_SOURCE)
            error._qingying_source_error=True
            raise error

    @classmethod
    def from_pair(cls,path,digest="",pair=None,number=1,rating=0,*,requires_relink=False,import_stamp=None):
        p,s = pair if pair else ({},None)
        # Do not follow a newly created symlink at a missing original's path.
        source=str(path) if requires_relink or import_stamp else str(Path(path).expanduser().resolve())
        return cls(source,digest,recipe.validate_params(p),
                   recipe.validate_portrait_state(s),number,rating,requires_relink,import_stamp)


@dataclass(frozen=True)
class Output:
    directory: str
    ext: str=".jpg"
    quality: int=95
    depth: int|None=None
    profile: str="srgb"
    max_edge: int|None=None
    template: str="{name}_Silverlay"
    collision: str="rename"
    sidecar: bool=False

    def validate(self):
        if not self.directory or not Path(self.directory).is_absolute():
            raise ValueError("请使用导出文件夹的绝对路径")
        if self.ext not in engine.RASTER_EXTENSIONS or self.profile not in engine.PROFILES:
            raise ValueError("输出格式或色彩空间无效")
        if type(self.quality) is not int or not 1<=self.quality<=100:
            raise ValueError("JPEG 质量须为 1 至 100")
        if self.depth is not None and (type(self.depth) is not int or self.depth not in (8,16)):
            raise ValueError("位深须为 8 或 16")
        if self.ext in (".jpg",".jpeg") and self.depth==16:
            raise ValueError("JPEG 只支持 8 位")
        if self.max_edge is not None and (type(self.max_edge) is not int or self.max_edge<1):
            raise ValueError("导出长边必须大于 0")
        if self.collision not in ("rename","skip","error") or type(self.sidecar) is not bool:
            raise ValueError("重名处理或附带配方选项无效")
        if (not isinstance(self.template,str) or not 1<=len(self.template.strip())<=96
                or re.search(r'[\\/<>:"|?*\x00-\x1f{}]',re.sub(r"\{(name|num|rating)\}","",self.template))):
            raise ValueError("文件名支持 {name}、{num}、{rating} 与普通字符，不能使用路径分隔符")
        return self

    def filename(self,item):
        tokens = {"name":Path(item.path).stem,"num":f"{item.number:03d}","rating":str(item.rating)}
        stem = re.sub(r"\{(name|num|rating)\}",lambda m:tokens[m[1]],self.template)
        stem = re.sub(r'[\\/<>:"|?*\x00-\x1f]',"_",stem)[:168].strip(" .")
        if not stem or re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\..*)?",stem):
            raise ValueError("文件名为空或包含 Windows 保留名称")
        return stem+self.ext


@dataclass
class Result:
    item: Item
    status: str
    seconds: float=0.
    output: str=""
    size: tuple=()
    sidecar: str=""
    message: str=""
    updated: Item|None=None
    analysis: dict=field(default_factory=dict)
    faces: list=field(default_factory=list)
    thumbnail: object=None
    source_error: bool=False

    def report(self):
        return {"number":self.item.number,"source":self.item.path,"status":self.status,
                "output":self.output,"size":list(self.size),"recipe":self.sidecar,
                "seconds":round(self.seconds,4),"message":self.message,
                "sha256":self.updated.sha256 if self.updated else self.item.sha256}


def _check(cancel):
    if cancel():
        raise engine.RenderCancelled("已取消")


def _detect(doc):
    from .portrait import detect_faces
    from .model_runtime import analysis_image
    from .vision import face_regions
    rgb=analysis_image(doc,1280)
    regions=face_regions(doc) if min(rgb.shape[:2])>=360 and max(rgb.shape[:2])>=640 else ()
    return detect_faces(rgb,face_regions=regions) if regions else detect_faces(rgb)


def _open(item,full):
    from .raw_balance import CalibrationError, delivery_kelvin
    item.require_source()
    try:
        if full and (kelvin:=delivery_kelvin(item)):
            doc = engine._load_document(item.path,proxy_edge=None,raw_kelvin=kelvin)
        else:
            # Keep the same unedited 1800px analysis basis as the desktop.
            # Reuse this single decode for detection, measurement and preflight.
            doc = engine.load_document(item.path) if full else engine.load_proxy(item.path,1800)
        check_source(doc,item.sha256)
        item.require_source()
    except CalibrationError:
        raise
    except Exception as error:
        # Preserve the decoder's native exception for single-item callers.
        # The queue can then distinguish a bad original from a failed output
        # or missing colour profile without re-reading and hashing the file.
        error._qingying_source_error = True
        raise
    return doc


def person_key(face):
    """A short-lived key for one observed landmark set inside a single photograph."""
    return hashlib.sha256(json.dumps(face["landmarks"],allow_nan=False,
                      separators=(",",":")).encode("ascii")).hexdigest()


def auto_pair(doc,params,state,faces=(),*,all_people=False,subject="stored",individual=None,
              individual_shape=None,**options):
    """Measure global tone once, then independently size each person's effects."""
    s = recipe.validate_portrait_state(state)
    params = recipe.validate_params(params)
    # A photographer's explicit override belongs to the selected person.
    # Additional faces may already have their own independent direction.
    options["subject"]=params.get("subject_treatment","auto") if subject=="stored" else subject
    hair=bool(options.get("include_hair") and options.get("intent")!="balance"
              and options.get("scope","full")=="full")
    faces=list(faces)
    if hair:
        options["hair_faces"]=faces
    if options.get("strength",85.)==0:
        return params,s,analyze_document(doc,s,**options)
    if not s["face"] and faces:
        s["face"] = deepcopy(faces[0])
    # Skin and hair must see the same ownership context, including when the
    # photographer toggles hair off or reopens the saved recipe.
    if (faces and options.get("scope","full")=="full" and options.get("intent")!="balance"
            and (options.get("include_face",True) or hair)):
        s=with_neighbours(s,faces)
    pending=dict(individual or {})
    shaping=dict(individual_shape or {})
    if shaping and (not options.get("include_face",True) or options.get("intent")=="balance"
                    or not options.get("shape") or options.get("face_preset")=="none"):
        raise ValueError("整组设置未启用塑形")
    def local_options(config,current):
        if not (pending or shaping) or not s["face"]:
            return config
        key=person_key(s["face"])
        selected=pending.pop(key,None)
        sculpt=shaping.pop(key,None)
        adjusted=dict(config)
        if sculpt is not None:
            # Recompute the requested direction here, preserving each person's
            # pose, fit limits, lighting, makeup, and existing manual edits.
            adjusted["face_preset"],adjusted["shape"]=sculpt
        if selected is not None:
            treatment,keep_shape=selected
            adjusted["subject"]=current["subject_treatment"] if treatment=="stored" else treatment
            if keep_shape:
                adjusted["shape"]=0.
        return adjusted
    report = respect_pins(params,analyze_document(doc,s,**local_options(options,params)))
    p = apply_suggestion(params,report)
    active = s.get("face")
    if all_people and active and (options.get("include_face",True) or hair) and options.get("intent")!="balance":
        for face in photo_faces(s,list(faces)):
            if match_face(face,active):
                continue
            p,s = select_person(p,s,face)
            # Selecting neutral for a group disables inference on every
            # unassigned person. An explicit stored treatment is respected.
            direction=p["subject_treatment"]
            if subject in ("neutral","adaptive") and direction=="auto":
                direction=subject
            isolated={**options,"subject":direction,"include_light":False,
                      "include_detail":False,"include_hair":hair,"include_scene":False}
            more = analyze_document(doc,s,**local_options(isolated,p))
            more=respect_pins(p,more)
            report.setdefault("other_people",[]).append(more)
            position=1+len(report["other_people"])
            for warning in more.get("warnings",()):
                if warning not in report.get("warnings",()):
                    report.setdefault("warnings",[]).append(f"人物 {position} · {warning}")
            p = apply_suggestion(p,more)
        p,s = select_person(p,s,active)
    if pending or shaping:
        raise ValueError("试修中的人物位置已变化，请重新选择人物")
    return p,s,report


def adjusted(item,*,preset=None,automatic=None,all_people=False,cancel=lambda:False,preflight=True,
             reference=None,match_strength=85.,baseline_out=None):
    if (preset is None)==(automatic is None):
        raise ValueError("请选择预设或自动方案")
    _check(cancel)
    doc = _open(item,False)
    return _develop(item,doc,preset=preset,automatic=automatic,all_people=all_people,cancel=cancel,
                    preflight=preflight,reference=reference,match_strength=match_strength,baseline_out=baseline_out)


def _develop(item,doc,*,preset=None,automatic=None,all_people=False,cancel=lambda:False,preflight=True,
             reference=None,match_strength=85.,baseline_out=None):
    """One analysis path for the processing queue and its read-only contact sheet."""
    _check(cancel)
    hair=bool(automatic and automatic.get("include_hair") and automatic.get("scope","full")=="full")
    needs_face = ((automatic is not None and automatic.get("intent")!="balance" and (automatic.get("include_face",True) or hair))
                  or (preset is not None and bool(PERSON_GROUPS.intersection(preset["groups"]))))
    found = []
    messages = []
    if needs_face and (all_people or hair or not item.state.get("face")):
        try:
            found = _detect(doc)
        except (RuntimeError,OSError) as error:
            messages.append(str(error))
    faces = photo_faces(item.state,found)
    _check(cancel)
    if automatic is not None:
        p,s,report = auto_pair(doc,item.params,item.state,faces,all_people=all_people,**automatic)
        messages += report["warnings"]
    else:
        p,s,warnings = apply_preset(item.params,item.state,preset,faces,all_people=all_people,
                                    doc=doc,cancel=cancel,baseline_out=baseline_out)
        messages += warnings
        report = {}
    if reference is not None:
        from .series_match import match
        if item.path==reference["path"]:
            raise ValueError("主图只作光色参照，不能作为跟随目标")
        p,coherence=match(doc,p,s,reference,strength=match_strength,options=automatic,cancel=cancel)
        report["series"]=coherence
        report.setdefault("patch",{}).update(coherence["patch"])
        if not coherence["groups"]:
            messages.append("与主图缺少可比的取样区域，已保留本张独立光色")
    _check(cancel)
    thumb = None
    if preflight:
        small = engine.prepare_preview(doc,440)
        rgb,alpha = engine.render_with_alpha(small,p,portrait_state=s,cancel_check=cancel)
        # Preflight is a validation boundary, not a frame cache. Holding
        # 440px float RGB previews for a whole shoot scales to many GiB.
        del rgb,alpha
    return Result(item,"warning" if messages else "done",message=" · ".join(messages),
                  updated=replace(item,params=p,state=s,sha256=doc.source_hash),
                  analysis=report,faces=faces,thumbnail=thumb)


def _targets(item,options):
    base = Path(options.directory)/options.filename(item)
    for i in range(10000):
        path = base if not i else base.with_name(f"{base.stem}_{i+1:02d}{base.suffix}")
        # Include format in the sidecar name so a TIFF and JPEG can coexist.
        sidecar = path.with_name(path.name+".qingying.json") if options.sidecar else None
        yield path,sidecar


def export_item(item,options,sources=(),*,cancel=lambda:False,before_publish=None):
    options.validate()
    _check(cancel)
    doc = None
    sources = set(sources)|{item.path}
    for path,sidecar in _targets(item,options):
        _check(cancel)
        occupied = path.exists() or path.is_symlink() or (sidecar and (sidecar.exists() or sidecar.is_symlink()))
        if occupied:
            if options.collision=="rename":
                continue
            if options.collision=="skip":
                return Result(item,"skipped",message="已存在同名照片或配方")
            raise FileExistsError(f"输出已存在，未覆盖 {path.name}")
        protect_sources(path,sources)
        if sidecar:
            protect_sources(sidecar,sources)
        if doc is None:
            doc = _open(item,True)
        _check(cancel)
        try:
            engine.export_document(doc,item.params,path,quality=options.quality,portrait_state=item.state,
                                   depth=options.depth,max_edge=options.max_edge,profile=options.profile,
                                   cancel_check=cancel,overwrite=False,
                                   **({"before_publish":before_publish} if before_publish is not None else {}))
        except FileExistsError:
            if options.collision=="rename":
                continue
            if options.collision=="skip":
                return Result(item,"skipped",message="同名输出已存在")
            raise
        w,h = final_size(doc.width,doc.height,item.state.get("frame"))
        if options.max_edge and max(w,h)>options.max_edge:
            scale = options.max_edge/max(w,h)
            w,h = max(1,round(w*scale)),max(1,round(h*scale))
        result = Result(item,"done",output=str(path),size=(w,h),updated=replace(item,sha256=doc.source_hash))
        if sidecar:
            try:
                recipe.save_recipe(sidecar,doc,item.params,item.state,overwrite=False)
                result.sidecar = str(sidecar)
            except (ValueError,OSError) as e:
                result.status = "warning"
                result.message = f"成片已输出，配方未写入。{e}"
        return result
    raise FileExistsError("同名输出过多，请更换文件夹或命名规则")


def run(items,operation:Callable,*,cancel=lambda:False,progress=None):
    """A decoder exception fails one item, never the rest of the order."""
    results = []
    for i,item in enumerate(items):
        start = time.perf_counter()
        if progress:
            progress(i,len(items),Result(item,"working"))
        try:
            _check(cancel)
            result = operation(item,cancel=cancel)
        except engine.RenderCancelled:
            result = Result(item,"cancelled",message="已停止，前面已完成的文件保留")
        except Exception as error:
            result = Result(item,"failed",message=str(error) or type(error).__name__,
                            source_error=getattr(error,"_qingying_source_error",False))
        result.seconds = time.perf_counter()-start
        results.append(result)
        if progress:
            progress(i+1,len(items),result)
        if result.status=="cancelled" or cancel():
            results += [Result(it,"cancelled",message="尚未处理") for it in items[i+1:]]
            break
    return results
