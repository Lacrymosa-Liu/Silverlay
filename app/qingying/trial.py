"""A read-only proof of the next batch. The queue checks any reviewed recipe.

Only the current page owns pixels. Across pages we retain the treatment,
participation and two short digests per inspected photo, never the raster.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
import hashlib
import json

from . import batch,beauty,engine,lut_source,people,recipe,treatments


@dataclass(frozen=True)
class Override:
    # Match by exact landmark set within one source only. Recorded amounts
    # survive paging, temporary protection and switching the active person.
    values: tuple=()
    proportions: tuple=()

    def proportions_for(self,key,automatic):
        return dict(self.proportions).get(key,(automatic.get("face_preset","follow"),automatic["shape"]))

    def sculpt(self,key,form,amount):
        """Keep the last requested strength while the photographer compares with zero."""
        if not isinstance(form,str) or (form!="follow" and form not in beauty.SHAPES):
            raise ValueError("没有该脸型方案")
        value=recipe._number(amount,0.,100.,"塑形力度")
        return replace(self,proportions=tuple(sorted({**dict(self.proportions),key:(form,value)}.items())))

    def clear_sculpt(self,key):
        return replace(self,proportions=tuple(v for v in self.proportions if v[0]!=key))

    def reset(self,key):
        return replace(self.clear_sculpt(key),values=tuple(v for v in self.values if v[0]!=key))

    def for_face(self,key,default):
        return dict(self.values).get(key,(default,False))

    def set(self,key,subject,keep_shape):
        if subject!="stored":
            treatments.get(subject)
        return replace(self,values=tuple(sorted({**dict(self.values),key:(subject,bool(keep_shape))}.items())))

    def apply(self,automatic):
        config=dict(automatic)
        if self.values:
            config["individual"]=dict(self.values)
        if self.proportions:
            config["individual_shape"]=dict(self.proportions)
        return config


def signature(item):
    """Digest the normalized settings actually rendered, including local edits."""
    payload=json.dumps((item.params,item.state),ensure_ascii=False,sort_keys=True,
                       separators=(",",":"),allow_nan=False)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


@dataclass(frozen=True)
class Approval:
    change: Override
    source: str
    settings: str
    lut: str=""


def _verify_look_table(params,expected,cancel):
    if lut_source.fingerprint(params,cancel=cancel)!=expected:
        raise ValueError("试修后外部 LUT 已更换。已保留原编辑，请重新试修。")


class Plan:
    """Local to the dialog. Exclusion is unrelated to the gallery's reject flag."""
    def __init__(self,items,automatic):
        self.items=tuple(items)
        self.automatic=automatic.copy()
        self.default=Override()
        self.choices={}
        self.excluded=set()
        self.approvals={}
        self.errors={}
        self.seen={}

    def choice(self,item):
        return self.choices.get(item.path,self.default)

    def configure(self,item,change):
        if self.choice(item)==change:
            return
        self.choices[item.path]=change
        self.approvals.pop(item.path,None)
        self.errors.pop(item.path,None)

    def include(self,item,enabled):
        (self.excluded.discard if enabled else self.excluded.add)(item.path)

    def review(self,item,approval):
        if self.choice(item)!=approval.change:
            return False
        if self.seen.setdefault(item.path,approval.source)!=approval.source:
            self.fail(item,"试修期间原片已变化，请重新打开照片")
            return False
        self.errors.pop(item.path,None)
        self.approvals[item.path]=approval
        return True

    def fail(self,item,message):
        self.approvals.pop(item.path,None)
        self.errors[item.path]=message

    def target(self,item):
        digest=self.seen.get(item.path)
        return replace(item,sha256=digest) if digest else item

    def approved(self):
        return {path:row for path,row in self.approvals.items() if path not in self.excluded}

    def unready(self):
        return ((self.choices.keys() | self.errors.keys())-self.excluded)-self.approvals.keys()

    def selection(self):
        if self.unready():
            raise ValueError("请检查尚未完成的试修或取消相应照片的勾选")
        return [self.target(row) for row in self.items if row.path not in self.excluded]


def options_for(path,options):
    config=dict(options)
    approvals=config.pop("approved",{})
    if path in approvals:
        config["automatic"]=approvals[path].change.apply(config["automatic"])
    return config


def develop(item,options,*,cancel):
    """Refuse changes to an inspected photograph or its resolved settings."""
    approval=options.get("approved",{}).get(item.path)
    if not approval:
        return batch.adjusted(item,cancel=cancel,**options_for(item.path,options))
    item=replace(item,sha256=approval.source)
    item.require_source()
    selected=lut_source.for_render(item.params,cancel=cancel)
    if (selected.digest if selected else "")!=approval.lut:
        raise ValueError("试修后外部 LUT 已更换。已保留原编辑，请重新试修。")
    with lut_source.use(selected):
        row=batch.adjusted(item,cancel=cancel,**options_for(item.path,options))
    _verify_look_table(row.updated.params,approval.lut,cancel)
    if signature(row.updated)!=approval.settings:
        raise ValueError("本次计算与试修时的参数不同。已保留原编辑，请重新试修。")
    return row


@dataclass(frozen=True)
class Proof:
    approval: Approval
    before: object
    after: object
    reports: tuple
    regions: tuple
    identities: tuple
    warnings: str


def _regions(doc,item,faces):
    if not faces:
        return ()
    from .styles import resolve_style_params
    from .projection import projector,sampling_grid,visible_face
    factor=min(1.,640/max(doc.width,doc.height))
    w,h=(max(3,round(v*factor)) for v in (doc.width,doc.height))
    project=projector(doc,resolve_style_params(item.params),item.state)
    field=sampling_grid(w,h,project)
    return tuple(visible_face(face["bbox"],field) for face in faces)


class PreviewLane:
    """Private to one visible card, processed by at most one worker at a time.

    Keep one 1800px analysis source and one 1200px render basis. A fresh
    content check covers file replacement even if its name and mtime match.
    The normal batch path still measures, verifies, and commits independently.
    """
    def __init__(self):
        from .preview_cache import PreviewCache
        self.source=self.small=self.before=self.key=None
        self.cache=PreviewCache(max_bytes=16*1024**2,extra_bytes=54*1024**2)

    def open(self,item,profile,lut,cancel):
        item.require_source()
        key=(item.path,signature(item),profile,lut)
        if self.key==key and self.source is not None:
            if item.sha256:
                batch.check_source(self.source,item.sha256)
            batch.check_source(self.source,engine.hash_file(item.path))
            batch._check(cancel)
            return self.source
        self.cache.clear()
        self.key=self.source=self.small=self.before=None
        doc=batch._open(item,False)
        batch._check(cancel)
        self.small=engine.prepare_preview(doc,1200)
        self.source=doc
        self.key=key
        return doc


def proof(item,change,options,profile,cancel,*,lane=None):
    """Analyse on the same 1800-pixel source and use the normal rendering engine."""
    batch._check(cancel)
    item.require_source()
    selected=lut_source.for_render(item.params,cancel=cancel)
    with lut_source.use(selected):
        return _proof(item,change,options,profile,cancel,lane or PreviewLane(),
                      selected.digest if selected else "")


def _proof(item,change,options,profile,cancel,lane,lut):
    from .mix_ui import _picture
    doc=lane.open(item,profile,lut,cancel)
    automatic=change.apply(options["automatic"])
    result=batch._develop(item,doc,preflight=False,cancel=cancel,**{**options,"automatic":automatic})
    after=result.updated
    batch._check(cancel)
    small=lane.small
    if lane.before is None:
        lane.before=_picture(small,item.params,item.state,profile,lane.cache,cancel)
    before_img=lane.before
    batch._check(cancel)
    after_img=_picture(small,after.params,after.state,profile,lane.cache,cancel)
    batch._check(cancel)
    _verify_look_table(after.params,lut,cancel)
    reports=(result.analysis,*result.analysis.get("other_people",()))
    faces=[]
    active=after.state.get("face")
    if active and automatic.get("include_face",True):
        faces=[active]+[face for face in result.faces if not people.match_face(active,face)]
    faces=faces[:len(reports)]
    regions=_regions(small,after,faces)
    keys=tuple(batch.person_key(face) for face in faces)
    approval=Approval(change,after.sha256,signature(after),lut)
    return Proof(approval,before_img,after_img,reports,regions,keys,result.message)
