"""Exact late-stage reuse for progressive editing. Never used on final export."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json

import numpy as np

from .engine import RenderCache
from .recipe import GEOMETRY_PARAMS,HAIR_RANGES
from .portrait_specs import EXTRA_GEOMETRY
from .people import PERSON_KEYS
from . import hair_specs

WARP = frozenset((*GEOMETRY_PARAMS,*EXTRA_GEOMETRY,*hair_specs.SHAPE))
FINISH = frozenset(("film_date","film_border","film_leak","film_leak_seed","hairline_shift","lens_distortion"))
POST = frozenset((*HAIR_RANGES,*hair_specs.SURFACE,"sharpness","sharp_mask","lut_path","lut_amount","vignette",
                  "hair_fill_amount","hair_cleanup_amount","filter_style","filter_amount"))


SCENE_SKIP = WARP | FINISH | POST | frozenset(PERSON_KEYS)


class PreviewCache(RenderCache):
    """Four cached boundaries with bounded RAM, one worker per instance.

    Key on normalized, effective parameters. Brush arrays and per-person settings
    are part of the key. The optional raw skin mask may be supplied by a client
    independently of its brush records, so mutable arrays are compared by bytes.
    """
    def __init__(self,max_bytes=80*1024**2,*,extra_bytes=168*1024**2):
        super().__init__(max_bytes)
        self.extra_bytes=extra_bytes
        self._stages=OrderedDict()
        self.stage_hits={"scene":0,"portrait":0,"local":0,"finished":0}
        self._used=0
        self._views=OrderedDict()
        self.view_bytes=0
        self.view_hits=0
        self.view_limit=min(32*1024**2,extra_bytes//4)
        self.pending_raw=None

    @property
    def stage_bytes(self):
        return self._used

    def clear(self):
        super().clear()
        self._stages.clear()
        self._used=0
        self._views.clear()
        self.view_bytes=0
        self.pending_raw=None

    def promote_raw(self,proxy,loader):
        """Reuse a verified in-flight decode if a slider supersedes its edit.

        No processed frame is reused. Only keep the camera samples until
        promotion succeeds, the native view is left or the document changes.
        """
        import os
        from . import catalog
        entry=self.pending_raw
        self.pending_raw=None
        stamp=catalog.file_stamp(os.stat(proxy.path))
        if entry is not None and entry[0] is proxy and entry[1]==stamp:
            doc=entry[2]
        else:
            doc=loader(proxy.path)
        catalog.check_source(doc,proxy.source_hash)
        if catalog.matches_stamp(proxy.path,stamp):
            self.pending_raw=(proxy,stamp,doc)
        return doc

    def display_key(self,doc,params,state,lut):
        """A display frame is tied to one source, renderer and exact LUT bytes."""
        stamp=(params,state,lut.digest if lut is not None else None,doc.metadata.get("date_stamp"))
        digest=hashlib.blake2b(json.dumps(stamp,sort_keys=True,separators=(",",":"),
                                         ensure_ascii=False).encode("utf8"),digest_size=20).digest()
        return id(doc),id(self),id(doc.rgb),id(doc.alpha),digest

    def find_view(self,key):
        view=self._views.get(key)
        if view is not None:
            self._views.move_to_end(key)
            self.view_hits+=1
            return view[1]

    def keep_view(self,key,before,after,small,stats):
        """Short undo/redo cache. Never cache interactive estimates or monitor RGB."""
        size=before.sizeInBytes()+after.sizeInBytes()+small.nbytes
        if size>self.view_limit:
            return
        previous=self._views.pop(key,None)
        if previous is not None:
            self.view_bytes-=previous[0]
        while self._views and (self.view_bytes+size>self.view_limit or len(self._views)>=4):
            self.view_bytes-=self._views.popitem(last=False)[1][0]
        self._views[key]=(size,(before,after,small,stats))
        self.view_bytes+=size

    def signature(self,doc,p,state,mask,*,lut_digest=None):
        if max(doc.width,doc.height)>2200 or doc.rgb.nbytes>self.extra_bytes//2:
            return None
        mask_key=None
        if mask is not None:
            m=np.ascontiguousarray(mask,dtype=np.float32)
            mask_key=hashlib.blake2b(memoryview(m).cast("B"),digest_size=16).hexdigest()
        people=state.get("people",[])
        faces=[(item["face"],item["strokes"],{k:v for k,v in item["params"].items() if k not in WARP and k not in POST})
               for item in people]
        def sig(*obj):
            return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),
                                             allow_nan=False).encode()).digest()
        protective=(state.get("face"),state.get("strokes",[]),
                    [(a,b) for a,b,_ in faces],mask_key) if p["skin_protect"] else None
        scene=sig({k:v for k,v in p.items() if k not in SCENE_SKIP},protective)
        skin=sig(scene.hex(),{k:v for k,v in p.items() if k in PERSON_KEYS and k not in WARP and k not in POST},
                 state.get("face"),state.get("strokes",[]),faces,mask_key)
        if lut_digest is None and p["lut_path"] and p["lut_amount"]:
            from .lut_source import fingerprint
            lut_digest=fingerprint(p)
        local=sig(skin.hex(),{k:p[k] for k in POST},lut_digest,
                  [{k:v for k,v in item["params"].items() if k in POST} for item in people],
                  {k:state.get(k) for k in ("spots","local_strokes","masks","hair_cleanup","hair_fill","hair_protect","hair_restore")})
        end=sig(local.hex(),{k:p[k] for k in FINISH|WARP},
                [{k:v for k,v in item["params"].items() if k in WARP} for item in people],
                {k:state.get(k) for k in ("frame","liquify","liquify_protect","hairline")},
                doc.metadata.get("date_stamp"))
        return {"scene":scene,"portrait":skin,"local":local,"finished":end}

    def restore(self,doc,signatures,stage):
        if not signatures:
            return None
        idx=(id(doc),stage)
        row=self._stages.get(idx)
        if (row is None or row[0] is not doc or row[1] is not doc.rgb or row[2] is not doc.alpha
                or row[3]!=signatures[stage]):
            return None
        self._stages.move_to_end(idx)
        self.stage_hits[stage]+=1
        return row[4].copy(),row[5].copy() if row[5] is not None else None

    def store_stage(self,doc,signatures,stage,rgb,other=None):
        if not signatures:
            return
        size=rgb.nbytes+(other.nbytes if other is not None else 0)
        if size>self.extra_bytes:
            return
        idx=(id(doc),stage)
        last=self._stages.pop(idx,None)
        if last is not None:
            self._used-=last[-1]
        while self._stages and (self._used+size>self.extra_bytes or len(self._stages)>=12):
            self._used-=self._stages.popitem(last=False)[1][-1]
        self._stages[idx]=(doc,doc.rgb,doc.alpha,signatures[stage],rgb.copy(),
                           other.copy() if other is not None else None,size)
        self._used+=size
