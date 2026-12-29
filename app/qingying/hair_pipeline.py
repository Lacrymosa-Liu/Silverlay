"""Compose independently measured hair operations in photograph coordinates."""
from __future__ import annotations

import cv2
import numpy as np

from . import hair_specs as spec
from .people import match_face, ordered_people, photo_faces

COMPONENTS={"hairline_auto":("hairline_auto",),"hair_volume":spec.SHAPE[1:],
            "hair_part":("hair_part_fill",),"stray_skin":("hair_stray_face",),
            "stray_auto":("hair_stray_background",),
            "hair_colour":spec.FINISH}


def inspect_component(doc,face,others,module):
    """Share source eligibility between automation and the Qt parameter deck."""
    from importlib import import_module
    keys=COMPONENTS[module]
    detector=import_module("."+module,__package__)
    result=detector.inspect(doc,face,others)
    enabled=set(result.get("available",keys if result["status"]=="ok" else ()))
    disabled={k:result.get("reasons",{}).get(k,result["message"]) for k in keys if k not in enabled}
    return result["message"],disabled


def inspect(doc,state,faces=()):
    face=state.get("face")
    if face is None:
        return {"available":[],"reason":"请先定位并选择人物"}
    others=[f for f in photo_faces(state,faces) if not match_face(f,face)]
    notes={}
    available=[]
    reasons={}
    for module,keys in COMPONENTS.items():
        note,blocked=inspect_component(doc,face,others,module)
        notes[module]=note
        reasons.update(blocked)
        available.extend(k for k in keys if k not in blocked)
    if "hair_dye_amount" in available:
        available.append("hair_dye")
    return {"available":available,"skipped":reasons,"notes":notes}


def with_context(p,state,faces):
    """Persist other detected faces for ownership. No changes to their recipes."""
    if not state.get("face") or not spec.any_person(p,state):
        return state
    from .people import with_neighbours
    return with_neighbours(state,faces)


def _settings(p,state,keys):
    if not spec.any_person(p,state,keys):
        return
    rows=ordered_people(p,state)
    for row in rows:
        face=row["face"]
        values=row["params"]
        if face and spec.active(values,keys):
            yield face,values,[other["face"] for other in rows if other is not row]


def _restore(before,after,records,kind,checkpoint):
    """Paint back only an operator's contribution. Preserve all earlier edits.

    Thick antialiased polylines are rasterized in bounded overlapping strips.
    Unlike a hair clone, a recovery stroke needs no donor pixels.
    """
    if before is after:
        return after
    h,w=before.shape[:2]
    for stroke in records:
        if not stroke["strength"] or stroke["target"] not in (kind,"all"):
            continue
        pts=np.float32(stroke["points"])*[w-1,h-1]
        radius=max(.55,stroke["radius"]*w)
        # Subpixel coverage, with a soft edge and a fully opaque centre.
        blur=max(.35,radius*.16)
        pad=int(np.ceil(3.5*blur))+4
        x0,y0=np.maximum(0,np.floor(pts.min(0)-radius-pad)).astype(int)
        x1,y1=np.minimum((w,h),np.ceil(pts.max(0)+radius+pad+1)).astype(int)
        diameter=max(1,round(radius*1.72))
        if diameter>32000:
            raise ValueError("头发擦回笔刷过大")
        for y in range(y0,y1,512):
            checkpoint()
            a,b=max(0,y-pad),min(h,min(y1,y+512)+pad)
            # A large export must not do a multi-thousand pixel convolution.
            scale=min(1.,28./max(1.,radius))
            sw,sh=max(1,round((x1-x0)*scale)),max(1,round((b-a)*scale))
            v=np.zeros((sh,sw),np.uint8)
            q=np.rint(((pts-[x0,a]+.5)*[sw/(x1-x0),sh/(b-a)]-.5)*16).astype(np.int32)
            if len(q)==1:
                cv2.circle(v,tuple(q[0]),max(7,round(radius*scale*14)),255,-1,cv2.LINE_AA,4)
            else:
                cv2.polylines(v,[q],False,255,max(1,round(diameter*scale)),cv2.LINE_AA,4)
            v=cv2.GaussianBlur(v,(0,0),max(.32,blur*scale))
            if scale!=1.:
                v=cv2.resize(v,(x1-x0,b-a))
            stop=min(y1,y+512)
            alpha=v[y-a:stop-a,:,None].astype(np.float32)*(stroke["strength"]/255.)
            sl=np.s_[y:stop,x0:x1]
            dest=after[sl]
            src=before[sl]
            # Preserve the exact photograph, including values near 1.
            dest[:]=np.where(alpha>=1.-1.e-6,src,dest+(src-dest)*alpha)
    return after


def _repaired(before, after, checkpoint):
    """Keep sparse ownership of pixels already rebuilt from skin or backdrop."""
    if before is after:
        return []
    rows = []
    for y in range(0, len(before), 256):
        checkpoint()
        first, last = before[y:y+256], after[y:y+256]
        # One channel at a time, bounded even for camera-sized renders.
        changed = first[..., 0] != last[..., 0]
        for c in (1, 2):
            changed |= first[..., c] != last[..., c]
        if changed.any():
            yy, xx = np.nonzero(changed)
            rows.append((yy+y, xx))
    return rows


def surface(doc,rgb,p,state,checkpoint):
    """Repair first, then tone the real hair. The model always sees the source."""
    restores=state.get("hair_restore",())
    for face,v,others in _settings(p,state,spec.SURFACE):
        checkpoint()
        repaired = []
        finish = spec.active(v,spec.FINISH)
        if v["hair_stray_background"] or v["hair_stray_face"]:
            base=rgb
            if v["hair_stray_background"]:
                from . import stray_auto
                rgb=stray_auto.apply(doc,rgb,face,v["hair_stray_background"],others,checkpoint)
                checkpoint()
            if v["hair_stray_face"]:
                from . import stray_skin
                rgb=stray_skin.apply(doc,rgb,face,v["hair_stray_face"],others,checkpoint)
                checkpoint()
            rgb=_restore(base,rgb,restores,"stray",checkpoint)
            if finish:
                repaired = _repaired(base, rgb, checkpoint)
            del base
        if v["hair_part_fill"]:
            from . import hair_part
            layer=hair_part.apply(doc,rgb,face,v["hair_part_fill"],others,checkpoint)
            rgb=_restore(rgb,layer,restores,"part",checkpoint)
            checkpoint()
        if finish:
            from . import hair_colour
            layer=hair_colour.finish(doc,rgb,face,v,others,checkpoint)
            # A restored cheek must not inherit source colour or shine
            # through an uncertain fringe of the original hair matte.
            if layer is not rgb:
                for index in repaired:
                    layer[index] = rgb[index]
            rgb=_restore(rgb,layer,restores,"color",checkpoint)
            checkpoint()
    return rgb


def warp(doc,rgb,alpha,p,state,checkpoint=lambda:None):
    """Shared by export, display, local overlays and the inverse sampling grid."""
    for face,v,others in _settings(p,state,spec.SHAPE):
        checkpoint()
        if v["hairline_auto"]:
            from .hairline_auto import apply
            rgb=apply(doc,rgb,face,v["hairline_auto"],others,checkpoint)
            if alpha is not None:
                alpha=apply(doc,alpha,face,v["hairline_auto"],others,checkpoint)
        if any(v[k] for k in spec.SHAPE[1:]):
            from .hair_volume import apply
            rgb=apply(doc,rgb,face,v,others,checkpoint)
            if alpha is not None:
                alpha=apply(doc,alpha,face,v,others,checkpoint)
        checkpoint()
    return rgb,alpha
