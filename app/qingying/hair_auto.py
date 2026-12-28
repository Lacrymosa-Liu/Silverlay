"""Photo-conditioned, per-person hair finishing for natural portrait recipes.

Use the same inspected repair capabilities that the manual Hair workspace
exposes. Hair geometry and dye are independent creative controls; never infer
either from a portrait preset.
"""
from __future__ import annotations

from .people import match_face


def _unit(x):
    return max(0.,min(1.,float(x)))


def plan(doc,face,others,scene,strength):
    if not face or not strength:
        return {},{}
    from . import hair_part,stray_skin,stray_auto,hair_colour
    unique=[]
    for other in others:
        if other and not match_face(other,face) and not any(match_face(other,f) for f in unique):
            unique.append(other)
    if face.get("face_count",1)>len(unique)+1:
        # Do not let a one-person setting edit someone whose hair is not
        # yet assigned. The photographer may still use the manual controls.
        return {},{"hair_available":0.,"hair_unassigned_people":True}
    s=strength*.01
    result={}
    report={}
    def inspect(name,module):
        try:
            r=module.inspect(doc,face,unique)
            report[name]=r.get("status")=="ok"
            return r if report[name] else None
        except (ImportError,OSError,RuntimeError,ValueError):
            report[name]=False
            return None
    part=inspect("hair_part_available",hair_part)
    if part:
        width=float(part.get("width_px",0.))
        face_px=max(1.,face["bbox"][2]*doc.width)
        # Keep the natural part visible while reducing conspicuous scalp.
        result["hair_part_fill"]=(42.+24.*_unit(width/(.047*face_px)))*s
    stray=inspect("hair_stray_face_available",stray_skin)
    if stray:
        traces=float(stray.get("traces",1.))
        result["hair_stray_face"]=(74.+18.*_unit(traces/6.))*s
    if inspect("hair_stray_background_available",stray_auto):
        result["hair_stray_background"]=76.*s
    color=inspect("hair_finish_available",hair_colour)
    if color:
        # Dark hair benefits from sheen separation rather than uniform lift;
        # bright hair should retain real specular headroom.
        mid=scene.get("hair_median",.36)
        peak=scene.get("hair_p90",mid+.16)
        bright=_unit((peak-.61)/.34)
        separation=_unit((peak-mid-.05)/.23)
        result.update(hair_lustre=(55.+18.*separation-28.*bright)*s,
                      hair_silk=(62.-12.*bright)*s,
                      hair_strand=(52.-8.*bright)*s)
    report["hair_available"]=float(bool(result))
    return result,report
