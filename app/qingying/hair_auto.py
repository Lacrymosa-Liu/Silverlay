"""Photo-conditioned, per-person hair finishing for portrait recipes.

Use the same inspected repair capabilities that the manual Hair workspace
exposes. Hair geometry and dye are independent creative controls; never infer
either from a portrait preset.
"""
from __future__ import annotations

import cv2

from . import hair_view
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
    expected=max(f.get("face_count",1) for f in (face,*unique))
    if expected>len(unique)+1 or len(unique)>4 or any(len(o.get("landmarks",()))!=478 for o in unique):
        # Do not let a one-person setting edit someone whose hair is not
        # yet assigned. The photographer may still use the manual controls.
        return {},{"hair_available":0.,"hair_unassigned_people":True}
    s=strength*.01
    result={}
    report={}
    def inspect(module):
        try:
            r=module.inspect(doc,face,unique)
            return r if r.get("status")=="ok" else None,False
        except (ImportError,OSError,RuntimeError,ValueError,cv2.error):
            return None,True

    def record(name,reading):
        value,failed=reading
        report[name+"_available"]=value is not None
        if failed:
            report[name+"_failed"]=True
        return value

    part=record("hair_part",inspect(hair_part))
    # The backdrop search and the interior checks use immutable source
    # pixels. Keep the two large interior crops out of memory together.
    def interior():
        return inspect(stray_skin),inspect(hair_colour)
    if hair_view.original(doc).width*face["bbox"][2]>=300:
        background,(skin,finish)=hair_view.paired(lambda:inspect(stray_auto),interior)
    else:
        background=inspect(stray_auto)
        skin,finish=interior()
    if part:
        width=float(part.get("width_px",0.))
        face_px=max(1.,face["bbox"][2]*doc.width)
        # Keep the natural part visible while reducing conspicuous scalp.
        result["hair_part_fill"]=(42.+24.*_unit(width/(.047*face_px)))*s
    stray=record("hair_stray_face",skin)
    if stray:
        traces=float(stray.get("traces",1.))
        result["hair_stray_face"]=(74.+18.*_unit(traces/6.))*s
    if record("hair_stray_background",background):
        result["hair_stray_background"]=76.*s
    color=record("hair_finish",finish)
    if color:
        report.update((key, value) for key, value in color.items()
                      if key.startswith("person_hair_") and key.endswith("_coverage"))
        # Dark hair benefits from sheen separation rather than uniform lift;
        # bright hair should retain real specular headroom.
        # Sample the same owned pixels that will be groomed. A second sitter
        # must never contribute highlights to this person's recommendation.
        if "person_hair_median" in color and "person_hair_p90" in color:
            mid=color["person_hair_median"]
            peak=color["person_hair_p90"]
            report.update(person_hair_median=mid,person_hair_p90=peak)
        else:
            fallback={} if unique else scene
            mid=fallback.get("hair_median",.36)
            peak=fallback.get("hair_p90",mid+.16)
        bright=_unit((peak-.61)/.34)
        separation=_unit((peak-mid-.05)/.23)
        silk,strand=62.,52.
        if "person_hair_disorder" in color and "person_hair_crossings" in color:
            disorder=color["person_hair_disorder"]
            crossings=color["person_hair_crossings"]
            report.update(person_hair_disorder=disorder,person_hair_crossings=crossings)
            # The two energies have distinct ranges. Give smooth locks a
            # light finish and spend more of the slider range on real breaks.
            silk=39.+47.*_unit((disorder-.002)/.011)
            strand=24.+56.*_unit(crossings/.014)
        # The manual lustre tool has a wider mask than grooming. Do not
        # suggest it when that mask also contains a detached second head.
        if color.get("detached_hair"):
            report["hair_lustre_unassigned"]=True
        else:
            result["hair_lustre"]=(55.+18.*separation-28.*bright)*s
        result.update(hair_silk=(silk-12.*bright)*s,hair_strand=(strand-8.*bright)*s)
    report["hair_available"]=float(bool(result))
    return result,report
