"""Describe the source of an adaptive preset without storing its portrait."""
from __future__ import annotations

from typing import NamedTuple
from weakref import ref

from . import adaptive_preset as adaptive, beauty, commercial
from .styles import materialize_portrait_style


class Direction(NamedTuple):
    title: str
    policy: dict
    baseline: dict | None = None
    amounts: dict | None = None
    groups: tuple | None = None


def remember(window,preset,measurements):
    """Retain one reversible UI source. A v1 application blocks older v2 edits."""
    if window.preview is not None and 0<=window.history_index<len(window.history):
        snapshot=window.history[window.history_index]
        window._preset_source=(ref(window.preview),snapshot,preset.get("strategy"),
                               measurements,preset.get("mix",{}),tuple(preset.get("groups",())))


def remember_batch(window,options,report,baseline):
    if "preset" in options:
        remember(window,options["preset"],baseline)
        return
    automatic=options.get("automatic",{})
    if automatic.get("individual"):
        # A single-person preset only describes the active sitter's decision.
        automatic={**automatic,"shape":report.get("shape",automatic.get("shape",0.))}
    policy=_from_choices(automatic)
    values={}
    if policy and report.get("measurements",{}).get("portrait_available"):
        values={k:window.params[k] for k in report.get("patch",{}) if k in window.params}
    remember(window,{"strategy":policy},values)


def _origin(window):
    history=window.history[:window.history_index+1]
    preset=getattr(window,"_preset_source",None)
    previous=getattr(window,"_last_auto",None)
    mixed=getattr(window,"_last_mix",None)
    if previous and (previous[0] is not window.preview or previous[1]!=window.current_path):
        previous=None
    if preset and preset[0]() is not window.preview:
        preset=None
    if not previous and not preset:
        return None
    active=window.portrait.get("face")
    if not active:
        return None
    amounts={}
    for entry in reversed(history):
        # A face switch, a different treatment or a new portrait layer is
        # not a manual fine adjustment of the previous person's direction.
        if (entry[1].get("face")!=active or any(entry[0].get(k)!=window.params.get(k)
                for k in ("subject_treatment","portrait_style","portrait_style_amount"))):
            return None
        if preset and entry is preset[1]:
            if not preset[2] or not preset[3] or not adaptive.supported(preset[2]):
                return None
            # This estimate was already mixed during application. Do not
            # multiply it again when saving the next few manual tweaks.
            baseline=materialize_portrait_style(window.params)
            baseline.update(preset[3])
            return Direction("已应用",dict(preset[2]),baseline,dict(preset[4]),preset[5])
        if previous and mixed and mixed[0] is previous and mixed[1]==entry:
            amounts={k:v for k,v in mixed[2].items() if v!=100.}
        if previous and entry==previous[3]:
            policy=_from_choices(previous[4])
            if policy and adaptive.supported(policy):
                report=window.last_report.get(window.current_path,{})
                keys=report.get("patch",entry[0])
                baseline=materialize_portrait_style(window.params)
                baseline.update({k:adaptive.scaled(k,entry[0][k],amounts)
                                 for k in keys if k in entry[0]})
                return Direction("已应用",policy,baseline,amounts)
    return None


def sources(window):
    """Prefer a direction still on the active undo branch, never a stale photo."""
    origin=_origin(window)
    choices=[origin] if origin else []
    current=_from_choices(window._choices()) if hasattr(window,"_choices") else None
    if current and adaptive.supported(current) and not any(row.policy==current for row in choices):
        choices.append(Direction("智能页",current))
    # Ready to use without first applying a style to the source. These are
    # new strategies with no inferred manual differences.
    for name,key in [("逐人推荐","per_photo"),*((look.name,k) for k,look in beauty.LOOKS.items())]:
        choices.append(Direction(name,adaptive.strategy({"look":key})))
    return choices


def _from_choices(options):
    if (options.get("intent") not in commercial.INTENTS or not options.get("strength")
            or not options.get("include_face",True)):
        return None
    return adaptive.strategy({k:v for k,v in options.items() if k in adaptive.DEFAULT})


def choice_label(title,policy):
    if title in ("已应用","智能页"):
        if policy["scope"]!="full":
            return title+" · "+adaptive.describe(policy)
        key=policy["look"]
        look=("逐人推荐" if key=="per_photo" else "场景推荐" if key=="auto"
              else beauty.LOOKS[key].name)
        return title+" · "+look
    return title
