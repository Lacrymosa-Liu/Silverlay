"""Independent group mixing for the current auto edit.

The blend is between suggestions and the photographer's prior slider values,
never two image buffers. Moving 100 → 0 → 100 returns exactly to the same
recipe. Fields outside the current suggestion, manual brushes and other
people are kept, including their geometry. There is no new export operation.
"""
from __future__ import annotations
from copy import deepcopy

from . import recipe,sync,beauty
from .portrait_specs import EXTRA_GROUPS
from .styles import materialize_portrait_style

GROUPS={
    "texture":"肤质与瑕疵",
    "tone":"肤色与提亮",
    "model":"五官光影",
    "face":"脸型与五官",
    "eyes":"眼神与牙齿",
    "cosmetics":"妆容与唇色",
    "body":"身体肤质",
    "hair":"头发",
    "light":"全图光色",
    "scene":"人物与环境",
    "detail":"画质与氛围",
}

def maximum(group):
    """Common adjustment bounds for the desktop and adaptive presets."""
    return 100 if group in ("face","light","scene","tone") else 125


def category(k):
    if k in sync.SHAPE:
        return "face"
    if k in sync.BODY:
        return "body"
    if k in ("lip_color","lip_tint","lip_brighten","lip_saturation","skin_rose","blush","brow_define",*beauty.EYE_KEYS):
        return "cosmetics"
    if k in ("skin_uniform","skin_brighten","skin_tone","skin_redness","skin_yellow"):
        return "tone"
    if k in (*EXTRA_GROUPS["面部布光"],"skin_gloss","skin_sculpt"):
        return "model"
    if k in ("eye_bags","eye_brighten","eye_detail","teeth_whiten","under_eye",*EXTRA_GROUPS["眼睛增强"]):
        return "eyes"
    if k in sync.SKIN:
        return "texture"
    if k in recipe.HAIR_RANGES or k in recipe.hair_specs.PERSON:
        return "hair"
    if k in (*recipe.SCENE_RANGES,*recipe.BACKGROUND_PARAMS):
        return "scene"
    if k in sync.GROUPS["detail"][1]:
        return "detail"
    return "light"


class Mix:
    def __init__(self,before,after,report):
        self.before=materialize_portrait_style(recipe.validate_params(before))
        self.after=recipe.validate_params(after)
        self.fields={}
        # Do not blend the renderer version, direction labels or data arrays.
        for k in report["patch"]:
            if (k in recipe._RANGES or k=="lip_color") and self.before[k]!=self.after[k]:
                self.fields.setdefault(category(k),[]).append(k)
        self.groups={k:v for k,v in GROUPS.items() if self.fields.get(k)}
        self.amounts={k:100. for k in self.groups}

    def set(self,group,amount):
        if group not in self.amounts:
            raise ValueError("本次没有修改这个分组")
        self.amounts[group]=recipe._number(amount,0.,self.maximum(group),"分组比例")

    def maximum(self,group):
        # Respect geometry limits and avoid amplifying a scene-wide exposure
        # correction or changing the balance of a reference-matched set.
        return maximum(group)

    def resolve(self):
        p=deepcopy(self.after)
        for group,amount in self.amounts.items():
            if amount==100.:
                continue
            for k in self.fields[group]:
                if not amount:
                    p[k]=self.before[k]
                elif k in recipe._RANGES and not k.endswith("_hue"):
                    lo,hi=recipe._RANGES[k]
                    v=self.before[k]+(self.after[k]-self.before[k])*amount*.01
                    p[k]=round(min(hi,max(lo,v)),2 if "exposure" in k else 1)
        return recipe.validate_params(p)
