"""Editable, subject-local grooming palettes for portrait sessions.

A photographer chooses the palette. No identity or gender is estimated.
Only measurements of the unedited face determine the available pigment,
eye definition and contour. The renderer supplies the actual masks.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class Makeup:
    name: str
    shade: str
    tint: float
    light: float
    saturation: float
    blush: float
    rose: float
    brow: float
    eye: float


# Keep the same public palette fields as beauty.Makeup, without an import
# cycle. No palette uses global complexion lift or a face-wide rose wash.
PALETTES = {
    "groom_clear":    Makeup("原唇清眉", "nude",      0,  0, 0,  0, 0, 34, 51),
    "groom_warm":     Makeup("韩系暖棕", "brick",    39,  8, 5, 23, 0, 44, 35),
    "groom_business": Makeup("商务定型", "nude",     16,  6, 0,  0, 0, 68, 43),
    "groom_slate":    Makeup("哑光深眉", "milktea",  33,  0, 0,  0, 0, 87, 47),
    "groom_fashion":  Makeup("时装烟棕", "wine",     24,  0, 4,  4, 0, 66, 76),
    "groom_soft":     Makeup("柔和气色", "peach",    18, 17, 8, 38, 0, 25, 25),
}
TIPS = {
    "groom_clear": "保留原唇，轻理眉尾和睫毛根部。",
    "groom_warm": "暖棕眉色，轻提下眼睑，唇色略偏暖。",
    "groom_business": "理清眉峰和上睫毛，保留克制的唇色。",
    "groom_slate": "冷调深眉，压低暖唇色，收敛眼神光。",
    "groom_fashion": "加深眼窝和睫毛根部，唇色略偏深。",
    "groom_soft": "轻提眼神和唇部明度，双颊补一点暖色。",
}

EYE_KEYS = ("eye_shadow","eye_liner","lower_lid_light","brow_tone","brow_tail")
_EYES = {
    "groom_clear":     ( 0,13,12, -4,25),
    "groom_warm":      (38,43,38, 55,42),
    "groom_business":  (16,54, 7,-25,67),
    "groom_slate":     (17,66, 0,-43,81),
    "groom_fashion":   (72,86, 7,  4,65),
    "groom_soft":      ( 8,12,52, 21,17),
}
# Enhancement of existing highlights, iris and lip lines. The last three
# values are additive trims to the metered key, never independent relighting.
CONTOUR_KEYS = ("nose_light","orbital_depth","edge_contour")
_FINISH = {
    "groom_clear":     (45,30, 0, -6, -4,-11),
    "groom_warm":      (41,34,12, 10, -3, -7),
    "groom_business":  (30,23,18,  6, 12,  9),
    "groom_slate":     (10,15, 6, -6, 18, 26),
    "groom_fashion":   (47,37,10, 18, 23, 21),
    "groom_soft":      (50,36,25,  1,-12,-16),
}


def brow_measure(lab,points):
    """Read the natural brow density relative to nearby skin at 29 columns.

    Interpolate both edges of each photographed brow. The comparison follows
    its curvature and roll, and is local so a dark key is not a dense eyebrow.
    Return no estimate when either strip is too small or cut off.
    """
    import cv2
    import numpy as np
    from .portrait import _LEFT_BROW, _RIGHT_BROW
    points = np.asarray(points,np.float32)
    if points.ndim!=2 or points.shape[0]<468 or points.shape[1]<2:
        return {}
    h,w = lab.shape[:2]
    along = np.linspace(.23,3.77,29,dtype=np.float32)
    steps = along.astype(np.int32)
    t = (along-steps).astype(np.float32)[:,None]
    cross = np.array([-.93,-.56,.08,.35,.61,.89,1.33,1.62],np.float32)[:,None,None]
    samples = []
    for ids in (_LEFT_BROW,_RIGHT_BROW):
        paths = points[ids,:2].reshape(2,5,2)
        paths[1] = paths[1,::-1]
        high,low = paths[:,steps]*(1.-t)+paths[:,steps+1]*t
        if (np.linalg.norm(high[-1]-high[0])<12. or
                np.median(np.linalg.norm(low-high,axis=1))<1.):
            return {}
        xy = high+cross*(low-high)
        ok = ((xy[...,0]>0)&(xy[...,0]<w-1)&(xy[...,1]>0)&(xy[...,1]<h-1)).all(0)
        if ok.sum()<16:
            return {}
        rows = cv2.remap(lab,xy[:,ok],None,cv2.INTER_LINEAR)[...,0]
        base = np.percentile(rows[[0,1,6,7]],66,axis=0)
        depth = base-rows[2:6]
        relative = depth/np.maximum(26.,base)
        samples.append((np.median(depth),np.mean(relative>.55)))
    contrast,density = np.mean(samples,axis=0)
    return {"brow_contrast":float(contrast),"brow_density":float(density)}


def _tint_amount(m,stats):
    """Limit the intended Lab displacement, not just opacity.

    Equal slider values otherwise shift pale lips much farther than lips
    already close to the chosen studio shade. Use the renderer's own target.
    """
    if not m.tint or not {"lip_red","lip_yellow"}<=stats.keys():
        return m.tint
    import numpy as np
    from .portrait_features import LIP_PRESETS
    from .portrait_precision import lip_ink
    baseline = np.asarray((stats["lip_red"],stats["lip_yellow"]),np.float32)
    target = lip_ink(m.shade,np.asarray(LIP_PRESETS[m.shade],np.float32),baseline)
    distance = float(np.linalg.norm(target-baseline))
    limit = {"brick":4.6,"nude":2.2,"milktea":5.2,"wine":4.8,"peach":2.8}[m.shade]
    return min(m.tint,100.*limit/max(1.,distance))


def _amount(value):
    if isinstance(value,bool) or not isinstance(value,Real) or not 0. <= value <= 1.:
        raise ValueError("妆容强度应在 0 到 1 之间")
    return float(value)


def _ramp(value,low,high):
    t = min(1.,max(0.,(value-low)/(high-low)))
    return t*t*(3.-2.*t)


def eye_patch(name,strength):
    """Five common controls. Leave the photographer's side trims alone."""
    scale = _amount(strength)
    return {k:v*scale for k,v in zip(EYE_KEYS,_EYES.get(name,(0,)*5))}


def patch(name,stats,gain,*,standalone=False):
    """Makeup controls at a gain already adjusted for face size and obstruction.

    All palettes return the same numeric keys for repeatable switching. A zero
    gain clears the amounts without moving the inactive lip colour selector.
    A full treatment adds three relative contour trims. Standalone mode never
    writes a lighting slider. The common eye/hand guard runs after this step.
    """
    if not isinstance(name,str) or name not in PALETTES:
        raise ValueError("未识别的男士妆容")
    gain = _amount(gain)
    m = PALETTES[name]
    catch,iris,lines,nose,orbit,edge = _FINISH[name]
    s = stats or {}

    def value(key,default=0.):
        x = float(s.get(key,default))
        return x if math.isfinite(x) else default

    def ramp(key,low,high,default=0.):
        return _ramp(value(key,default),low,high)

    # A neutral monochrome conversion must not acquire coloured brows, lids
    # or lips. A full treatment already passes through respect_light later.
    chroma = ramp("chroma_high",1.,6.,20.)
    cast = ramp("colour_lighting",0.,1.)
    hot = ramp("face_overexposed",0.,1.)
    side = ramp("hard_side_light",0.,1.)
    yaw = ramp("yaw_proxy",.22,.73)
    paint = chroma*(1.-(.83 if standalone else .35)*max(cast,.60*hot))
    covered = bool(s.get("occluded_features") or s.get("cut_face"))
    active = bool(gain)
    if covered:
        gain = 0.
    face = gain*(1.-.43*yaw)
    frame = ramp("eye_frame_risk",.16,.69)
    hand = ramp("hand_eyes",.14,.59)
    visible = max(value("eye_visibility_left",1.),value("eye_visibility_right",1.))
    eyes = face*(1.-max(frame,hand))
    if visible<.05 or s.get("cut_eyes"):
        eyes = 0.
    dark = 1.-ramp("eye_darkest",2.,12.,12.)
    brow = max(ramp("brow_density",.34,.76)*(.56+.44*ramp("brow_contrast",13.,38.)),
               .80*ramp("brow_contrast",27.,46.))
    p = eye_patch(name,eyes)
    p["eye_shadow"] *= paint*(1.-.42*dark)*(1.-.23*side)
    p["brow_tone"] *= paint*(1.-.22*brow)
    p["lower_lid_light"] *= 1.-.55*hot
    p["brow_tail"] *= (1.-.24*dark)*(1.-.37*brow)
    p["eye_liner"] *= 1.-.27*dark
    p.update(brow_define=m.brow*eyes*(1.-.19*dark)*(1.-.41*brow),
             eye_detail=m.eye*eyes, eye_catchlight=catch*eyes*(1.-.66*hot),
             eye_iris=iris*eyes*(1.-.49*hot))

    # Lab a* alone confuses a warm key with lip colour. Compare the lip to
    # its own cheek and use the local yellow difference as a second cue.
    offset = value("lip_offset",11.)
    separation = max(offset,offset-.47*(value("lip_yellow",13.)-value("yellow",13.)))
    distinct = _ramp(separation,1.,10.)
    existing = max(ramp("existing_pigment",0.,1.),
                   _ramp(offset,16.,30.)*ramp("lip_density",31.,46.))
    # Near-black moustache hair, very pale lips and a painted mouth require
    # different treatment. Keep colour off hair and protect an existing shade.
    support = ramp("lip_luma",10.,30.,46.)*ramp("lip_density",2.,15.,24.)
    lips = face*support*(.20+.80*distinct)*(1.-.88*existing)
    if s.get("cut_mouth") or value("hand_lips")>=.76:
        lips = 0.
    tint = _tint_amount(m,s)*lips*paint
    if m.shade=="wine":
        tint *= .36+.64*ramp("lip_luma",27.,46.,46.)
    bright = 1.-ramp("lip_luma",38.,65.,46.)
    saturation = 1.-ramp("lip_density",26.,40.)
    red = _ramp(value("red",12.)-.48*value("yellow",14.),4.,13.)
    p.update(lip_tint=tint,lip_brighten=m.light*lips*bright*(1.-.71*hot),
             lip_saturation=m.saturation*lips*paint*saturation,lip_lines=lines*lips,
             blush=m.blush*face*paint*(1.-.86*red)*(1.-.81*existing))
    if active:
        # Even a zero-tint bare lip keeps the neutral selector. The special
        # 'original' token is reserved for an explicit lasting user pin.
        p["lip_color"] = m.shade
    if not standalone:
        light = face*(1.-.62*side)*(1.-.63*hot)*(1.-.47*cast)
        contact = ramp("contour_contact",.15,.68)
        p.update(nose_light=nose*light*(1.-.75*yaw)*(1.-.72*frame),
                 orbital_depth=orbit*eyes*(1.-.64*side)*(1.-.55*hot),
                 edge_contour=edge*light*(1.-contact))
    return p
