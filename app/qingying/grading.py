"""Display-referred RGB channel curves, monochrome mixer and split toning.

All edits operate in strips so a large RAW does not allocate full-frame Lab
arrays. The legacy master curve, HSL and film stages remain upstream.
"""
from __future__ import annotations

import cv2
import numpy as np

BANDS = ("shadows","midtones","highlights")
WHEELS = {f"grade_{k}_{c}": (0.,360.) if c=="hue" else (0.,100.) if c=="sat" else (-100.,100.)
          for k in BANDS for c in ("hue","sat","luma")}
RANGES = {**WHEELS, "grade_balance":(-100.,100.), "grade_mix":(0.,100.),
          "mono_amount":(0.,100.),
          **{"mono_"+k:(-100.,100.) for k in ("red","orange","yellow","green","aqua","blue","purple","magenta")}}
CHANNELS = ("curve_red","curve_green","curve_blue")
IDENTITY = [[0.,0.],[1.,1.]]
LUMA = np.array([.2126,.7152,.0722],np.float32)


def _smooth(t):
    u = np.clip(t,0,1)
    return u*u*(3.-2.*u)


def _monochrome(rgb,params):
    from .recipe import HSL_NAMES
    gray = rgb@LUMA
    values = [params["mono_"+k] for k in HSL_NAMES]
    if any(values):
        hsv = cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2HSV)
        h = hsv[...,0]
        # Smooth interpolation around the red seam, attenuated near neutrals.
        centers = (0,30,60,120,180,240,280,320,360)
        m = np.searchsorted(centers,h,side="right").clip(1,8)
        c = np.asarray(centers,np.float32)
        levels = np.asarray(values+values[:1],np.float32)
        t = _smooth((h-c[m-1])/(c[m]-c[m-1]))
        delta = levels[m-1]+(levels[m]-levels[m-1])*t
        gray += delta*.0028*hsv[...,1]*np.sqrt(np.maximum(hsv[...,2],0))
    amount = params["mono_amount"]*.01
    return rgb+(np.clip(gray,0.,1.)[...,None]-rgb)*amount


def _wheel_table(params):
    # The three wheels add a smooth function of input luminance. A float
    # sampled table avoids building multiple RGB temporaries per full frame.
    lum=np.linspace(0.,1.,16385,dtype=np.float32)[None,:]
    pivot = .5+params["grade_balance"]*.0027
    blend = .23+params["grade_mix"]*.0023
    shadows = 1-_smooth((lum-pivot+blend)/blend)
    highlights = _smooth((lum-pivot)/blend)
    midtones = 1.-shadows-highlights
    tint = np.zeros((*lum.shape,3),np.float32)
    for k,weight in zip(BANDS,(shadows,midtones,highlights)):
        hue,sat,l = (params[f"grade_{k}_{c}"] for c in ("hue","sat","luma"))
        if not sat and not l:
            continue
        v = cv2.cvtColor(np.array([[[hue,1.,1.]]],np.float32),cv2.COLOR_HSV2RGB)[0,0]
        tint += weight[...,None]*((v-float(v@LUMA))*(sat*.0024)+l*.0018)
    room = _smooth(np.minimum(lum,1.-lum)*8)
    return tint*(.18+.82*room[...,None])


def apply(rgb,params):
    curves = [(i,params[k]) for i,k in enumerate(CHANNELS) if params.get(k,IDENTITY)!=IDENTITY]
    tone = any(params.get(f"grade_{k}_{c}",0) for k in BANDS for c in ("sat","luma"))
    mono = params.get("mono_amount",0)
    if not (curves or tone or mono):
        return rgb
    table=_wheel_table(params) if tone else None
    out = np.empty_like(rgb,order="C")
    # cv2.remap uses signed 16-bit addressing. Transpose wide panoramas
    # so both the table and destination strip fit its dimensions.
    if rgb.shape[1]>=32767:
        return apply(np.ascontiguousarray(rgb.transpose(1,0,2)),params).transpose(1,0,2).copy()
    for y in range(0,len(rgb),384):
        block = rgb[y:y+384]
        if curves:
            block = block.copy()
            for i,points in curves:
                x,v = np.asarray(points,np.float32).T
                block[...,i] = np.interp(block[...,i],x,v)
        if mono:
            block = _monochrome(block,params)
        if tone:
            position=np.clip(block@LUMA,0.,1.)*16384
            block=block+cv2.remap(table,position,np.zeros_like(position),
                                 cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        np.clip(block,0.,1.,out=out[y:y+384])
    return out
