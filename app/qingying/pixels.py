"""Optional local CPU fast path for float32 colour, detail and mask operations.

Only an explicitly built, ABI-matched file beside this module can be used.
There is no compilation, download or file search on startup. Missing binaries
and unsupported arrays return None so each operation can use its reference path.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor,wait
import ctypes as ct
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

_SIZE=ct.c_size_t
_PTR=ct.c_void_p
_FLOAT=ct.c_float
_INT=ct.c_int
_ABI=0x070002
_LEVELS=65536
_LUMA=np.array([.2126,.7152,.0722],np.float32)
_MIN_AREA=65536
_THREADS=max(1,min(5,(os.cpu_count() or 4)-1))
_POOL=ThreadPoolExecutor(max_workers=_THREADS,thread_name_prefix="SilverlayPixels")


@lru_cache(maxsize=1)
def _load():
    if os.name=="nt":
        filename="silverlay-pixels.dll"
    elif sys.platform.startswith("linux"):
        filename="libsilverlay-pixels.so"
    else:
        return None,"Unsupported operating system"
    path=Path(__file__).resolve().parent/"_pixels"/filename
    if not path.is_file():
        return None,"Optional library not built"
    try:
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=path.with_suffix(path.suffix+".sha256").read_text(encoding="ascii").strip():
            return None,"Build checksum mismatch"
        lib=ct.CDLL(str(path))
        lib.silverlay_pixels_abi.argtypes=[]
        lib.silverlay_pixels_abi.restype=ct.c_uint32
        if lib.silverlay_pixels_abi()!=_ABI:
            return None,"Pixel ABI mismatch"
        for name,tail in (
                ("sl_color",[_PTR]*5+[_INT]),
                ("sl_warp",[_PTR]*4+[_INT]*3),
                ("sl_background",[_PTR]*5),
                ("sl_sharpen",[_PTR]*4+[_FLOAT]*2),
                ("sl_protect",[_PTR]*7+[_INT]*4+[_FLOAT]*2)):
            fn=getattr(lib,name)
            fn.restype=None
            fn.argtypes=[_SIZE,_SIZE,*tail]
    except (OSError,AttributeError,ValueError,UnicodeError) as exc:
        return None,str(exc)
    return lib,digest


def status():
    if os.environ.get("SILVERLAY_NATIVE")=="0":
        return {"available":False,"reason":"Disabled by SILVERLAY_NATIVE"}
    lib,value=_load()
    if lib is None:
        return {"available":False,"reason":value}
    return {"available":True,"abi":hex(_ABI),"sha256":value,"max_workers":_THREADS}


def enabled():
    return os.environ.get("SILVERLAY_NATIVE")!="0" and _load()[0] is not None


def _valid(arr,channels=None):
    return (isinstance(arr,np.ndarray) and arr.dtype==np.float32 and
            arr.flags.c_contiguous and arr.flags.aligned and arr.size and
            ((arr.ndim==3 and arr.shape[2]==channels) if channels else arr.ndim==2) and
            max(arr.shape)<2**29)


def _pool_call(fn,n,arrays,params=(),*,step=1,check=None):
    """Join all C workers on every exit, also during cancellation or exceptions."""
    args=tuple(a.ctypes.data for a in arrays)+tuple(params)
    blocks=max(1,min(_THREADS,n*step//153600))
    # Bound uncancellable intervals on 50 MP frames. Per-call work may be
    # counted in rows (mask resize) or discrete pixels (colour and detail).
    chunk=max(1,4_500_000//step)
    for start in range(0,n,chunk):
        if check:
            check()
        end=min(n,start+chunk)
        if blocks<2:
            fn(start,end,*args)
            continue
        stride=math.ceil((end-start)/blocks)
        jobs=[]
        try:
            for i in range(start,end,stride):
                jobs.append(_POOL.submit(fn,i,min(i+stride,end),*args))
            for job in jobs:
                job.result()
        finally:
            wait(jobs)


@lru_cache(maxsize=1)
def _encode_table():
    from .engine import linear_to_srgb
    return linear_to_srgb(np.linspace(0.,1.,_LEVELS+1,dtype=np.float32))


def color(src,p,check):
    if not _valid(src,3) or src.size<_MIN_AREA*3 or not enabled():
        return None
    if not any(p[k] for k in ("temperature","tint","highlights","shadows","whites","blacks",
                              "contrast","vibrance","saturation","highlight_rolloff")):
        # Keep the no-edit path bit-exact for round trips.
        return None
    temp,tint=p["temperature"]*.01,p["tint"]*.01
    gains=np.exp(np.array([temp*.30+tint*.10,-tint*.20,-temp*.30+tint*.10],np.float32))
    gains/=float(gains@_LUMA)
    roll=p["highlight_rolloff"]
    values=np.array([2.**p["exposure"],*gains,p["highlights"]*.0022,p["shadows"]*.004,
                     p["whites"]*.0025,p["blacks"]*.0015,1.+p["contrast"]*.01,
                     1.+p["saturation"]*.01,p["vibrance"]*.01,.52*roll*.01,
                     min(1.,roll/15.)],np.float32)
    points=np.ascontiguousarray(p["curve"],dtype=np.float32)
    if points.ndim!=2 or points.shape[1]!=2 or not 2<=len(points)<=256:
        return None
    nc=0 if np.array_equal(points,[[0,0],[1,1]]) else len(points)
    if nc and (np.diff(points[:,0])<=0).any():
        return None
    out=np.empty_like(src)
    _pool_call(_load()[0].sl_color,src.size//3,(src,out,values,_encode_table(),points),(nc,),check=check)
    return out


@lru_cache(maxsize=5)
def _background_tables(ev,contrast,temp,sat):
    from .engine import srgb_to_linear,linear_to_srgb
    grid=np.linspace(0.,1.,_LEVELS+1,dtype=np.float32)
    if ev or temp:
        gains=np.exp(np.array([.003*temp,0.,-.003*temp],np.float32))
        gains/=float(gains@_LUMA)
        values=srgb_to_linear(grid)*np.float32(2.**ev)
        table=np.clip(linear_to_srgb(values[None,:]*gains[:,None]),0.,1.)
    else:
        table=np.tile(grid,(3,1))
    if contrast:
        table=np.clip((table-.5)*(1.+contrast*.01)+.5,0.,1.)
    matrix=(1.+sat*.01)*np.eye(3,dtype=np.float32)-(sat*.01)*_LUMA[None,:]
    return table,matrix


def background(src,mask,p,check):
    if not _valid(src,3) or src.size<_MIN_AREA*3 or not enabled():
        return None
    if not _valid(mask) or mask.shape!=src.shape[:2]:
        return None
    tables,mat=_background_tables(*(float(p.get(k,0.)) for k in
                    ("bg_exposure","bg_contrast","bg_temperature","bg_saturation")))
    out=np.empty_like(src)
    _pool_call(_load()[0].sl_background,mask.size,(src,out,mask,tables,mat),check=check)
    return out


def sharpen(src,low,grad,amount,fraction):
    if not _valid(src,3) or src.size<_MIN_AREA*3 or not enabled():
        return None
    if not (_valid(low,3) and _valid(grad) and low.shape==src.shape and grad.shape==src.shape[:2]):
        return None
    out=np.empty_like(src)
    _pool_call(_load()[0].sl_sharpen,grad.size,(src,low,grad,out),(amount*.012,fraction))
    return out


def protect(soft,base,masks,guard,freckles):
    if not _valid(soft) or soft.size<_MIN_AREA or not enabled():
        return None
    if not _valid(base) or soft.shape!=base.shape or len(masks)!=3:
        return None
    if not all(_valid(m) and m.shape==masks[0].shape for m in masks):
        return None
    h,w=soft.shape
    sh,sw=masks[0].shape
    tone=np.empty_like(soft)
    tex=np.empty_like(base)
    _pool_call(_load()[0].sl_protect,h,(soft,base,tone,tex,*masks),
               (w,h,sw,sh,guard,freckles),step=w)
    return tone,tex


def warp(src,mx,my):
    if not enabled() or not _valid(mx) or not _valid(my) or mx.shape!=my.shape:
        return None
    channels=1 if getattr(src,"ndim",None)==2 else 3
    if not _valid(src,None if channels==1 else channels) or mx.shape!=src.shape[:2]:
        return None
    h,w=mx.shape
    if max(h,w)>=32767 or mx.size>80_000_000:
        return None
    out=np.empty_like(src)
    _pool_call(_load()[0].sl_warp,h,(src,out,mx,my),(w,h,channels),step=w)
    return out
