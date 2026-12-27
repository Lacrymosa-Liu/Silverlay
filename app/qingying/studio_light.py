"""Photographer-directed scene controls for commercial portrait work.

The scene pass precedes individual retouching. Photographic microdetail is
carried by the original pixels. No generated faces, garments or light sources.
"""
from __future__ import annotations

import cv2
import numpy as np

from .segmentation import semantic_mask

RANGES = {"subject_exposure":(-2.,2.),"complexion":(-100.,100.),
          "skin_chroma":(-100.,100.),"skin_clarity_tone":(-100.,100.),
          "backdrop_even":(0.,100.),"backdrop_focus":(-100.,100.),
          "fabric_exposure":(-2.,2.),"fabric_white":(0.,100.),"fabric_wrinkles":(0.,100.),
          "fabric_moire":(0.,100.),"fabric_color":(-100.,100.),
          "bloom":(0.,100.)}
GROUPS={
    "人物光色":{"subject_exposure":"人物曝光 · EV","complexion":"皮肤明度","skin_chroma":"肤色饱和度",
                "skin_clarity_tone":"肤色  ·  透粉 ↔ 暖金"},
    "背景与柔光":{"backdrop_even":"背景匀净","backdrop_focus":"背景边缘压光","bloom":"高光柔光"},
    "衣物精修":{"fabric_exposure":"衣物曝光 · EV","fabric_white":"白衣提净","fabric_color":"衣物饱和度",
                "fabric_wrinkles":"减淡细褶","fabric_moire":"抑制彩色摩尔纹"}}
LUMA=np.array([.2126,.7152,.0722],np.float32)


def _ramp(v,lo,hi):
    v=np.clip((v-lo)/(hi-lo),0.,1.)
    return v*v*(3.-2.*v)


def _small(image,edge):
    h,w=image.shape[:2]
    f=min(1.,edge/max(w,h))
    if f>=1:
        return image
    return cv2.resize(image,(max(1,round(f*w)),max(1,round(f*h))),interpolation=cv2.INTER_AREA)


def _exposure(block,y,ev):
    # A monotonic highlight shoulder keeps white textiles and catchlights white.
    factor=2.**(ev*.48)
    return block*(factor/(1.+(factor-1.)*y))[...,None]-block


def _span(block):
    r,g,b=cv2.split(block)
    return cv2.max(cv2.max(r,g),b)-cv2.min(cv2.min(r,g),b)


def _complexion(block,y,p):
    # Preserve luminance detail while lifting broad skin values. Adapt the
    # strength near neutral whites, deep shadows and saturated cosmetics.
    chroma=_span(block)
    gate=_ramp(y,.06,.30)*(1.-_ramp(y,.80,.99))*(1.-.9*_ramp(chroma,.36,.62))
    offset=(y*(1.-y)*p["complexion"]*.0052)[...,None]
    # Chromatic correction uses zero-luma vectors to avoid a muddy overlay.
    diff=offset+(block-y[...,None])*(p["skin_chroma"]*.009)
    diff+=np.array([.00029,-.00035,.00042],np.float32)*(-p["skin_clarity_tone"])*np.array([.32,.35,1.7],np.float32)
    return diff*gate[...,None]


def _fabric(block,y,p,scale):
    diff=(block-y[...,None])*(p["fabric_color"]*.009)
    if p["fabric_exposure"]:
        diff+=_exposure(block,y,p["fabric_exposure"])
    if p["fabric_white"]:
        span=_span(block)
        white=_ramp(y,.44,.82)*(1.-_ramp(span,.065,.30))
        delta=.76*(y[...,None]-block)+(.42*y*(1.-y))[...,None]
        diff+=delta*(white*p["fabric_white"]*.01)[...,None]
    if p["fabric_wrinkles"]:
        from .skin_guard import broad_blur
        fine=broad_blur(y,max(.55,scale*.95))
        broad=broad_blur(y,max(1.2,scale*5.6))
        v=broad-fine
        amount=np.exp(-np.square(v/.083))*(p["fabric_wrinkles"]*.0096)
        diff+=(amount*v)[...,None]
    if p["fabric_moire"]:
        # Chroma only. Keep real weave and printed edges by reducing the
        # response at strong luminance edges or coherent broad colour shifts.
        chroma=block-y[...,None]
        blur=cv2.GaussianBlur(chroma,(0,0),max(1.35,scale*2.1))
        grad=np.abs(y-cv2.GaussianBlur(y,(0,0),max(.6,scale)))
        v=blur-chroma
        gate=(1.-_ramp(grad,.04,.16))*(1.-_ramp(np.max(abs(v),axis=2),.055,.16))
        diff+=v*(gate*(p["fabric_moire"]*.01))[...,None]
    return diff


def _background_guide(rgb,mask):
    small=_small(rgb,1000)
    m=cv2.resize(mask,small.shape[1::-1],interpolation=cv2.INTER_AREA)
    radius=max(.75,.011*max(m.shape))
    from .skin_guard import broad_blur
    smooth=broad_blur(m,radius)
    avg=broad_blur(small*m[...,None],radius)
    ref=avg/np.maximum(.001,smooth[...,None])
    return ref.astype(np.float32)


def _expand(small,width,height,row0,row1):
    # One global pixel grid for every stripe. A local cv2.resize() of each
    # tile would change the sampling phase at the stripe boundaries.
    scale_x=small.shape[1]/width
    scale_y=small.shape[0]/height
    grid=np.array([[scale_x,0.,.5*scale_x-.5],
                   [0.,scale_y,(row0+.5)*scale_y-.5]],np.float64)
    return cv2.warpAffine(small,grid,(width,row1-row0),
                          flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


def _bloom_guide(rgb):
    small=_small(rgb,1100)
    h,w=small.shape[:2]
    high=_ramp(small@LUMA,.53,.96)
    bright=small*high[...,None]
    f=max(1.,.008*max(w,h))
    from .skin_guard import broad_blur
    return broad_blur(bright,f)*.60+broad_blur(bright,f*2.8)*.4


def _project_change(rgb,base,corrected,checkpoint):
    """Upsample just the local colour correction, preserving native detail.

    Fit each correction channel against nearby unedited intensity. At a dark
    hair against skin or the edge of a light blouse, the native pixel chooses
    the appropriate side. Regularize small variations and cap amplification.
    """
    h,w=rgb.shape[:2]
    y=base@LUMA
    mean=cv2.blur(y,(5,5))
    variance=cv2.blur(y*y,(5,5))-mean*mean
    delta=corrected-base
    cov=cv2.blur(delta*y[...,None],(5,5))-cv2.blur(delta,(5,5))*mean[...,None]
    slope=np.clip(cov/(np.maximum(variance,0.)+.00074)[...,None],-.76,.45)
    offset=delta-slope*y[...,None]
    out=np.empty_like(rgb)
    for top in range(0,h,320):
        checkpoint()
        stop=min(h,top+320)
        src=rgb[top:stop]
        gain=_expand(slope,w,h,top,stop)
        gain*=(src@LUMA)[...,None]
        gain+=_expand(offset,w,h,top,stop)
        np.add(src,gain,out=out[top:stop])
    return np.clip(out,0.,1.,out=out)


def apply(doc,rgb,p,checkpoint):
    if not any(p.get(k) for k in RANGES):
        return rgb
    h,w=rgb.shape[:2]
    if max(h,w)<=2200:
        return _direct(doc,rgb,p,checkpoint)
    # A moiré correction must see the actual high-resolution chroma pattern.
    # All other adjustments vary at or below the masks' working frequency.
    if p["fabric_moire"]:
        moire={key:0. for key in RANGES}
        moire["fabric_moire"]=p["fabric_moire"]
        rgb=_direct(doc,rgb,moire,checkpoint)
        p={**p,"fabric_moire":0.}
        if not any(p.get(k) for k in RANGES):
            return rgb
    from .engine import prepare_preview
    proxy=prepare_preview(doc,1920)
    base=cv2.resize(rgb,(proxy.width,proxy.height),interpolation=cv2.INTER_AREA)
    corrected=_direct(proxy,base,p,checkpoint)
    checkpoint()
    return _project_change(rgb,base,corrected,checkpoint)


def _direct(doc,rgb,p,checkpoint):
    if not any(p.get(k) for k in RANGES):
        return rgb
    h,w=rgb.shape[:2]
    scale=min(4.,max(w,h)/1800.)
    groups=[]
    if p["subject_exposure"]:
        groups.append("subject")
    if p["complexion"] or p["skin_clarity_tone"] or p["skin_chroma"]:
        groups.append("skin")
    if any(p[k] for k in GROUPS["衣物精修"]):
        groups.append("clothes")
    if p["backdrop_focus"] or p["backdrop_even"]:
        groups.append("background")
    result=rgb.copy()
    for kind in groups:
        checkpoint()
        mask=semantic_mask(doc,kind,conservative=kind in ("clothes","background"))
        # Blend only within a person. A slightly softer skin gate prevents
        # a visible boundary where hair touches the forehead and chin.
        if kind=="skin":
            soft=_small(mask,840)
            soft=cv2.GaussianBlur(soft,(0,0),max(.7,max(soft.shape)*.0037))
            mask*=.52
            mask+=cv2.resize(soft,(w,h))*.48
        reference=_background_guide(rgb,mask) if kind=="background" and p["backdrop_even"] else None
        pad=round(26*scale)+3 if kind=="clothes" else 0
        for top in range(0,h,256):
            checkpoint()
            stop=min(top+256,h)
            rows=slice(top,stop)
            region=mask[rows]
            if not np.any(region>.001):
                continue
            src=rgb[rows]
            y=src@LUMA
            if kind=="subject":
                delta=_exposure(src,y,p["subject_exposure"])
            elif kind=="skin":
                delta=_complexion(src,y,p)
            elif kind=="clothes":
                start=max(0,top-pad)
                b=rgb[start:stop+pad]
                delta=_fabric(b,b@LUMA,p,scale)[top-start:stop-start]
            else:
                xx=np.linspace(-1,1,w,dtype=np.float32)[None,:]
                yy=np.arange(top,stop,dtype=np.float32)[:,None]*2/max(1,h-1)-1
                rim=_ramp(np.sqrt(xx*xx+yy*yy),.24,1.28)
                delta=_exposure(src,y,-rim*p["backdrop_focus"]*.014)
                if reference is not None:
                    smooth=_expand(reference,w,h,top,stop)
                    attenuation=np.exp(-np.square(((smooth-src)@LUMA)/.135))
                    delta+=(smooth-src)*(attenuation*p["backdrop_even"]*.0095)[...,None]
            result[rows]+=delta*region[...,None]
        del mask
    if p["bloom"]:
        guide=_bloom_guide(result)
        for top in range(0,h,384):
            checkpoint()
            stop=min(top+384,h)
            section=result[top:stop]
            veil=_expand(guide,w,h,top,stop)
            section+=(1.-section)*veil*(p["bloom"]*.0041)
    return np.clip(result,0.,1.,out=result)
