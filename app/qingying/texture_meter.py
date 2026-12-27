"""Measure local complexion structure before retouch.

An image-scale observation for automatic recipes only. Dots are measured as
compact, two-dimensional dark responses on each cheek at a common subject
scale. Skin tone, hair colour and facial identity are never compared with
templates. Broad changes in light and temporary red bumps have their own
signals, so preserving one kind of detail need not preserve all blemishes.
"""
from __future__ import annotations
import cv2
import numpy as np


def _unit(x):
    x=max(0.,min(1.,float(x)))
    return x*x*(3.-2.*x)


def _patch(lab,selected,origin,axis,down,width):
    """Align just the upper cheeks through the nose, leaving hair and mouth out."""
    scale=min(410.,width)
    half=round(.439*scale)
    top=round(.035*scale)
    size=(2*half,round(.40*scale))
    ratio=width/scale
    transform=np.column_stack((axis*ratio,down*ratio,origin+ratio*(-half*axis+top*down)))
    fragment=cv2.warpAffine(lab,transform,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT)
    region=cv2.warpAffine(selected.astype(np.uint8),transform,size,flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    return fragment,region,scale


def observe(lab,selected,origin,axis,down,width):
    if width<125:
        return {}
    pixels,region,scale=_patch(lab,selected,origin,axis,down,width)
    erode=max(1,round(scale*.013))
    safe=cv2.erode(region,np.ones((2*erode+1,)*2,np.uint8)).astype(bool)
    y,x=np.indices(region.shape,dtype=np.float32)
    u=(x-region.shape[1]*.5)/scale
    v=y/scale+.035
    safe&=(np.abs(u)<.395)&(v>.066)&(v<.370)
    # Nostril rims create a dense group of dark peaks in an otherwise clean face.
    safe&=(np.abs(u)>.138)|(v<.203)
    if safe.sum()<.037*scale**2:
        return {}
    def blur(a,sigma):
        return cv2.GaussianBlur(a,(0,0),max(.55,sigma*scale))
    micro=blur(pixels,.0029)
    middle=blur(micro,.0106)
    wide=blur(micro,.030)
    diff=middle-micro
    strength=diff[...,0]
    # Local maxima must stand clear of the surrounding skin on *both* axes.
    r=max(1,round(.0085*scale))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2)
    peak=(strength>=cv2.dilate(strength,kernel))&safe
    noise=float(np.median(np.abs((pixels[...,0]-micro[...,0])[safe])))
    floor=max(1.15,noise*2.35)
    peak&=strength>floor
    c=micro[...,0]
    radius=max(2,round(.010*scale))
    yy,xx=np.nonzero(peak)
    ok=(yy>=radius)&(xx>=radius)&(yy<c.shape[0]-radius)&(xx<c.shape[1]-radius)
    yy,xx=yy[ok],xx[ok]
    center=c[yy,xx]
    offsets=[(0,radius),(radius,0),(round(radius*.72),round(radius*.72)),(round(radius*.72),-round(radius*.72))]
    response=np.stack([(c[yy+a,xx+b]+c[yy-a,xx-b])*.5-center for a,b in offsets])
    a=-diff[yy,xx,1]
    b=-diff[yy,xx,2]
    depth=strength[yy,xx]
    # Opposing shadows cancel at an edge. Reject long hairs even if the
    # local brightness would have qualified as a compact spot.
    compact=(np.min(response,axis=0)>.19*depth)&(np.max(response,axis=0)<3.65*depth)
    brown=compact&(a-.63*b<3.)&(a<5.2)&(a>-.7)&(b>-.95)&(depth<13.)
    warm=brown&(b>.35)&(b+.48*a>1.)
    red=compact&(a>2.7)&(a-.63*b>2.8)
    mid=(np.abs(u[yy,xx])<.185)&(v[yy,xx]<.20)
    # Separate isolated defects from a repeated texture running across
    # both cheeks and/or the nasal bridge.
    dots=float(brown.sum())
    area=np.count_nonzero(safe)/scale**2
    expected=dots*.155/area
    pig=float(warm.sum())*.155/area
    core=float((brown&mid).sum())
    # Account for broad directional light and directional shadow patterns.
    deviations=np.abs((wide[...,0]-middle[...,0])[safe])
    p80,p94,p98=np.percentile(deviations,[80.,94.,98.])
    return dict(cheek_sample_area=float(area),dot_density=expected,warm_dots=pig,
                mid_dots=core,red_dots=float(red.sum())*.155/area,
                dot_contrast=float(np.median(depth[brown])) if dots else 0.,
                micro_noise=noise,shadow_low=float(p80),shadow_high=float(p94),shadow_peak=float(p98))


def profile(stats):
    """A continuous caution signal, never a blemish or freckle diagnosis."""
    def gate(key,lo,hi):
        return _unit((stats.get(key,0.)-lo)/(hi-lo))
    warm=gate("warm_dots",18.,58.)
    frequent=gate("dot_density",39.,95.)
    bridge=gate("mid_dots",6.,25.)
    # A dense veil, repeated catchlights or shadows across the skin can
    # also trigger this. Such fabric and lighting should be protected too.
    repeated=(.76*warm+.24*bridge)*frequent
    repeated=max(repeated,.84*warm*gate("dot_density",46.,81.))
    repeated*=1.-.43*gate("red_dots",3.,12.)
    scattered=gate("shadow_high",4.5,9.6)*gate("shadow_low",2.,5.1)
    scattered=max(scattered,.85*gate("skin_detail_span",27.,53.)*warm*frequent)
    scatter=max(scattered,.31*gate("shadow_peak",7.,13.))
    return dict(repeated_texture=repeated,light_pattern=scatter)


def preserve(p,stats):
    """Restrict the combined action of uniformity, frequency and spot tools."""
    detail=stats.get("repeated_texture",0.)
    light=stats.get("light_pattern",0.)
    if max(detail,light)<.015:
        return
    def scale(keys,k):
        for name in keys.split():
            if name in p:
                p[name]*=k
    dense=max(detail,.76*light)
    if "freckle_guard" in p:
        p["freckle_guard"]+=(100.-p["freckle_guard"])*min(1.,detail*1.30)
    if "skin_detail" in p:
        p["skin_detail"]+=(99.-p["skin_detail"])*(.87*dense)
    scale("skin_smooth skin_uniform",1.-.75*dense)
    scale("skin_even",1.-.81*dense)
    scale("skin_dark_spots",1.-.995*detail)
    scale("skin_blemish",1.-.88*dense)
    # Red bumps remain correctable even among freckles and under directional light.
    scale("skin_red_spots",1.-.76*dense*(1.-_unit(stats.get("red_dots",0.)/5.)))
    scale("skin_shine",1.-.45*dense)
    scale("skin_brighten skin_redness skin_yellow",1.-.42*dense)
    scale("skin_gloss midface_volume nose_light",1.-.53*light)
    scale("skin_sculpt face_fill face_shadow",1.-.34*light)
    scale("eye_lines forehead_lines mouth_lines nasolabial",1.-.41*detail)
    scale("face_highlight skin_tone",1.-.26*dense)
