"""Preserve the contrast of compact, dark, non-red details during skin work.

Locations are computed from this picture only. They are never put into a
cross-photo preset. Existing manual healing is downstream and stays effective.
"""
from __future__ import annotations

from collections import OrderedDict
import math
from threading import RLock
from typing import NamedTuple
import cv2
import numpy as np

from .model_runtime import analysis_image
from .portrait import _OVAL,_skin_exclusions

_EDGE=1280
_cache=OrderedDict()
_lock=RLock()
_LUMA=np.array((.2126,.7152,.0722),np.float32)


class Mark(NamedTuple):
    x:float
    y:float
    radius:float
    confidence:float


def _ramp(x,a,b):
    t=max(0.,min(1.,(x-a)/(b-a)))
    return t*t*(3.-2.*t)


def _visible(image,points):
    h,w=image.shape[:2]
    width=float(np.linalg.norm(points[234]-points[454]))
    if width<136. or h<32 or w<32:
        return ()
    xy=np.rint(points).astype(np.int32)
    x0,y0=np.maximum(0,xy[_OVAL].min(axis=0)-1)
    x1,y1=np.minimum([w,h],xy[_OVAL].max(axis=0)+2)
    if x1-x0<40 or y1-y0<50:
        return ()
    xy-=[x0,y0]
    roi=image[y0:y1,x0:x1]
    skin=np.zeros(roi.shape[:2],np.uint8)
    cv2.fillPoly(skin,[xy[_OVAL]],1)
    for ids in _skin_exclusions(xy,True):
        cv2.fillPoly(skin,[xy[ids]],0)
    mask=cv2.distanceTransform(skin,cv2.DIST_L2,3)
    safe=mask>max(2.,.013*width)
    if safe.sum()<185:
        return ()
    lab=cv2.cvtColor(roi,cv2.COLOR_RGB2Lab)
    light=lab[...,0]
    fine=cv2.GaussianBlur(light,(0,0),max(.46,width*.001))
    broad=cv2.GaussianBlur(fine,(0,0),max(1.7,width*.009))
    noise=float(np.median(np.abs(light-fine)[safe]))
    threshold=max(4.1,noise*3.4)
    depth=broad-fine
    n,labels,stats,_=cv2.connectedComponentsWithStats((depth>threshold).astype(np.uint8),connectivity=8)
    if n<2:
        return ()
    dx,dy,area=stats[:,2:].T
    short=np.minimum(dx,dy)
    long=np.maximum(dx,dy)
    keep=((area>=max(2.,math.pi*(.0017*width)**2))&(area<=math.pi*max(2.4,.013*width)**2)
          &(long<=2.1*short)&(area>=.46*dx*dy)&(long<=max(5.,.028*width)))
    keep[0]=False
    candidates=[]
    # Keep the search bounded on dense speckle or a printed texture.
    peaks=np.zeros(n,np.float32)
    np.maximum.at(peaks,labels[safe],depth[safe])
    ids=np.flatnonzero(keep&(peaks>max(6.,threshold*1.28)))
    for i in ids[np.argsort(-peaks[ids],kind="stable")[:96]]:
        x,y,a,b,size=map(int,stats[i])
        core=np.s_[y:y+b,x:x+a]
        weight=depth[core]*(labels[core]==i)
        total=max(1e-6,weight.sum())
        cx=x+float(weight.sum(axis=0)@np.arange(a)/total)
        cy=y+float(weight.sum(axis=1)@np.arange(b)/total)
        r=max(1.04,math.sqrt(size/math.pi))
        if r<.00265*width or mask[round(cy),round(cx)]<max(3.,r*2.45):
            continue
        d=int(math.ceil(3*r+2))
        left,top=round(cx)-d,round(cy)-d
        if min(left,top)<0 or left+2*d>=roi.shape[1] or top+2*d>=roi.shape[0]:
            continue
        yy,xx=np.ogrid[top:top+2*d+1,left:left+2*d+1]
        t=((xx-cx)**2+(yy-cy)**2)/(r*r)
        sample=lab[top:top+2*d+1,left:left+2*d+1]
        rim=sample[(t>=1.75**2)&(t<=2.85**2)]
        mid=sample[t<=.79**2]
        if len(mid)==0 or len(rim)<12:
            continue
        a0=np.median(mid,axis=0)
        a1=np.median(rim,axis=0)
        diff=float(a1[0]-a0[0])
        if diff<7.5 or a1[0]<17.:
            continue
        # Both a narrow dark edge and a bright pore can produce a local
        # maximum. A true compact spot should be surrounded by lighter skin.
        lo,hi=np.percentile(rim[:,0],[10,90])
        circular=_ramp((lo-a0[0])/diff,.18,.67)
        smooth=1.-_ramp((hi-lo)/diff,.85,1.65)
        red=float(a0[1]-a1[1])
        excess=red-.16*max(0.,diff-13.)
        pigment=1.-_ramp(excess,2.4,6.2)
        clarity=_ramp(diff,max(7.,noise*4.),max(13.,noise*6.5))
        confidence=round(float(circular*smooth*pigment*clarity),4)
        if confidence<.24:
            continue
        candidates.append(Mark((cx+int(x0))/(w-1),(cy+int(y0))/(h-1),r/w,confidence))
    # An isolated beauty mark can coexist with a wider freckle pattern.
    # Nearby oversampled components must not apply the same edit twice.
    output=[]
    for m in sorted(candidates,key=lambda p:-p.confidence):
        if any(math.hypot((p.x-m.x)*w,(p.y-m.y)*h)<2.3*w*(p.radius+m.radius) for p in output):
            continue
        output.append(m)
        if len(output)>=12:
            break
    return tuple(output)


def detect(doc,face):
    if not face or len(face.get("landmarks",()))<468:
        return ()
    src=analysis_image(doc,_EDGE)
    h,w=src.shape[:2]
    pts=np.asarray(face["landmarks"],np.float32)*np.float32([w-1,h-1])
    if len(doc.source_hash)!=64:
        return _visible(src,pts)
    from hashlib import blake2b
    key=(doc.source_hash,bool(doc.metadata.get("preview_only")),w,h,
         blake2b(pts.tobytes(),digest_size=16).digest())
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    found=_visible(src,pts)
    with _lock:
        _cache[key]=found
        while len(_cache)>24:
            _cache.popitem(last=False)
    return found


def references(doc,face,rgb,mask):
    """Capture only small regions before retouching, after scene and colour edits."""
    h,w=mask.shape
    result=[]
    for m in detect(doc,face):
        x,y=m.x*(w-1),m.y*(h-1)
        if mask[round(y),round(x)]<=.035:
            continue
        r=max(.80,m.radius*w)
        d=math.ceil(3.2*r)
        x0,y0=round(x)-d,round(y)-d
        if x0<0 or y0<0 or x0+2*d>=w or y0+2*d>=h:
            continue
        rect=np.s_[y0:y0+2*d+1,x0:x0+2*d+1]
        result.append((rect,rgb[rect].copy(),x-x0,y-y0,r,m.confidence))
    return result


def restore(rgb,mask,references,amount):
    """Keep neighbouring retouch colour; return only lost contrast at the point."""
    for rect,base,x,y,r,confidence in references:
        target=rgb[rect]
        if np.array_equal(base,target):
            continue
        h,w=base.shape[:2]
        yy,xx=np.ogrid[:h,:w]
        d=np.hypot(xx-x,yy-y).astype(np.float32)/r
        allowed=mask[rect]
        rim=(d>1.85)&(d<2.92)&(allowed>.14)
        if np.count_nonzero(rim)<8:
            continue
        change=target-base
        offset=np.median(change[rim],axis=0)
        excess=change-offset
        lost=excess@_LUMA
        positive=np.clip(lost/.014,0.,1.)
        alpha=np.clip((1.88-d)/.85,0.,1.)
        alpha=alpha*alpha*(3.-2.*alpha)*positive*np.minimum(1.,allowed*3.2)
        alpha*=amount*.01*confidence
        # A protected pixel can only give back detail the retoucher faded.
        # Never create a spot where the two frames were already identical.
        alpha[np.all(change==0.,axis=2)]=0.
        target-=alpha[...,None]*excess
        np.clip(target,0.,1.,out=target)
    return rgb
