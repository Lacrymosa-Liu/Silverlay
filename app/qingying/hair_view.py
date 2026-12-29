"""Bounded source inspection for face-local hair filters.

All decisions are made on immutable, ungraded source pixels. A view stores
only its bounds and coordinate conversion in the cache, never a Document.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from threading import RLock
import hashlib

import cv2
import numpy as np

from . import model_runtime,segmentation
from .portrait import _OVAL


def smooth(v):
    t=np.clip(v,0.,1.)
    return t*t*(3.-2.*t)


def original(doc):
    parent=getattr(doc,"_analysis_source",None)
    return (parent() if parent else None) or doc


def paired(first, second):
    """Run two independent CPU passes. Keep the second on the caller."""
    if (os.cpu_count() or 1) >= 4:
        pool = None
        try:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Hair")
            future = pool.submit(first)
        except (OSError, RuntimeError, MemoryError):
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        else:
            with pool:
                right = second()
                return future.result(), right
    return first(), second()


def memo(capacity=9):
    """Cache compact masks by exact image, dimensions, landmarks and neighbours."""
    def decorate(fn):
        lock=RLock()
        cache=OrderedDict()
        def clear():
            with lock:
                cache.clear()
        def get(doc,face,others=()):
            source=original(doc)
            digest=getattr(source,"source_hash","")
            if len(digest)!=64:
                return fn(source,face,others)
            mark=hashlib.blake2s(digest_size=18)
            for geo in (face,*others):
                a=np.ascontiguousarray((geo or {}).get("landmarks",()),np.float32)
                mark.update(np.asarray(a.shape,dtype="<i4").tobytes())
                mark.update(a.tobytes())
            key=(digest,source.width,source.height,bool(source.metadata.get("preview_only")),mark.digest())
            with lock:
                if key in cache:
                    cache.move_to_end(key)
                    return cache[key]
            result=fn(source,face,others)
            with lock:
                cache[key]=result
                cache.move_to_end(key)
                while len(cache)>capacity:
                    cache.popitem(last=False)
            return result
        model_runtime.register_close(clear)
        get.clear=clear
        return get
    return decorate


@dataclass(frozen=True)
class Frame:
    w:int
    h:int
    bounds:tuple
    width:int
    height:int
    origin:np.ndarray
    horizontal:np.ndarray
    span:float

    def source(self):
        x,y,r,b=self.bounds
        return np.s_[y:b,x:r]

    def slices(self,shape,rect=None):
        h,w=shape[:2]
        x,y,r,b=self.bounds
        if rect is not None:
            x0,y0,x1,y1=rect
            dx,dy=(r-x)/self.width,(b-y)/self.height
            x,y,r,b=x+x0*dx,y+y0*dy,x+x1*dx,y+y1*dy
        a=max(0,min(w-1,round(x*w/self.w)))
        t=max(0,min(h-1,round(y*h/self.h)))
        return np.s_[t:max(t+1,min(h,round(b*h/self.h))),a:max(a+1,min(w,round(r*w/self.w)))]

    def local(self,points):
        x,y,r,b=self.bounds
        return ((np.asarray(points,np.float32)*np.float32([self.w-1,self.h-1])+np.float32([.5-x,.5-y]))
                   *np.float32([self.width/(r-x),self.height/(b-y)])-.5)

    @property
    def unit(self):
        a,_,c,_=self.bounds
        return self.span*self.width/(c-a)

    def grid(self):
        a,b,c,d=self.bounds
        dx=((np.arange(self.width,dtype=np.float32)+.5)*((c-a)/self.width)+(a-.5-self.origin[0]))/self.span
        dy=((np.arange(self.height,dtype=np.float32)+.5)*((d-b)/self.height)+(b-.5-self.origin[1]))/self.span
        e,f=self.horizontal
        return (dx*e+dy[:,None]*f,dy[:,None]*e-dx*f)

    def sample(self,mat,channel=None):
        a,b,c,d=self.bounds
        sx=mat.shape[1]/self.w
        sy=mat.shape[0]/self.h
        dx=(c-a)*sx/self.width
        dy=(d-b)*sy/self.height
        m=np.float64([[dx,0.,a*sx+dx*.5-.5],[0.,dy,b*sy+dy*.5-.5]])
        f=mat if channel is None else mat[...,channel]
        return cv2.warpAffine(f,m,(self.width,self.height),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def photo(self,source):
        from .engine import linear_to_srgb
        rgb=source.rgb[self.source()]
        if rgb.shape[:2]!=(self.height,self.width):
            rgb=cv2.resize(rgb,(self.width,self.height),interpolation=cv2.INTER_AREA)
        return np.clip(linear_to_srgb(rgb),0.,1.)


def frame(source,face,*,extent=(-.75,-.85,.75,.88),limit=1220,minwidth=88):
    points=np.asarray((face or {}).get("landmarks",()),np.float32)
    if points.shape!=(478,2) or not np.isfinite(points).all():
        return
    w,h=source.width,source.height
    pts=points*np.float32([w-1,h-1])
    a,b=pts[[33,133]].mean(0),pts[[362,263]].mean(0)
    dist=float(np.linalg.norm(b-a))
    if dist<minwidth*.18:
        return
    ex=(b-a)/dist
    if ex[0]<.50:
        return
    ey=np.float32([-ex[1],ex[0]])
    xspan=pts[_OVAL]@ex
    yspan=pts[_OVAL]@ey
    span=float(np.ptp(xspan))
    if (span<minwidth or not .64*span<np.ptp(yspan)<2.1*span or
            not .18*span<dist<.76*span):
        return
    origin=(.5*(xspan.min()+xspan.max()))*ex+((a+b)*.5@ey)*ey
    l,t,r,d=extent
    hull=np.array([origin+span*(ex*i+ey*j) for i in (l,r) for j in (t,d)])
    x0,y0=map(int,np.maximum(0,np.floor(hull.min(0))))
    x1,y1=map(int,np.minimum([w,h],np.ceil(hull.max(0)+1)))
    scale=min(1.,limit/max(x1-x0,y1-y0))
    rw,rh=round((x1-x0)*scale),round((y1-y0)*scale)
    if min(rw,rh)<16:
        return
    return Frame(w,h,(x0,y0,x1,y1),rw,rh,origin,ex,span)


def segmentation_map(source):
    return segmentation._semantic(source)[0]


def avoid(frame,source,face,others,*,hands=True):
    """Mask uncertainty around other sitters, accessory edges and transparency."""
    mask=np.zeros((frame.height,frame.width),np.uint8)
    if source.alpha is not None:
        a=source.alpha[frame.source()]
        a=cv2.resize(a,(frame.width,frame.height),interpolation=cv2.INTER_AREA)
        mask[a<.999999]=255
    if others:
        xx,yy=frame.grid()
        # Keep both upper head silhouettes and an ambiguous midline.
        for other in others:
            if not other:
                continue
            neigh=np.asarray(other.get("landmarks",()),np.float32)
            if len(neigh)<468:
                mask[:]=255
                return mask
            q=frame.local(neigh)
            cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(q[_OVAL]).astype(np.int32)),255)
            xy=q[_OVAL]
            cx,cy=(xy.max(0)+xy.min(0))*.5
            fw=max(12.,float(np.ptp(xy[:,0])))
            fh=max(12.,float(np.ptp(xy[:,1])))
            iy,ix=np.ogrid[:frame.height,:frame.width]
            d=((ix.astype(np.float32)-cx)/fw)**2+((iy.astype(np.float32)-cy+.18*fh)/fh)**2
            mask[(d<.59)|(d<=(xx**2+(.77*yy)**2)*1.17)]=255
    if hands:
        from .hand_masks import detect
        try:
            for hand in detect(source):
                q=frame.local(hand)
                cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(q).astype(np.int32)),255)
        except (RuntimeError,ImportError,OSError):
            # A failed optional detector is not evidence of a clean cheek.
            mask[:]=255
    r=max(2,round(frame.unit*.014))
    return cv2.dilate(mask,np.ones((2*r+1,2*r+1),np.uint8))


def paint(rgb,sl,alpha,result_fn):
    if rgb[sl].size<3:
        return rgb
    h,w=rgb[sl].shape[:2]
    if alpha.shape!=(h,w):
        alpha=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_LINEAR)
    if not np.any(alpha>0.):
        return rgb
    out=rgb.copy()
    out[sl]+=alpha[...,None]*(result_fn(rgb[sl])-rgb[sl])
    return out
