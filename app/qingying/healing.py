"""Select a real nearby donor and match lighting across a defect.

Only the final normalized coordinates live in the recipe. Neither preview nor
export repeats the search. Classic healing and clone spots remain compatible.
"""
from __future__ import annotations

import math
import cv2
import numpy as np


def _ring(radius,angles):
    theta=np.arange(angles,dtype=np.float32)*np.float32(2.*math.pi/angles)
    return np.column_stack([np.cos(theta),np.sin(theta)])*radius


def find_source(doc,target,radius,exclude=()):
    """Rank nearby patches by boundary match, texture and edge risk.

    Reads a sparse set of pixels on the oriented image before geometry. This
    limits latency independently of the number of pixels in the photograph.
    """
    from .engine import linear_to_srgb
    from .recipe import _point,_number
    target=_point(target,"target")
    r=_number(radius,.00001,.2,"radius")
    if min(doc.width,doc.height)<9:
        raise ValueError("照片过小，无法自动取样。")
    bounds=np.array([doc.width-1,doc.height-1],np.float32)
    xy=np.array(target,np.float32)*bounds
    R=max(2.,r*doc.width)
    if doc.alpha is not None and doc.alpha[round(float(xy[1])),round(float(xy[0]))]<.25:
        raise ValueError("透明区域没有可供修复的纹理。")
    ring=np.concatenate([_ring(t*R,32) for t in (.84,1.02,1.22,1.43)])
    inner=np.concatenate([_ring(t*R,24) for t in (.10,.30,.50,.70)])
    # The nearest intact neighbourhood wins a tie. The donor must not touch
    # the defect or wrap around an image edge.
    centers=xy+np.concatenate([_ring(t*R,n) for t,n in (
        (2.55,24),(3.05,32),(3.7,36),(4.5,46),(5.7,58),(7.2,70),(9.1,80))])
    valid=np.all((centers>=1.05*R)&(centers<=bounds-1.05*R),axis=1)
    for point in list(exclude)[-16:]:
        valid &= np.sum((centers-np.float32(point)*bounds)**2,axis=1)>=(1.32*R)**2
    if not valid.any():
        raise ValueError("未找到完整的取样区域。请缩小半径或按 Alt 手动取样。")
    centers=centers[valid]
    pts=np.vstack([xy,centers])[:,None,:]+np.vstack([ring,inner])[None,:,:]
    if max(doc.width,doc.height)>=32767:
        # Translate a long panorama's local points into a bounded ROI.
        x,y=np.maximum(0,np.floor(pts.min(axis=(0,1))-1)).astype(int)
        w,h=np.ceil(pts.max(axis=(0,1))+2).astype(int)-[x,y]
        if max(w,h)>=32767:
            raise ValueError("修复范围过大，请缩小半径。")
        source=(slice(y,y+h),slice(x,x+w))
        pts-=[x,y]
    else:
        source=(slice(None),slice(None))
    xx,yy=np.ascontiguousarray(pts[...,0]),np.ascontiguousarray(pts[...,1])
    def sample(arr):
        return cv2.remap(arr[source],xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    pixels=linear_to_srgb(sample(doc.rgb))
    n=len(ring)
    rim=pixels[:,:n]
    delta=rim[1:]-rim[:1]
    bias=np.median(delta,axis=1)
    residual=delta-bias[:,None,:]
    boundary=np.mean(np.abs(residual),axis=(1,2))
    tint=np.linalg.norm(bias,axis=1)*.20
    # Prefer genuine local pores. Avoid copying another mole, eyebrow or
    # highlight into the spot even when its surrounding ring is similar.
    luma=pixels@np.array([.2126,.7152,.0722],np.float32)
    nearby=luma[:,:n]
    core=luma[1:,n:]
    spread=np.percentile(nearby,90,axis=1)-np.percentile(nearby,10,axis=1)
    anomaly=np.percentile(np.abs(core-np.median(nearby[1:],axis=1)[:,None]),94,axis=1)
    core_tint=np.mean(pixels[1:,n:],axis=1)-np.mean(rim[1:],axis=1)
    penalty=.48*np.maximum(0.,anomaly-.70*spread[1:]-.008)
    penalty+=.30*np.linalg.norm(core_tint,axis=1)
    rough=nearby.reshape(-1,4,32)
    texture=np.median(np.abs(rough[:,1:]-rough[:,:-1]),axis=(1,2))
    penalty+=.5*np.abs(texture[1:]-texture[0])
    distance=np.linalg.norm(centers-xy,axis=1)/R
    score=1.6*boundary+tint+penalty+.0008*distance
    if doc.alpha is not None:
        alpha=sample(doc.alpha)
        score[alpha[1:].min(axis=1)<.995]=np.inf
    if not np.isfinite(score).any():
        raise ValueError("附近没有完整的不透明纹理，请手动取样。")
    return (centers[int(np.argmin(score))]/bounds).astype(float).tolist()


def automatic_spot(doc,target,radius,strength,exclude=()):
    from .recipe import _point,_number
    target=_point(target,"target")
    radius=_number(radius,.00001,.2,"radius")
    strength=_number(strength,0.,1.,"strength")
    return {"mode":"smart","target":target,"radius":radius,"strength":strength,
            "source":find_source(doc,target,radius,exclude)}


def adapt_patch(patch,target,dist,dx,dy):
    """Fit a robust RGB illumination plane to the matching outer rim."""
    stride=max(1,max(dist.shape)//144)
    sub=(slice(None,None,stride),slice(None,None,stride))
    ring=(dist[sub]>.78)&(dist[sub]<1.06)
    if not np.any(ring):
        return patch
    values=target[sub][ring]-patch[sub][ring]
    mid=np.median(values,axis=0)
    if len(values)<12:
        return np.clip(patch+mid,0.,1.)
    X=np.column_stack((np.ones(len(values)),dx[sub][ring],dy[sub][ring]))
    w=np.ones(len(values))
    for _ in range(3):
        xt=X.T*w
        reg=np.diag([.003,.023,.023])*len(values)
        coeff=np.linalg.solve(xt@X+reg,xt@values)
        diff=np.linalg.norm(values-X@coeff,axis=1)
        w=np.minimum(1.,max(.007,float(np.median(diff))*1.55)/np.maximum(diff,1.e-6))
    coeff=coeff.astype(np.float32)
    # Never extrapolate an extreme gradient across a missing boundary.
    coeff[0]=np.clip(coeff[0],mid-.05,mid+.05)
    np.clip(coeff[1:],-.15,.15,out=coeff[1:])
    for i in range(3):
        patch[...,i]+=coeff[0,i]+dx*coeff[1,i]+dy*coeff[2,i]
    return np.clip(patch,0.,1.,out=patch)
