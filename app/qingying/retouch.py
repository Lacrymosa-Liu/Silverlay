"""Local brush and sample-patch operations in source-oriented coordinates."""
from __future__ import annotations
import cv2
import numpy as np


def _stroke_roi(shape, stroke):
    h,w=shape; radius=max(1.,float(stroke["radius"])*w)
    points=np.asarray(stroke["points"],np.float32)*[max(w-1,1),max(h-1,1)]
    x0=max(0,int(np.floor(points[:,0].min()-radius*1.5)))
    y0=max(0,int(np.floor(points[:,1].min()-radius*1.5)))
    x1=min(w,int(np.ceil(points[:,0].max()+radius*1.5+1)))
    y1=min(h,int(np.ceil(points[:,1].max()+radius*1.5+1)))
    mask=np.zeros((y1-y0,x1-x0),np.uint8)
    pts=np.rint(points-[x0,y0]).astype(np.int32)
    r=max(1,round(radius*.72))
    if len(pts)>1:cv2.polylines(mask,[pts],False,255,r*2,cv2.LINE_AA)
    for pt in (pts[0],pts[-1]):cv2.circle(mask,tuple(pt),r,255,-1,cv2.LINE_AA)
    mask=cv2.GaussianBlur(mask.astype(np.float32)/255,(0,0),max(.5,radius*.2))
    return (x0,y0,x1,y1),mask*float(stroke["strength"])


def apply_retouch(rgb, state):
    spots=state.get("spots",[]); strokes=state.get("local_strokes",[])
    if not spots and not strokes:return rgb
    result=np.array(rgb,dtype=np.float32,copy=True,order="C")
    h,w=result.shape[:2]
    for spot in spots:
        radius=max(1.,float(spot["radius"])*w); strength=float(spot["strength"])
        if strength==0:continue
        tx,ty=np.asarray(spot["target"],np.float32)*[max(w-1,1),max(h-1,1)]
        sx,sy=np.asarray(spot["source"],np.float32)*[max(w-1,1),max(h-1,1)]
        x0=max(0,int(tx-radius-2));x1=min(w,int(tx+radius+3))
        y0=max(0,int(ty-radius-2));y1=min(h,int(ty+radius+3))
        yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
        dist=np.sqrt((xx-tx)**2+(yy-ty)**2)/radius
        weight=np.clip((1-dist)/.35,0,1);weight=weight*weight*(3-2*weight)*strength
        patch=cv2.remap(result,xx+float(sx-tx),yy+float(sy-ty),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        target=result[y0:y1,x0:x1]
        if spot["mode"]=="smart":
            from .healing import adapt_patch
            patch=adapt_patch(patch,target,dist,(xx-tx)/radius,(yy-ty)/radius)
        elif spot["mode"]=="heal":
            ring=(dist>.7)&(dist<1)
            if ring.sum()>3:patch=np.clip(patch+np.median(target[ring]-patch[ring],axis=0),0,1)
        target+=(patch-target)*weight[...,None]
    for stroke in strokes:
        if not stroke.get("points") or stroke["strength"]==0:continue
        (x0,y0,x1,y1),mask=_stroke_roi((h,w),stroke)
        patch=result[y0:y1,x0:x1];mode=stroke["mode"]
        if mode=="dodge":
            # Positive exposure with a highlight shoulder, never paints white.
            changed=1.-(1.-patch)**1.32
        elif mode=="burn":changed=patch**1.32
        elif mode=="saturation":
            lum=patch@np.array([.2126,.7152,.0722],np.float32)
            changed=np.clip(lum[...,None]+(patch-lum[...,None])*1.35,0,1)
        elif mode=="soften":
            lum=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
            changed=cv2.ximgproc.guidedFilter(lum,patch,max(1,round(w*.0018)),.001)
            changed=patch*.35+changed*.65
        else:raise ValueError("不支持的局部画笔类型")
        patch+=(changed-patch)*mask[...,None]
    return np.ascontiguousarray(np.clip(result,0,1),dtype=np.float32)
