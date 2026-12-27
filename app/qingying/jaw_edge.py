"""Evidence for extending a jaw contraction into the visible neck edge.

Analyze the ungraded preview once. Only scalar confidence reaches the planner.
No edge pixels, source paths or contours are stored in a recipe.
"""
from __future__ import annotations

import cv2
import numpy as np


def _rise(lo, hi, value):
    t=min(1.,max(0.,(float(value)-lo)/(hi-lo)))
    return t*t*(3.-2.*t)


def _edge(rgb, points, axes, w, h, side):
    i=0 if side<0 else 1
    hinge=points[(172,397)[i]]
    upper=(points[(58,288)[i]]-hinge)@axes.T
    slope=min(.60,max(.18,side*float(upper[0])/max(.033*h,-float(upper[1]))))
    # Sample outward rows near the measured jaw angle. Require room for
    # the continuation even when the neighbouring hair fills the canvas.
    end=hinge+.19*h*axes[1]-.045*w*side*axes[0]
    extent=np.float32([rgb.shape[1]-1,rgb.shape[0]-1])
    room=min(float(np.minimum(p,extent-p).min())for p in (hinge,end))
    if room<=.012*w:
        return 0.
    y=np.linspace(-.052,.140,49,dtype=np.float32)
    x=np.linspace(-.205,.134,136,dtype=np.float32)
    uv=x[None,:,None]*axes[0]*side*w+y[:,None,None]*axes[1]*h+hinge
    strip=cv2.remap(rgb,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    strip=cv2.GaussianBlur(strip,(0,0),1.2,sigmaY=.85)
    jump=strip[:,10:]-strip[:,:-10]
    mag=np.linalg.norm(jump,axis=2)/1.732
    pred=-slope*h/w*y
    score=mag*np.exp(-.5*((x[None,5:-5]-pred[:,None])/.051)**2)
    peaks=score.argmax(axis=1)
    yy=np.arange(len(y))
    strength=mag[yy,peaks]
    contrast=float(np.percentile(strength,25))
    if contrast<=.052:
        return 0.
    # A collar meeting the jaw typically flips the sign or direction of
    # the RGB jump. A separate loose strand often breaks position coherence.
    tangent=jump[yy,peaks]/np.maximum(.001,strength[:,None]*1.732)
    orient=np.median(tangent,axis=0)
    orient/=max(.001,float(np.linalg.norm(orient)))
    cosine=float(np.quantile(tangent@orient,.15))
    if cosine<=.64:
        return 0.
    candidates=np.clip(peaks[:,None]+np.arange(-4,5)[None,:],0,score.shape[1]-1)
    mass=score[yy[:,None],candidates]
    positions=(mass*x[5:-5][candidates]).sum(axis=1)/np.maximum(1e-6,mass.sum(axis=1))
    curve=np.polyval(np.polyfit(y.astype(np.float64),positions,2),y)
    residual=float(np.percentile(abs(positions-curve),82))
    early=(curve[17]-curve[1])/.064*w/h
    tail=(curve[-3]-curve[-18])/.060*w/h
    drop=curve[13]-curve[-3]
    def drift(offset):
        c=strip[yy,np.clip(peaks+5+offset,0,len(x)-1)]
        return np.linalg.norm(np.median(c[:14],axis=0)-np.median(c[-14:],axis=0))/1.732
    # Trust a continuous edge that straightens into the neck. Where the
    # edge turns inward with the actual jaw, keep the existing V-line.
    return min(_rise(.012,.042,room/w),_rise(.052,.165,contrast),_rise(.64,.92,cosine),
               1.-_rise(.006,.017,residual),1.-_rise(.082,.150,drift(-9)),
               1.-_rise(.39,.57,drift(9)),1.-_rise(.028,.064,abs(curve[13])),
               1.-_rise(.17,.52,abs(tail)),1.-_rise(.55,.87,abs(early)),
               1.-_rise(.052,.104,abs(drop)))


def observe(rgb, face, stats):
    if (stats.get("width_proxy",0.)<100. or stats.get("yaw_proxy",1.)>=.36
            or stats.get("roll_proxy",1.)>=.38 or stats.get("cut_face")
            or stats.get("occluded_features") or not stats.get("eye_geometry_ok",True)):
        return {}
    h,w=rgb.shape[:2]
    p=np.asarray(face["landmarks"],np.float32)
    if p.shape!=(478,2) or not np.isfinite(p).all():
        return {}
    p=p*np.float32([w-1,h-1])
    axis=p[263]+p[362]-p[33]-p[133]
    axis/=max(1.,float(np.linalg.norm(axis)))
    down=np.float32([-axis[1],axis[0]])
    if down@(p[152]-p[10])<0:
        down*=-1.
    axes=np.stack([axis,down])
    fw=float((p[454]-p[234])@axis)
    fh=float((p[152]-p[10])@down)
    if fw<96. or not .77*fw<fh<1.70*fw:
        return {}
    return {"jaw_edge_left":_edge(rgb,p,axes,fw,fh,-1),
            "jaw_edge_right":_edge(rgb,p,axes,fw,fh,1)}


def recommend(stats, v_face):
    if (v_face<=12. or stats.get("hand_unavailable") or stats.get("cut_face")
            or stats.get("occluded_features") or stats.get("multiple_faces")):
        return {}
    visibility=1.-_rise(.045,.32,max(stats.get("hand_jaw",0.),stats.get("contour_contact",0.)))
    frontal=1.-_rise(.17,.36,stats.get("yaw_proxy",1.))
    gain=min(visibility,frontal)*_rise(12.,26.,v_face)
    values={}
    for side in ("left","right"):
        score=stats.get("jaw_edge_"+side,0.)*gain
        if score>.035:
            values["jaw_flow_"+side]=round(100.*_rise(.035,.64,score),1)
    return values
