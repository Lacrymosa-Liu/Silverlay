"""Bounded Catmull–Rom interpolation, with a scalar or RGB float32 source.

The portable CPU library and the NumPy path implement the same separable
operator. Unlike unbounded cubic filters, neither pass creates a local peak
outside the central pair. Inactive pixels are copied from the input exactly.
"""
from __future__ import annotations
import numpy as np


def _catmull(p,a,b,q,t):
    delta=b-a
    x=.5*(b-p)
    y=.5*(q-a)
    v=a+t*(x+t*(3.*delta-2.*x-y+t*(x+y-2.*delta)))
    return np.clip(v,np.minimum(a,b),np.maximum(a,b),out=v)


def sample(src,mx,my):
    from .pixels import warp
    if (src.ndim not in (2,3) or src.ndim==3 and src.shape[2]!=3 or
            mx.shape!=src.shape[:2] or my.shape!=mx.shape):
        raise ValueError("形变采样尺寸不符")
    fast=warp(src,mx,my)
    if fast is not None:
        return fast
    return reference(src,mx,my)


def reference(src,mx,my):
    h,w=mx.shape
    out=src.copy()
    chunk=max(2,100_000//w)
    xs=np.arange(w,dtype=np.float32)[None,:]
    for start in range(0,h,chunk):
        end=min(h,start+chunk)
        u,v=mx[start:end],my[start:end]
        ys=np.arange(start,end,dtype=np.float32)[:,None]
        i,j=np.nonzero(((u!=xs)|(v!=ys))&(u>=0)&(v>=0)&(u<=w-1)&(v<=h-1))
        if not i.size:
            continue
        xx,yy=u[i,j],v[i,j]
        a,b=xx.astype(np.int32),yy.astype(np.int32)
        tx=xx-a.astype(np.float32)
        ty=yy-b.astype(np.float32)
        if src.ndim==3:
            tx,ty=tx[:,None],ty[:,None]
        m=np.maximum(a-1,0)
        n=np.minimum(a+1,w-1)
        z=np.minimum(a+2,w-1)
        bands=[]
        for k in range(-1,3):
            r=np.clip(b+k,0,h-1)
            bands.append(_catmull(src[r,m],src[r,a],src[r,n],src[r,z],tx))
        out[start+i,j]=_catmull(*bands,ty)
    return out
