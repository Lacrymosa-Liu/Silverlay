"""Map photographed landmarks to the rendered image in the editor and batch proofs."""
from __future__ import annotations
import numpy as np

from . import geometry,framing


def projector(doc,effective,state):
    """Reuse the exact preview transforms for coordinates, mask and hair guide."""
    from .geometry import apply_geometry
    from .hair_geometry import apply_hairline
    geometry_active=geometry.has_geometry(effective,state)
    hairline=state.get("hairline")
    hair_active=bool(hairline and effective.get("hairline_shift"))
    frame=state.get("frame")
    lens=effective.get("lens_distortion",0.)
    extra=geometry.geometry_extras(doc,effective,state) if geometry_active else {}
    from . import hair_pipeline
    def project(rgb,alpha=None):
        rgb,alpha=hair_pipeline.warp(doc,rgb,alpha,effective,state)
        if hair_active:rgb,alpha=apply_hairline(rgb,hairline,effective["hairline_shift"],alpha)
        if geometry_active:rgb,alpha=apply_geometry(rgb,state.get("face"),effective,state.get("liquify",[]),alpha,**extra)
        if lens:
            from . import optics
            rgb,alpha=optics.warp(doc,rgb,alpha,effective,linear=True)
        if frame:
            rgb=framing.transform(rgb,frame,linear=True)
            alpha=framing.transform(alpha,frame,linear=True)
        return rgb,alpha
    return project


def sampling_grid(w,h,project):
    xx,yy=np.meshgrid(np.linspace(0,1,w,dtype=np.float32),np.linspace(0,1,h,dtype=np.float32))
    coords=np.dstack((xx,yy,np.zeros_like(xx)))
    warped,_=project(coords)
    return warped


def visible_face(box,field=None):
    """Find the visible part of a source face on the current edited canvas.

    The display map is an inverse field. Taking its preimage respects
    quarter turns, a tilted crop, lens correction and manual warps, even
    when the original box corners have been cut off.
    """
    x,y,w,h=box
    if w<=0 or h<=0:
        return None
    if field is None:
        return max(0.,x),max(0.,y),min(x+w,1.),min(y+h,1.)
    xx,yy=field[...,0],field[...,1]
    hit=(xx>=x)&(xx<=x+w)&(yy>=y)&(yy<=y+h)
    cols=np.flatnonzero(hit.any(axis=0))
    rows=np.flatnonzero(hit.any(axis=1))
    if min(len(rows),len(cols))<3:
        return None
    a,b=field.shape[:2]
    return float(cols[0]/b),float(rows[0]/a),float((cols[-1]+1)/b),float((rows[-1]+1)/a)
