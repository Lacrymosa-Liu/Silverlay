"""Contour-following viewer-side jaw narrowing and cheek lift.

Each band tracks the measured outline in a frame aligned to the eyes. It has
separate, bounded interior and exterior support. Dense inverse displacements
are added to the main geometry field before a single sampling pass.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .portrait_specs import pair_amounts

_CHAINS = ((162,127,234,93,132,58,172,136,150,149,176,148,152),
           (389,356,454,323,361,288,397,365,379,378,400,377,152))
# Profile weights along the photographed outline from temple to chin.
_NARROW = (0.,0.,.05,.19,.50,.84,1.,.98,.80,.56,.29,.075,0.)
_RAISE  = (0.,0.,.12,.63,.98,1.,.76,.42,.15,.04,0.,0.,0.)
_RES = 320
_EXTERIOR = .175  # fraction of measured face width outside the contour


@dataclass
class ContourBand:
    center: np.ndarray
    axes: np.ndarray
    radii: tuple[float, float]
    side: int
    width: float
    height: float
    profile: np.ndarray
    kind: str = "contour"
    transition: tuple[float, float, float, float] | None = None


def _smoothstep(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def _curve(y, samples, row, soften):
    # Duplicate positions are possible when the jaw leaves the canvas. Never
    # continue a nonzero profile infinitely past the last measured point.
    order=np.argsort(y, kind="stable")
    coords,indices=np.unique(y[order],return_index=True)
    projection=np.asarray(samples,np.float32)[order[indices]]
    values=np.interp(row,coords,projection).astype(np.float32)
    return cv2.GaussianBlur(values[:,None],(1,0),float(soften),
                            borderType=cv2.BORDER_REPLICATE).ravel()


def fields(points, axes, params, width, height):
    """Prepare smooth landmark profiles for each requested side."""
    narrow=pair_amounts(params,"v_face")
    raise_cheeks=pair_amounts(params,"facial_lift")
    if not any((*narrow,*raise_cheeks)):
        return []
    centre=(points[10]+points[152])*.5
    local=(points-centre) @ axes.T
    origin=float(local[10,1])
    span=max(1.,float(local[152,1]-origin))
    width=float(width)
    grid=np.linspace(0.,1.,_RES+1,dtype=np.float32)
    result=[]
    for i,side in enumerate((-1,1)):
        if not narrow[i] and not raise_cheeks[i]:
            continue
        chain=local[list(_CHAINS[i])]
        y=(chain[:,1]-origin)/span
        # Smooth data and pressure independently. Forehead, lips and chin tip
        # stay fixed, even when a user edits just one side.
        edge=_curve(y,chain[:,0],grid,_RES*.030)
        pressure=_curve(y,_NARROW,grid,_RES*.043)
        lift=_curve(y,_RAISE,grid,_RES*.043)
        taper=_smoothstep(grid/.19)*(1.-_smoothstep((grid-.90)/.10))
        pressure*=taper
        lift*=taper
        # Protect inner features by measuring their projected locations. A
        # strongly foreshortened side gets proportionally less displacement.
        mouth=local[(61,291)[i]]
        side_nose=local[(98,327)[i]]
        outer_eye=local[(33,263)[i]]
        mouth_y=(mouth[1]-origin)/span
        eye_y=(outer_eye[1]-origin)/span
        nose_y=(side_nose[1]-origin)/span
        # Preserve the orbital rim exactly. The old 1/32 px interpolation
        # phase had hidden a small tail of pressure above the cheekbone.
        orbital=_smoothstep((grid-eye_y-.012)/.122)
        # Narrowing acts on the lower jaw. Keep the entire region below
        # the lateral canthus available to a photographer's eyeglasses.
        pressure*=_smoothstep((grid-eye_y-.142)/.151)
        lift*=orbital
        mouth_guard=side*mouth[0]*np.exp(-.5*((grid-mouth_y)/.115)**2)
        eye_guard=side*outer_eye[0]*np.exp(-.5*((grid-eye_y)/.110)**2)
        nose_guard=side*side_nose[0]*np.exp(-.5*((grid-nose_y)/.122)**2)
        safe=np.maximum.reduce((mouth_guard,eye_guard,nose_guard))+.02*width
        room=np.maximum(side*edge-safe,0.)
        inner=np.clip(room,.092*width,.36*width)
        visible=_smoothstep((room/width-.035)/.155)
        strength=.01*narrow[i]
        squeeze=pressure*visible*(.063*width*strength)
        raise_by=lift*visible*(.038*width*raise_cheeks[i]*.01)
        # Camera-up movement on the lower contour resists a pinched, long chin.
        raise_by+=np.maximum(squeeze,0.)*.115
        profile=np.stack([edge,inner,squeeze,raise_by],axis=1).astype(np.float32)
        band=ContourBand(centre,axes,(1.10*width,.90*height),side,width,span,profile)
        flow=params.get(("jaw_flow_left","jaw_flow_right")[i],0.)
        if flow>0. and strength>0.:
            hx,hy=map(float,chain[6])
            if .20*span<hy<.415*span and .20*width<side*hx<.60*width:
                anchor=float(np.interp(float(y[6]),grid,squeeze))
                if anchor>0.:
                    band.transition=(side*hx,hy,anchor,.01*flow)
        result.append(band)
    return result


def bounds(field: ContourBand, width: int, height: int):
    """Project the complete support of the edited side into the image.

    Every interpolated row lies between the adjacent profile rows. Include
    one extra row at either end for fractional pixel centres. Tight bounds
    especially benefit high-resolution headshots and small faces in groups.
    """
    valid=np.flatnonzero(np.any(field.profile[:,2:]!=0.,axis=1))
    if not len(valid):
        return (0,0,0,0)
    rows=np.arange(max(0,valid[0]-1),min(_RES+1,valid[-1]+2))
    edge,inner,squeeze,_=field.profile[rows].T
    outer_u=np.maximum(_EXTERIOR*field.width-.61*squeeze,.49*inner)
    inner_u=np.minimum(-inner-.61*squeeze,-1.21*inner)
    u=edge[None,:]+field.side*np.stack((inner_u,outer_u))
    v=(rows/_RES-.5)*field.height
    x=field.center[0]+u*field.axes[0,0]+v*field.axes[1,0]
    y=field.center[1]+u*field.axes[0,1]+v*field.axes[1,1]
    if field.transition is not None:
        # Bound the added lateral support, including the last row below
        # the measured chin. Project corners in both axes for a tilted face.
        hx,hy,_,_=field.transition
        corners=np.float32([[-.14,0.],[-.14,.24],[.15,0.],[.15,.24]])
        corners*=np.float32([field.width,field.height])
        corners+=np.float32([hx,hy])
        corners[:,0]*=field.side
        extra=field.center+corners@field.axes
        x=np.append(x,extra[:,0])
        y=np.append(y,extra[:,1])
    return (max(0,int(np.floor(x.min()))-1),max(0,int(np.floor(y.min()))-1),
            min(width,int(np.ceil(x.max()))+2),min(height,int(np.ceil(y.max()))+2))


def displacement(field: ContourBand, u: np.ndarray, v: np.ndarray):
    """Horizontal and vertical inverse offsets in the face's own axes."""
    # One subpixel lookup table in the eye-aligned vertical direction. Use
    # linear interpolation to keep the derivative independent of raster size.
    y=(v/field.height+.5)*_RES
    index=np.clip(y,0.,_RES-.001).astype(np.int32)
    fraction=np.clip(y-index.astype(np.float32),0.,1.)
    def sample(n):
        x=field.profile[:,n]
        a=x[index]
        return a+(x[index+1]-a)*fraction
    edge=sample(0)
    inner=sample(1)
    squeeze=sample(2)
    lift=sample(3)
    # Use a wide, smooth inner taper on skin and short support beyond the
    # silhouette. The corrected contour, not the mid-face, carries the load.
    distance=field.side*(u-edge)
    at=distance+.61*squeeze
    exterior=field.width*_EXTERIOR
    support=np.where(at<0.,inner,exterior)
    pressure=1.-_smoothstep(np.abs(at)/support)
    # Cheek lift peaks inboard of the jaw, never on the background.
    lift_at=distance+.36*inner
    lift_weight=1.-_smoothstep(np.abs(lift_at)/(inner*.85))
    force=squeeze*pressure
    if field.transition is not None:
        # The measured jaw turns inward faster than the visible neck.
        # Ease the horizontal contraction along a short continuation below
        # the hinge. The chin centre, upper jaw and vertical lift stay fixed.
        hx,hy,anchor,amount=field.transition
        if v.size and v.max()>hy+.005*field.height and v.min()<hy+.24*field.height:
            dx=(field.side*u-hx)/field.width
            dy=(v-hy)/field.height
            blend=_smoothstep((dy-.005)/.070)*_smoothstep((dx+.14)/.105)
            # Explicitly end the support on both axes. This keeps a
            # 256-row strip identical to evaluating one point at a time.
            blend*=1.-_smoothstep((dy-.21)/.03)
            blend*=1.-_smoothstep((dx-.10)/.05)
            lateral=dx+(.24*field.height*dy+.61*anchor)/field.width
            taper=np.where(lateral<0.,np.float32(.245),np.float32(.15))
            target=anchor*(1.-_smoothstep((dy-.005)/.235))
            target*=1.-_smoothstep(np.abs(lateral)/taper)
            force=force+(target-force)*(blend*amount)
    du=field.side*(force-.21*lift*lift_weight)
    dv=lift*lift_weight
    return du,dv
