"""Shape real hair without inventing strands or moving a person's features.

Plan the effect on the source's fixed semantic proxy in units of cheek width.
The same inverse field drives RGB, scalar and coordinate-grid sampling. No
rendered pixels or references to full camera documents are kept in the cache.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from numbers import Real
import threading

import cv2
import numpy as np

from . import model_runtime
from .hairline_auto import _frame  # Shared eye/temple axes and face validation.
from .hair_specs import SHAPE

KEYS=SHAPE[1:]
_SCALE=184
_X0=248
_Y0=258
_WIDTH=497
_HEIGHT=465
_U=(np.arange(_WIDTH,dtype=np.float32)[None,:]-_X0)/_SCALE
_V=(np.arange(_HEIGHT,dtype=np.float32)[:,None]-_Y0)/_SCALE
_cache=OrderedDict()
_flows=OrderedDict()
_lock=threading.RLock()


@dataclass(frozen=True)
class _Plan:
    status: str
    message: str
    available: tuple=()
    reasons: tuple=()
    transform: np.ndarray | None=None
    weights: tuple=()
    key: tuple | None=None


def close():
    with _lock:
        _cache.clear()
        _flows.clear()


def _ramp(a,b,x):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)


def _dist(area):
    return cv2.distanceTransform(area.astype(np.uint8),cv2.DIST_L2,5)/_SCALE


def _region(face,w,h):
    frame=_frame(face,w,h)
    if frame is None:
        return None
    origin,axes,span,points=frame
    # At oblique angles the centre of the hair mass follows the skull rather
    # than the nose. Keep the temples approximately symmetric in this frame.
    shift=float(points[[234,454],0].mean())
    origin=origin+axes[0]*(shift*span)
    local=points-[shift,0.]
    matrix=axes.T*(span/_SCALE)
    offset=origin-matrix@np.array([_X0,_Y0])
    return np.column_stack((matrix,offset)),axes,span,local,shift


def _others(others,w,h,matrix):
    """Protect other sitters including the fringe and a margin beside each ear."""
    reserved=np.zeros((_HEIGHT,_WIDTH),bool)
    inverse=cv2.invertAffineTransform(matrix)
    for other in others:
        if not isinstance(other,dict):
            return
        try:
            x,y,bw,bh=map(float,other["bbox"])
        except (KeyError,TypeError,ValueError):
            return
        if not np.isfinite([x,y,bw,bh]).all() or min(bw,bh)<=0:
            return
        rect=np.array([[(x+dx*bw)*(w-1),(y+dy*bh)*(h-1)]
                       for dx,dy in ((-.25,-.59),(1.25,-.59),(1.25,1.16),(-.25,1.16))])
        polygon=np.rint(rect@inverse[:,:2].T+inverse[:,2]).astype(np.int32)
        item=np.zeros(reserved.shape,np.uint8)
        cv2.fillConvexPoly(item,polygon,1)
        reserved|=item.astype(bool)
    return reserved


def _line_guard(gray,background,distance,room):
    """Pin long, straight background edges, e.g. walls behind the subject."""
    guard=np.zeros(gray.shape,np.uint8)
    nearby=(background>.79)&(distance>.044)&(distance<.27)&(room>.03)
    if not np.any(nearby) or not hasattr(cv2,"createLineSegmentDetector"):
        return guard.astype(bool)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE).detect(
        np.rint(np.clip(gray,0.,1.)*255.).astype(np.uint8))[0]
    if lines is None:
        return guard.astype(bool)
    for x,y,a,b in lines.reshape(-1,4):
        length=np.hypot(x-a,y-b)
        if length<.23*_SCALE:
            continue
        ix=np.rint(np.linspace(x,a,19)).astype(np.int32).clip(0,gray.shape[1]-1)
        iy=np.rint(np.linspace(y,b,19)).astype(np.int32).clip(0,gray.shape[0]-1)
        if (nearby[iy,ix].sum()<3 or np.mean(background[iy,ix])<.87 or
                np.quantile(distance[iy,ix],.1)<=.04):
            continue
        # Loose strands can be detected as short lines on a plain backdrop.
        # Require a persistent contrast across the normal of the segment.
        dx,dy=np.rint(np.array([b-y,x-a])*(2.35/length)).astype(int)
        def side(sign):
            return gray[(iy+dy*sign).clip(0,gray.shape[0]-1),
                        (ix+dx*sign).clip(0,gray.shape[1]-1)]
        contrast=np.median(np.abs(side(1)-side(-1)))
        if contrast>(.055 if length>.5*_SCALE else .09):
            cv2.line(guard,(int(ix[0]),int(iy[0])),(int(ix[-1]),int(iy[-1])),1,3)
    return guard.astype(bool)


def _hair_components(hair,allowed):
    """Preserve the main locks, rejecting unconnected background detections."""
    core=np.uint8((hair>.46)&allowed)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,kernel)
    count,labels,stats,_=cv2.connectedComponentsWithStats(core,connectivity=8)
    seeds=((np.abs(_U)<.7)&(_V<.17)&(_V>-.94)&(hair>.61))
    votes=np.bincount(labels[seeds],minlength=count)
    accepted=(stats[:,cv2.CC_STAT_AREA]>.009*_SCALE**2)&(votes>.003*_SCALE**2)
    accepted[0]=False
    return accepted[labels]&allowed


def _analyse(doc,face,others,key):
    from .segmentation import _semantic
    stack,guide=_semantic(doc)
    h,w=guide.shape
    region=_region(face,w,h)
    if region is None:
        return _Plan("invalid","缺少可靠的面部定位")
    matrix,axes,span,points,shift=region
    if span<62:
        return _Plan("small","面部过小，无法确认头发外轮廓")
    if (abs(shift)>.495 or abs(points[1,0])>.655 or
            axes[0,0]<.61 or axes[1,1]<.61):
        return _Plan("pose","侧转或倾斜过大，已保留发型")
    reserve=_others(others,w,h,matrix)
    if reserve is None:
        return _Plan("overlap","无法核对相邻人物的位置，已保留发型")
    norm=matrix/np.array([[w-1],[h-1]],np.float64)
    xx=np.arange(_WIDTH,dtype=np.float32)[None,:]
    yy=np.arange(_HEIGHT,dtype=np.float32)[:,None]
    gx=xx*np.float32(matrix[0,0])+yy*np.float32(matrix[0,1])+np.float32(matrix[0,2])
    gy=xx*np.float32(matrix[1,0])+yy*np.float32(matrix[1,1])+np.float32(matrix[1,2])
    room=np.minimum(np.minimum(gx,w-1-gx),np.minimum(gy,h-1-gy))/np.float32(span)
    def small(im):
        return cv2.remap(im,gx,gy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    gray=small(guide)
    labels=small(stack).astype(np.float32)*(1./255.)
    bg,hair,body,skin,cloth,accessory=cv2.split(labels)
    valid=room>0.
    hidden=np.zeros_like(valid)
    parent=getattr(doc,"_analysis_source",None)
    owner=(parent() if parent else None) or doc
    if getattr(owner,"alpha",None) is not None:
        # The contour must not drag hidden RGB over a partially transparent
        # selection boundary. Leave such boundaries fixed for every plane.
        alpha=cv2.resize(owner.alpha,(w,h),interpolation=cv2.INTER_AREA)
        hidden=small(alpha)<.999
        valid &= ~hidden
    silhouette=_hair_components(hair,valid&~reserve)
    if not silhouette.any():
        if np.any(reserve&(hair>.6)):
            return _Plan("overlap","头发与其他人物重叠，已保留发型")
        return _Plan("hair","未找到足够清晰的头发外轮廓")
    absx=np.abs(_U)
    crown_zone=(absx<.66)&(_V<-.28)&(_V>-1.35)
    # Exclude glasses around the eyes. A hat or wide ornament above the
    # forehead is a different object and must not be reshaped as hair.
    covered=(accessory>.47)&crown_zone
    # Narrow bridal clips often have weak confidence over the crown but
    # strong detection at one temple. A translucent veil can be labelled
    # as clothing. Do not stretch either across the neighbouring hair.
    clip=(accessory>.42)&(absx>.4)&(absx<.83)&(_V<-.086)&(_V>-.52)
    band=(accessory>.081)&crown_zone&(_V<-.35)
    veil=(cloth>.235)&(absx<.54)&(_V<-.59)&(_V>-1.35)&~reserve
    distance=_dist(~silhouette)
    if ((covered.sum()>.024*_SCALE**2 and np.any(covered&(_V<-.37))) or
            (clip.sum()>.004*_SCALE**2 and band.sum()>.019*_SCALE**2) or
            np.sum(veil&(distance<.18))>.013*_SCALE**2):
        return _Plan("accessory","头顶有疑似发饰或遮挡物，已保留原样")
    faceguard=np.zeros((_HEIGHT,_WIDTH),np.uint8)
    # Include every detected landmark. On a turned head a brow, lash or
    # temple can lie slightly outside the standard 36-point oval.
    contour=np.rint(points*_SCALE+[_X0,_Y0]).astype(np.int32)
    cv2.fillConvexPoly(faceguard,cv2.convexHull(contour),1)
    protected=(faceguard>0)|(skin>.41)|(body>.48)|(cloth>.62)|(accessory>.39)|reserve|hidden
    lines=_line_guard(gray,bg,distance,room)
    internal=_dist(~protected)
    safe=_ramp(.017,.202,internal)*_ramp(.007,.174,room)
    # A bounded band outside the visible contour supplies adjacent background
    # if volume is reduced. Velocities fade to zero before the crop boundary.
    safe*=1.-_ramp(.048,.281,distance)
    safe*=1.-_ramp(1.05,1.32,absx)
    safe*=1.-_ramp(1.11,1.38,-_V)
    # An isolated hard pin at one part of the contour creates a spike next
    # to a straight wall on contraction. Constrain each *whole* region by
    # the smallest visible clearance, then taper the outside strip toward
    # the wall. At the hair boundary the regional motion stays coherent.
    line_weight=None
    if np.any(lines):
        from_line=_dist(~lines)
        safe*=_ramp(.006,1.,from_line/np.maximum(.056,from_line+distance))
        internal=np.minimum(internal,from_line)
        line_weight=lines*(1.-_ramp(.025,.240,distance))
    def limit(zone):
        if line_weight is None:
            return 1.
        return 1.-.76*float(np.max(zone*line_weight))
    crown=silhouette&(absx<.36)&(_V<-.32)
    top_columns=np.flatnonzero(crown.any(axis=0))
    top_rows=np.argmax(crown[:,top_columns],axis=0)
    height=float(np.percentile((top_rows-_Y0)/_SCALE,25)) if len(top_rows) else 0.
    # Enough individual locks must reach a free outer contour. A hand
    # resting on the head or a nearly bald crown may leave many valid
    # interior hair pixels but no actual room to change the silhouette.
    backed=silhouette[top_rows+round(.08*_SCALE),top_columns]
    free=backed&(safe[top_rows,top_columns]>.19)
    blocked=(body+skin+cloth)[np.maximum(0,top_rows-round(.06*_SCALE)),top_columns]>.42
    # The apex is centred on the observed upper silhouette, with a small
    # allowance for an off-centre part. No fixed screen-space head oval.
    peak=silhouette&(absx<.53)&(_V<height+.07)
    center=float(np.clip(np.median(np.nonzero(peak)[1]-_X0)/_SCALE,-.12,.12)) if peak.any() else 0.
    central=np.abs(_U-.62*center)
    top_region=(1.-_ramp(.07,.565,central))*(1.-_ramp(height+.060,height+.344,_V))
    uphill=_ramp(.02,.55,-_V)
    upper=(1.-_ramp(.60,.95,absx))*_ramp(.03,.28,-_V)
    left_right=np.clip(_U/.59,-1.,1.)
    # A dark fringe can be under-segmented right at the border. Reducing
    # only the edge pixels flattens a close crop on expansion and stretches
    # out a conspicuous vertical tuft on contraction. Instead, attenuate
    # the whole crown as one piece or keep it fixed when there is no room.
    top_edge=silhouette&(absx<.55)&(_V<-.315)
    clearance=float(np.quantile(gy[top_edge],.002)/span) if top_edge.any() else 0.
    space=min(1.,max(0.,clearance)/.213)
    whole_space=space*limit(upper*uphill)
    whole_x=.033*whole_space*safe*upper*left_right
    whole_y=.063*whole_space*safe*upper*uphill
    apex=.109*space*limit(top_region)*safe*top_region
    # Separate side strength follows the visible side of the head, with a
    # smaller upward component near the temples. Preserve the ears and neck.
    side_band=_ramp(-.83,-.28,_V)*(1.-_ramp(.16,.81,_V))
    lateral=_ramp(.31,.57,absx)*(1.-_ramp(.91,1.21,absx))
    horizontal=_U*np.float32(axes[0,0])+_V*np.float32(axes[1,0])
    sides=[]
    for sign in (-1.,1.):
        area=side_band*lateral*_ramp(.06,.27,sign*horizontal)*(_U*sign>0)
        sides.append(.056*limit(area)*safe*area)
    reasons={}
    if clearance<.095:
        reasons[KEYS[0]]=reasons[KEYS[1]]="发顶已裁切或距画面上沿太近，已保留原高度"
    elif blocked.sum()>.17*_SCALE:
        reasons[KEYS[0]]=reasons[KEYS[1]]="发顶被遮挡，已保留原高度"
    elif len(top_rows)<.30*_SCALE or free.sum()<.22*_SCALE or height>-.415 or height<-1.24:
        causes="中央发顶轮廓不完整，已保留原高度"
        reasons[KEYS[0]]=reasons[KEYS[1]]=causes
    elif np.any(reserve&crown_zone&(_V>height-.13)):
        reasons[KEYS[0]]=reasons[KEYS[1]]="发顶靠近另一位人物，已保留原高度"
    elif np.any(lines&(distance<.032)&(absx<.41)&(_V<height+.18)):
        reasons[KEYS[0]]=reasons[KEYS[1]]="发顶紧贴背景线条，已保留原高度"
    for label,plane in zip(KEYS[:2],(whole_y,apex)):
        if label not in reasons and np.sum((plane>.013)&silhouette)<.011*_SCALE**2:
            reasons[label]="发顶可移动空间不足"
    for label,direction,plane,side_name in zip(KEYS[2:],(-1.,1.),sides,("左","右")):
        zone=(direction*_U>.32)&(direction*_U<1.13)&(_V>-.54)&(_V<.44)
        edge=gx if direction<0 else w-1-gx
        if np.any(zone&silhouette&(edge<max(.019*span,2.))):
            reasons[label]=side_name+"侧头发已被画面裁切"
        elif np.sum((plane>.010)&silhouette&zone)<.012*_SCALE**2:
            reasons[label]=side_name+"侧头发外缘不清晰或被遮挡"
    active=tuple(k for k in KEYS if k not in reasons)
    if not active:
        return _Plan("limited",next(iter(reasons.values())),(),tuple(reasons.items()))
    planes=[]
    for array in (whole_x,whole_y,apex,*sides):
        # Remove small segmentation fluctuations, then pin all protected
        # landmarks, adjacent sitters and strong lines exactly to the source.
        smooth=cv2.GaussianBlur(array.astype(np.float32),(0,0),.022*_SCALE)
        smooth*=_ramp(.013,.055,internal)
        smooth[(np.abs(smooth)<.00001)|(room<.006)]=0.
        smooth.flags.writeable=False
        planes.append(smooth)
    message="当前人物可调整颅顶与两侧发量"
    if reasons:
        message="。".join(dict.fromkeys(reasons.values()))
    elif whole_space<.70:
        message="发顶靠近画面边界或背景线条，已限制调整幅度"
    return _Plan("ok",message,active,tuple(reasons.items()),norm,tuple(planes),key)


def _resolve(doc,face,others):
    if doc is None or face is None:
        return _Plan("no_face","请先选择人物")
    if _frame(face,doc.width,doc.height) is None:
        return _Plan("invalid","缺少可靠的面部定位")
    others=tuple(others or ())
    key=None
    token=getattr(doc,"source_hash","") or ""
    if len(token)==64:
        landmarks=np.asarray(face["landmarks"],np.float32)
        boxes=tuple(repr(item.get("bbox")) if isinstance(item,dict) else None for item in others)
        parent=getattr(doc,"_analysis_source",None)
        source=(parent() if parent else None) or doc
        key=(token,source.width,source.height,bool(source.metadata.get("preview_only")),
             hashlib.sha256(landmarks.tobytes()).digest(),boxes)
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key]
    try:
        plan=_analyse(doc,face,others,key)
    except (OSError,RuntimeError,ImportError,ValueError,cv2.error):
        return _Plan("unavailable","本地头发分割不可用，已保留发型")
    if key:
        model_runtime.register_close(close)
        with _lock:
            _cache[key]=plan
            _cache.move_to_end(key)
            while len(_cache)>5:
                _cache.popitem(last=False)
    return plan


def inspect(doc,face,others=()):
    """Inspect on a worker. Partial support is explicit for the linked sliders."""
    plan=_resolve(doc,face,others)
    return {"status":plan.status,"message":plan.message,"available":plan.available,
            "reasons":dict(plan.reasons) or ({k:plan.message for k in KEYS} if plan.status!="ok" else {})}


def _bilinear(field,x,y,*,derivatives=False):
    """Continuous two-channel interpolation for the inverse field.

    OpenCV's linear remap quantizes fractional coordinates to 1/32. At
    original resolution that can produce visible steps along fine strands.
    Use integer gathers and retain float32 weights for both dimensions.
    """
    x0,y0=np.floor(x),np.floor(y)
    tx=cv2.merge([x-x0]*2)
    ty=cv2.merge([y-y0]*2)
    x1=x0+1.
    def row(at):
        a=cv2.remap(field,x0,at,cv2.INTER_NEAREST)
        b=cv2.remap(field,x1,at,cv2.INTER_NEAREST)
        slope=b-a
        return a+slope*tx,slope
    start,dx0=row(y0)
    end,dx1=row(y0+1.)
    dy=end-start
    value=start+dy*ty
    if derivatives:
        return value,dx0+(dx1-dx0)*ty,dy
    return value


def _inverse(plan,amounts,check):
    key=(plan.key,amounts)
    if plan.key is not None:
        with _lock:
            if key in _flows:
                _flows.move_to_end(key)
                return _flows[key]
    wx,wy,top,left,right=plan.weights
    a,b,c,d=amounts
    # Negative settings compress the available hair texture. Leave more of
    # that texture intact, especially on a naturally flat, thin crown.
    if b<0:
        b*=1.-.28*b*b
    if a<0:
        a*=1.-.15*a*a
    vx=a*wx-c*left+d*right
    vy=-a*wy-b*top-(c*left+d*right)*(.36*_ramp(.01,.57,-_V))
    # Integrate the inverse of a stationary velocity. Simply adding a large
    # displacement at a thin hairline pinches texture and can fold the field.
    speed=cv2.magnitude(vx,vy)
    limit=np.where(vy>0.,np.float32(.091),np.float32(.107))
    factor=np.minimum(1.,(limit+.018*np.tanh((speed-limit)/.018))/np.maximum(speed,1.e-8))
    field=np.dstack((vx,vy))*(-_SCALE/16.)*factor[...,None]
    # Outside the nonzero velocity support the integrated displacement is
    # identically zero. Work on this smaller rectangle for slider updates.
    bounds=cv2.boundingRect(np.uint8(speed>0.))
    x,y,w,h=bounds
    if not w or not h:
        return None,bounds
    field=field[y:y+h,x:x+w].copy()
    xx=np.arange(w,dtype=np.float32)[None,:]
    yy=np.arange(h,dtype=np.float32)[:,None]
    for _ in range(4):
        check()
        field+=_bilinear(field,xx+field[...,0],yy+field[...,1])
    field.flags.writeable=False
    result=field,bounds
    if plan.key is not None:
        with _lock:
            _flows[key]=result
            _flows.move_to_end(key)
            while len(_flows)>4:
                _flows.popitem(last=False)
    return result


def _tiles(transform,motion,area,check):
    """Lift the compact displacement field into arbitrary display or export pixels."""
    field,(cx,cy,cw,ch)=motion
    if field is None:
        return
    corners=np.array([[x,y] for x in (cx-2,cx+cw+1) for y in (cy-2,cy+ch+1)])
    bounds=corners@transform[:,:2].T+transform[:,2]
    x0,y0=np.maximum(area[:2],np.floor(bounds.min(axis=0)).astype(int)-3)
    x1,y1=np.minimum(area[2:],np.ceil(bounds.max(axis=0)).astype(int)+4)
    if x1<=x0 or y1<=y0:
        return
    inverse=cv2.invertAffineTransform(transform)
    inverse[:,2]-=[cx,cy]
    a,b,c,d,e,f=inverse.astype(np.float32).ravel()
    width=int(x1-x0)
    rows=max(32,min(424,380_000//width))
    xx=np.arange(x0,x1,dtype=np.float32)[None,:]
    for y in range(y0,y1,rows):
        check()
        end=min(y+rows,y1)
        yy=np.arange(y,end,dtype=np.float32)[:,None]
        offset=_bilinear(field,a*xx+b*yy+c,d*xx+e*yy+f)
        if not np.any(offset):
            continue
        yield x0,y,x1,end,cv2.transform(offset,transform[:,:2].astype(np.float32))


def _amounts(plan,values):
    return tuple(float(values.get(k,0.))*.01 if k in plan.available else 0. for k in KEYS)


def _relative(old,new,check):
    """Map into a previously retouched frame, for live display only.

    Given inverse fields f and g, solve d(x) + f(x+d(x)) = g(x). Simply
    subtracting the two sliders rewarps the part and skin boundaries.
    Solve in the compact coordinate frame and veto uncertain inversions.
    """
    original,(x,y,w,h)=old
    if original is None:
        return new
    current,(u,v,p,q)=new
    if current is None:
        u,v,p,q=x,y,w,h
    left,top=min(x,u),min(y,v)
    width,height=max(x+w,u+p)-left,max(y+h,v+q)-top
    target=np.zeros((height,width,2),np.float32)
    if current is not None:
        target[v-top:v-top+q,u-left:u-left+p]=current
    delta=target.copy()
    delta[y-top:y-top+h,x-left:x-left+w]-=original
    xx=np.arange(width,dtype=np.float32)[None,:]+(left-x)
    yy=np.arange(height,dtype=np.float32)[:,None]+(top-y)
    for _ in range(6):
        check()
        offset,dx,dy=_bilinear(original,xx+delta[...,0],yy+delta[...,1],derivatives=True)
        residual=target-delta-offset
        if np.max(np.abs(residual))<.003:
            return delta,(left,top,width,height)
        dx[...,0]+=1.
        dy[...,1]+=1.
        det=dx[...,0]*dy[...,1]-dx[...,1]*dy[...,0]
        # A shared, clipped outer field is immaterial where both commands
        # already agree. Never use that artificial boundary for an update.
        det[np.max(np.abs(residual),axis=2)<1.e-6]=1.
        if np.min(det)<.08:
            return
        delta[...,0]+=(dy[...,1]*residual[...,0]-dy[...,0]*residual[...,1])/det
        delta[...,1]+=(dx[...,0]*residual[...,1]-dx[...,1]*residual[...,0])/det


def _line_change(doc,face,before,after,check):
    """Compose the measured hairline with any existing, unchanged hair volume.

    The render pipeline samples the source at H(V(x)), where V is the
    inverse crown/side map and H is the inverse hairline map. Evaluate that
    same composition on a compact eye-aligned grid around the forehead.
    """
    from . import hairline_auto as line
    profile=line._plan(doc,face,()).profile
    frame=_frame(face,doc.width,doc.height)
    if profile is None or frame is None:
        return None,None
    origin,axes,span,_=frame
    grid_origin=np.array([line._X0,line._Y0])
    ideal=(grid_origin,np.eye(2),line._UNITS,None)
    a,b,c,d=line._bounds(profile,ideal)
    basis=axes.T*(span/line._UNITS)
    transform=np.column_stack((basis,origin-basis@grid_origin))
    volume=None
    if any(before.get(k) for k in KEYS):
        check()
        plan=_resolve(doc,face,())
        amounts=_amounts(plan,before)
        if any(amounts):
            field,(u,v,_,_)=_inverse(plan,amounts,check)
            if field is None:
                return None,None
            # Include the maximum possible volume travel outside the
            # hairline strip, even on a source with a slight roll.
            pad=round(.14*line._UNITS)+4
            a,b,c,d=a-pad,b-pad,c+pad,d+pad
            world=plan.transform*np.float64([[doc.width-1],[doc.height-1]])
            inv=cv2.invertAffineTransform(world)
            to_volume=inv@np.vstack((transform,[0.,0.,1.]))
            to_volume[:,2]-=[u,v]
            sx,sy,ox,tx,ty,oy=to_volume.astype(np.float32).ravel()
            xx=np.arange(a,c,dtype=np.float32)[None,:]
            yy=np.arange(b,d,dtype=np.float32)[:,None]
            offset=_bilinear(field,sx*xx+sy*yy+ox,tx*xx+ty*yy+oy)
            volume=cv2.transform(offset,np.float32(np.linalg.solve(basis,world[:,:2])))
            xx=xx-a+volume[...,0]
            yy=yy-b+volume[...,1]
    def motion(values):
        check()
        value=values.get("hairline_auto",0.)
        if not value and volume is None:
            return None,(0,0,0,0)
        shifts=np.zeros((d-b,c-a,2),np.float32)
        shifts[...,1]=line._distance(ideal,profile,float(value),(a,b,c,d))
        if volume is not None:
            shifts=volume+_bilinear(shifts,xx,yy)
        return shifts,(a,b,c-a,d-b)
    return transform,_relative(motion(before),motion(after),check)


def _volume_change(doc,face,before,after,check):
    plan=_resolve(doc,face,())
    if not plan.available:
        return None,None
    check()
    def motion(values):
        amounts=_amounts(plan,values)
        return _inverse(plan,amounts,check) if any(amounts) else (None,(0,0,0,0))
    target=_relative(motion(before),motion(after),check)
    return plan.transform*np.float64([[doc.width-1],[doc.height-1]]),target


def feedback(doc,source,area,face,before,after,check):
    """Sample the immutable visible RGB888 frame, never a previous feedback patch."""
    if max(source.shape[:2])>=32767:
        return
    if before.get("hairline_auto",0.)!=after.get("hairline_auto",0.):
        if any(before.get(k,0.)!=after.get(k,0.) for k in KEYS):
            return
        transform,target=_line_change(doc,face,before,after,check)
    else:
        transform,target=_volume_change(doc,face,before,after,check)
    if target is None:
        return
    x,y,r,b=area
    output=source[y:b,x:r].copy()
    for x0,y0,x1,y1,offset in _tiles(transform,target,area,check):
        offset[...,0]+=np.arange(x0,x1,dtype=np.float32)
        offset[...,1]+=np.arange(y0,y1,dtype=np.float32)[:,None]
        check()
        output[y0-y:y1-y,x0-x:x1-x]=cv2.remap(source,offset,None,cv2.INTER_CUBIC,
                                             borderMode=cv2.BORDER_REPLICATE)
    return output


def apply(doc,rgb,face,values,others=(),checkpoint=None):
    """Apply in float32 to a display image, a scalar plane or a projection grid."""
    source=np.asarray(rgb,dtype=np.float32)
    if source.ndim not in (2,3) or (source.ndim==3 and source.shape[2]!=3):
        raise ValueError("颅顶与发量需要 RGB 或单通道图像")
    strengths=tuple(values.get(key,0.) for key in KEYS)
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Real) or not -100.<=v<=100.
           for v in strengths):
        raise ValueError("颅顶与发量参数应在 -100 到 100 之间")
    if not any(strengths) or doc is None or face is None or min(source.shape[:2])<3:
        return source
    check=checkpoint if checkpoint is not None else lambda:None
    check()
    plan=_resolve(doc,face,others)
    check()
    amounts=_amounts(plan,values)
    if not any(amounts):
        return source
    from .resample import sample
    destination=None
    h,w=source.shape[:2]
    transform=plan.transform*np.float64([[w-1],[h-1]])
    motion=_inverse(plan,amounts,check)
    for x0,y,x1,end,offsets in _tiles(transform,motion,(0,0,w,h),check):
        width=int(x1-x0)
        tx=np.arange(width,dtype=np.float32)
        vertical=offsets[...,1]
        up=max(0,y+int(np.floor(vertical.min()))-3)
        down=min(h,end+int(np.ceil(vertical.max()))+3)
        src=np.ascontiguousarray(source[up:down,x0:x1])
        ys=np.arange(down-up,dtype=np.float32)[:,None]
        mx=np.broadcast_to(tx,src.shape[:2]).copy()
        my=np.broadcast_to(ys,src.shape[:2]).copy()
        active=slice(y-up,end-up)
        mx[active]+=offsets[...,0]
        my[active]+=vertical
        np.clip(mx,0.,width-1,out=mx)
        np.clip(my,0.,down-up-1,out=my)
        check()
        warped=sample(src,mx,my)
        if destination is None:
            destination=source.copy()
        destination[y:end,x0:x1]=warped[active]
    check()
    return destination if destination is not None else source
