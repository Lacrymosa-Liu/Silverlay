"""Guard jaw, lip and eyelid proposals when hands are close to a face.

The hand locations are transient. Recipes retain normal editable slider
values, never a second uneditable deformation. The existing semantic
classifier is a fallback for fingertips that barely extend out of sleeves.
"""
from __future__ import annotations
import cv2
import numpy as np

_LEFT=(93,132,58,172,136,150,149,176)
_RIGHT=(323,361,288,397,365,379,378,400)
_CHAINS=((0,1,2,3,4),(0,5,6,7,8),(5,9,10,11,12),(9,13,14,15,16),(13,17,18,19,20),(17,0))
_PAIRS=tuple((a,b) for row in _CHAINS for a,b in zip(row,row[1:]))


def _rise(v,a,b):
    t=np.clip((v-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)


def _finger_support(p,span,hands,size):
    """Distance to the palm and the lengths of fingers in face-width units."""
    touched=np.zeros(len(p),np.float32)
    for hand in hands:
        nodes=np.float32(hand)*size
        if nodes.shape!=(21,2) or not np.isfinite(nodes).all():
            continue
        width=np.linalg.norm(nodes[5]-nodes[17])
        if width<max(4.,.07*span):
            continue
        hi=np.max(nodes,axis=0)
        lo=np.min(nodes,axis=0)
        if np.any(np.max(p,axis=0)<lo-.21*span) or np.any(np.min(p,axis=0)>hi+.21*span):
            continue
        r=np.clip(.14*width,.018*span,.13*span)
        near=np.full(len(p),span,dtype=np.float32)
        for a,b in _PAIRS:
            d=nodes[b]-nodes[a]
            dp=p-nodes[a]
            t=np.clip(dp@d/max(1.e-5,float(d@d)),0.,1.)
            distance=np.linalg.norm(dp-t[:,None]*d,axis=1)
            np.minimum(near,distance,out=near)
        palm=cv2.convexHull(nodes[[0,1,2,5,9,13,17]])
        for i,v in enumerate(p):
            if cv2.pointPolygonTest(palm,(float(v[0]),float(v[1])),False)>=0:
                near[i]=0.
        touched=np.maximum(touched,1.-_rise(near,.93*r,r+.115*span))
    return touched


def _sleeve(stack,pts,span,axis,ids,sign):
    # BODY_SKIN may start right below a normal jaw. Look on the inside of
    # the measured facial outline, and require support along a short arc.
    if stack is None:
        return 0.
    h,w=stack.shape[:2]
    samples=[]
    for shift in (.045,.083,.12):
        xy=np.rint(pts[list(ids)]-sign*axis*span*shift).astype(int)
        samples.append(stack[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1),2].astype(np.float32)/255.)
    adjacent=.39*samples[0]+.42*samples[1]+.19*samples[2]
    top=float(np.max(np.convolve(adjacent,[.22,.42,.36],mode="valid")))
    return float(_rise(top,.29,.65)*.86)


def measure(face,width,height,hands=(),stack=None):
    size=np.float32([width-1,height-1])
    p=np.asarray(face["landmarks"],np.float32)*size
    span=float(np.linalg.norm(p[454]-p[234]))
    if span<32.:
        return {}
    axis=p[263]+p[362]-p[33]-p[133]
    axis/=max(1.,float(np.linalg.norm(axis)))
    values=_finger_support(p,span,hands,size)
    def close(ids):
        hits=values[list(ids)]
        return float(.58*np.max(hits)+.42*np.mean(np.sort(hits)[-3:]))
    left=close(_LEFT)
    right=close(_RIGHT)
    body_left=_sleeve(stack,p,span,axis,_LEFT,-1.)
    body_right=_sleeve(stack,p,span,axis,_RIGHT,1.)
    chin=close((149,176,148,152,377,400,378))
    return dict(finger_left=left,finger_right=right,
                chin_contact=chin,inside_jaw=max(body_left,body_right),
                hand_jaw=max(left,right,.90*chin,body_left,body_right),
                hand_lips=.35*close((61,40,37,0,13,14,17,267,270,291))+
                          .65*close((37,0,13,14,17,267)),
                hand_nose=close((1,2,4,98,327,195)),
                hand_eye_left=close((33,133,159,145,158,153)),
                hand_eye_right=close((362,263,386,374,385,380)),
                hand_eyes=close((33,133,159,145,263,362,374,386)))


def inspect(doc,face):
    from .segmentation import _semantic
    from . import hand_masks
    hands=hand_masks.detect(doc)
    try:
        stack,_=_semantic(doc)
    except (RuntimeError,ImportError,OSError):
        return measure(face,doc.width,doc.height,hands)
    return measure(face,stack.shape[1],stack.shape[0],hands,stack)


def adapt(stats,values):
    """Separate a hand near the outline from one obscuring the eyes or lips."""
    stats.update(values)
    stats["contour_contact"]=max(stats.get("contour_contact",0.),values.get("hand_jaw",0.))
    if values.get("hand_lips",0.)>.76 or values.get("hand_eyes",0.)>.60:
        stats["shape_ok"]=False
    if values.get("hand_lips",0.)>.80 and values.get("hand_eyes",0.)>.66:
        stats["occluded_features"]=True
