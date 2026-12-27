"""Framing is last, before print extras. Coordinates refer to the upright source.

The normalized crop bounds live in the rotated, mirrored and levelled view.
Keeping everything else in source space lets us reframe without moving a brush.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

FULL = (0., 0., 1., 1.)


def default_frame():
    return {"turns": 0, "mirror": False, "angle": 0., "bounds": list(FULL)}


def validate_frame(value):
    from .recipe import _keys, _number
    if value is None:
        return None
    f = default_frame()
    f.update(_keys(value, set(f), "frame"))
    if type(f["turns"]) is not int or f["turns"] not in range(4) or type(f["mirror"]) is not bool:
        raise ValueError("构图旋转须为 0–3 个顺时针直角，镜像须为布尔值")
    f["angle"] = _number(f["angle"], -45., 45., "frame.angle")
    xy = f["bounds"]
    if not isinstance(xy, (list, tuple)) or len(xy) != 4:
        raise ValueError("裁剪范围应为 [左, 上, 右, 下]")
    x0,y0,x1,y1 = f["bounds"] = [_number(v, 0., 1., "frame.bounds") for v in xy]
    if min(x1-x0,y1-y0) < .00999999:
        raise ValueError("裁剪框宽高至少为图像的 1%")
    return f


def oriented_size(w,h,frame):
    return (h,w) if frame and frame["turns"] % 2 else (w,h)


def pixel_bounds(w,h,frame):
    x0,y0,x1,y1 = frame["bounds"] if frame else FULL
    x = min(w-1, round(x0*w))
    y = min(h-1, round(y0*h))
    return x,y,min(w, max(x+1,round(x1*w))),min(h,max(y+1,round(y1*h)))


def final_size(w,h,frame):
    w,h = oriented_size(w,h,frame)
    x,y,r,b = pixel_bounds(w,h,frame)
    return r-x,b-y


def cover(w,h,angle):
    # Inverse-map the rotated rectangle's corners. No reflected triangles.
    rad = math.radians(angle)
    aspect = max(w,h) / max(1,min(w,h))
    return math.cos(rad) + abs(math.sin(rad))*aspect


def transform(image, frame, *, linear=False):
    if image is None or not frame:
        return image
    if frame["turns"]:
        image = np.rot90(image, -frame["turns"])
    if frame["mirror"]:
        image = image[:,::-1]
    h,w = image.shape[:2]
    x,y,r,b = pixel_bounds(w,h,frame)
    angle = frame["angle"]
    if not angle:
        return np.ascontiguousarray(image[y:b, x:r])
    matrix = cv2.getRotationMatrix2D(((w-1)/2.,(h-1)/2.), -angle, cover(w,h,angle))
    matrix[:,2] -= (x,y)
    return cv2.warpAffine(image, matrix, (r-x,b-y),
                          flags=cv2.INTER_LINEAR if linear else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def apply(rgb, alpha, frame):
    if not frame:
        return rgb, alpha
    if alpha is None or not frame["angle"]:
        return transform(rgb,frame), transform(alpha,frame)
    # Premultiplication prevents hidden RGB in transparent borders leaking in.
    a = np.clip(transform(alpha,frame,linear=True),0,1)
    premult = transform(rgb*alpha[...,None],frame,linear=True)
    premult /= np.maximum(a[...,None],1.e-7)
    return np.clip(premult,0,1),a


def radius_factor(width,height,frame):
    """Scale a brush expressed as a fraction of source width into display width."""
    if not frame:
        return 1.
    w,h = oriented_size(width,height,frame)
    return width*cover(w,h,frame["angle"])/max(1,final_size(width,height,frame)[0])


def centered_crop(width,height,ratio):
    if not ratio:
        return list(FULL)
    rw = min(1.,ratio*height/width)
    rh = min(1.,width/(height*ratio))
    return [(1-rw)/2,(1-rh)/2,(1+rw)/2,(1+rh)/2]


def rotate_bounds(bounds, clockwise=True):
    x,y,r,b = bounds
    return [1-b,x,1-y,r] if clockwise else [y,1-r,b,1-x]


def schema():
    return {"anyOf":[{"type":"null"},{"type":"object","additionalProperties":False,
        "properties":{"turns":{"type":"integer","minimum":0,"maximum":3},
            "mirror":{"type":"boolean"},"angle":{"type":"number","minimum":-45,"maximum":45},
            "bounds":{"type":"array","minItems":4,"maxItems":4,
                      "items":{"type":"number","minimum":0,"maximum":1}}}}],
        "description":"Quarter turns clockwise, then horizontal mirror, clockwise levelling with edge fill by zoom, then normalized [left,top,right,bottom] crop. Null clears framing."}
