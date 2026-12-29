"""Conservative local portrait geometry and manual liquify, without generation.

All positions refer to the EXIF-oriented source image. Local inverse displacement
fields are accumulated, bounded, and applied with one RGB/alpha resampling pass.
The outer image border is fixed. Optional source guidance is prepared upstream.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from .portrait_specs import EXTRA_GEOMETRY, EXTRA_RANGES, POSE_KEYS, JAW_FLOW, pair_amounts


FACE_KEYS = (
    "face_width", "jaw_width", "chin_length", "eye_size", "eye_spacing",
    "eye_tilt", "nose_width", "nose_length", "mouth_width", "lip_size",
    "forehead_height", "face_slim", "face_length",
)
_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
         397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
         172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)


@dataclass
class _Field:
    center: np.ndarray
    axes: np.ndarray
    radii: tuple[float, float]
    kind: str
    values: tuple[float, float]
    inner: float = .55
    side: int = 0
    # Optional half-plane taper below a pose subject's jawline.
    head_limit: tuple[float, float, float, float] | None = None
    # Wide contour translations can still have full weight at a crop edge.
    # Reserve space for their whole slider range before the fold check.
    edge_feather: float = 0.


def _number(value: Any, low: float, high: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{label} 必须是有限数字")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{label} 必须在 {low:g} 到 {high:g} 范围内")
    return result


def _point(value: Any, label: str) -> np.ndarray:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 2:
        raise ValueError(f"{label} 必须是归一化 [x, y] 坐标")
    return np.array([_number(value[0], 0, 1, label), _number(value[1], 0, 1, label)], dtype=np.float32)


def _face_fields(face: dict | None, values: dict[str, float], width: int, height: int) -> list[_Field]:
    if not any(values.values()):
        return []
    if face is None:
        raise ValueError("请先识别人脸，再调整五官或脸型")
    try:
        points = np.asarray(face["landmarks"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("人脸关键点无效") from error
    if points.shape != (478, 2) or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise ValueError("五官调整需要 478 个有效的归一化人脸关键点")
    points = points * np.array([width - 1, height - 1], dtype=np.float32)
    left_eye = (points[33] + points[133]) * .5
    right_eye = (points[362] + points[263]) * .5
    eye_vector = right_eye - left_eye
    eye_distance = float(np.linalg.norm(eye_vector))
    if eye_distance < 3:
        raise ValueError("人脸过小或关键点重叠，无法稳定调整五官")
    horizontal = eye_vector / eye_distance
    vertical = np.array([-horizontal[1], horizontal[0]], dtype=np.float32)
    if float((points[152] - points[10]) @ vertical) < 0:
        vertical *= -1
    axes = np.stack([horizontal, vertical])
    oval_local = points[list(_OVAL)] @ axes.T
    lo = oval_local.min(axis=0)
    hi = oval_local.max(axis=0)
    face_width, face_height = map(float, hi - lo)
    if min(face_width, face_height) < 8:
        raise ValueError("人脸区域过小，无法稳定调整")
    center = ((lo + hi) * .5) @ axes
    fields: list[_Field] = []

    def add(center_at, radii, kind, field_values, inner=.55, edge_feather=0.):
        fields.append(_Field(np.asarray(center_at, dtype=np.float32), axes,
                             (max(2.0, float(radii[0])), max(2.0, float(radii[1]))),
                             kind, field_values, inner, edge_feather=edge_feather))

    if values["face_length"]:
        # Move the upper and lower ends, leaving the eyelid aperture,
        # bridge and lip thickness out of this proportional change.
        for sign, tip, neighbors in ((-1, 10, (105, 334)), (1, 152, (17,))):
            gap = min(sign * float((points[tip] - points[i]) @ vertical) for i in neighbors)
            radius = np.clip(gap, face_height * .115, face_height * .21)
            amount = min(face_height * .054, radius * .24) * values["face_length"] * .01
            add(points[tip], (face_width * .58, radius), "translate",
                tuple(vertical * (sign * amount)), .37, edge_feather=radius * .65)
    if values["face_width"] or values["face_slim"]:
        # Keep the original master range but move the sides of the head.
        # Uniform scaling would also narrow the eyes, nose and smile.
        scale = (1 + values["face_width"] * .001) * (1 - values["face_slim"] * .0008)
        amount = (float(np.clip(scale, .82, 1.12)) - 1.) * .5 * face_width
        for sign, inner in ((-1, (33, 98, 61)), (1, (263, 327, 291))):
            side = center + horizontal * (sign * .52 * face_width) + vertical * (.036 * face_height)
            gap = min(sign * float((side - points[i]) @ horizontal) for i in inner)
            radius = np.clip(gap, face_width * .13, face_width * .255)
            room = np.clip((gap / face_width - .04) / .12, 0., 1.)
            shift = horizontal * (sign * amount * room * room * (3 - 2 * room))
            add(side, (radius, face_height * .57), "translate", tuple(shift), .40, edge_feather=face_width * .15)
    if values["jaw_width"]:
        # Push each angle locally. Scaling an ellipse over the lower face
        # changes mouth and nose widths just as much as the jaw itself.
        span = abs(float((points[397] - points[172]) @ horizontal))
        amount = min(span, face_width) * values["jaw_width"] * .0005
        for sign, angle, corner in ((-1, 172, 61), (1, 397, 291)):
            # On a turned face the hidden angle can project *inside*
            # the smile or nostril. Fade only this side as room runs out.
            gap = min(sign * float((points[angle] - points[i]) @ horizontal)
                      for i in (corner, 98 if sign < 0 else 327))
            room = np.clip((gap / face_width - .04) / .10, 0., 1.)
            radius = np.clip(gap, face_width * .11, face_width * .245)
            shift = horizontal * (sign * amount * room * room * (3 - 2 * room))
            add(points[angle], (radius, face_height * .264), "translate", tuple(shift), .30)
    if values["chin_length"]:
        chin_center = points[152] - vertical * face_height * .055
        shift = vertical * face_height * .04 * values["chin_length"] / 100
        add(chin_center, (face_width * .42, face_height * .24), "translate", tuple(shift), .55)
    if values["forehead_height"]:
        forehead_center = points[10] + vertical * face_height * .07
        shift = -vertical * face_height * .035 * values["forehead_height"] / 100
        add(forehead_center, (face_width * .53, face_height * .24), "translate", tuple(shift), .55)

    for eye_center, a, b, sign in ((left_eye, 33, 133, -1), (right_eye, 362, 263, 1)):
        eye_width = max(float(np.linalg.norm(points[a] - points[b])), face_width * .10)
        eye_radii = (eye_width * .95, eye_width * .78)
        if values["eye_size"]:
            scale = 1 + values["eye_size"] * .002
            add(eye_center, eye_radii, "scale", (scale, scale), .68)
        if values["eye_spacing"]:
            shift = horizontal * sign * eye_distance * .04 * values["eye_spacing"] / 100
            add(eye_center, eye_radii, "translate", tuple(shift), .6)
        if values["eye_tilt"]:
            # Positive tilt raises the outer corner on both eyes, at most 6°.
            angle = -sign * math.radians(6) * values["eye_tilt"] / 100
            add(eye_center, eye_radii, "rotate", (angle, 0), .68)

    nose_width = float(np.linalg.norm(points[98] - points[327]))
    nose_radius = np.clip(nose_width * 1.15, face_width * .17, face_width * .34)
    if values["nose_width"]:
        # Width belongs at the two alar edges. A bridge-to-tip midpoint
        # can put both alae outside the falloff even in a frontal view.
        alae = (points[98] + points[327]) * .5
        if not .075 * face_width < nose_width < .45 * face_width:
            alae = points[4]
        lip_gap = float((points[0] - alae) @ vertical)
        radius = np.clip(lip_gap, face_height * .074, face_height * .152)
        add(alae, (nose_radius, radius), "scale", (1 + values["nose_width"] * .0012, 1), .58)
    if values["nose_length"]:
        shift = vertical * face_height * .025 * values["nose_length"] / 100
        lip_gap = (points[0] - points[4]) @ vertical
        radius = np.clip(lip_gap, face_height * .07, face_height * .16)
        add(points[4], (nose_radius, radius), "translate", tuple(shift), .45)
    if values["mouth_width"] or values["lip_size"]:
        from .face_shape import mouth_support
        mouth, radii = mouth_support(points, vertical, face_width, face_height)
        add(mouth, radii, "scale", (1 + values["mouth_width"] * .0015,
                                    1 + values["lip_size"] * .002), .65)
    return fields


def _manual_fields(liquify: list | None, width: int, height: int) -> list[_Field]:
    if liquify is None:
        return []
    if not isinstance(liquify, list) or len(liquify) > 1000:
        raise ValueError("液化记录必须是最多 1000 条的列表")
    fields: list[_Field] = []
    size = np.array([width - 1, height - 1], dtype=np.float32)
    for stroke in liquify:
        if not isinstance(stroke, dict) or set(stroke) != {"mode", "start", "end", "radius", "strength"}:
            raise ValueError("液化记录必须包含 mode/start/end/radius/strength")
        if stroke["mode"] not in {"push", "grow", "shrink"}:
            raise ValueError("液化模式必须是 push、grow 或 shrink")
        start = _point(stroke["start"], "liquify.start") * size
        end = _point(stroke["end"], "liquify.end") * size
        # Match the editor's mask/retouch brush convention: normalized to width.
        radius = _number(stroke["radius"], 0, .3, "liquify.radius") * width
        strength = _number(stroke["strength"], 0, 1, "liquify.strength")
        if radius < 1 or strength == 0:
            continue
        if stroke["mode"] == "push":
            delta = (end - start) * strength
            distance = float(np.linalg.norm(delta))
            if distance == 0:
                continue
            # Cap each push to 30% of its brush radius for controlled editing.
            delta *= min(1.0, radius * .3 / distance)
            fields.append(_Field(start + delta * .5, np.eye(2, dtype=np.float32),
                                 (radius, radius), "translate", tuple(delta), .35))
        else:
            scale = 1 + (.2 if stroke["mode"] == "grow" else -.2) * strength
            fields.append(_Field(start, np.eye(2, dtype=np.float32),
                                 (radius, radius), "scale", (scale, scale), .35))
    return fields


def _bounds(field: _Field, width: int, height: int) -> tuple[int, int, int, int]:
    # Axis-aligned bounds of an oriented ellipse, with a one-pixel margin.
    rx, ry = field.radii
    u, v = field.axes
    extent_x = math.sqrt((rx * float(u[0])) ** 2 + (ry * float(v[0])) ** 2)
    extent_y = math.sqrt((rx * float(u[1])) ** 2 + (ry * float(v[1])) ** 2)
    cx, cy = map(float, field.center)
    return (max(0, math.floor(cx - extent_x) - 1), max(0, math.floor(cy - extent_y) - 1),
            min(width, math.ceil(cx + extent_x) + 2), min(height, math.ceil(cy + extent_y) + 2))


def _max_difference(array: np.ndarray, axis: int) -> float:
    maximum = 0.0
    # Strips keep the derivative bound from allocating several full-size maps.
    for start in range(0, array.shape[0], 512):
        strip = array[start : min(start + 513, array.shape[0])]
        if strip.shape[axis] < 2:
            continue
        difference = np.diff(strip, axis=axis)
        np.abs(difference, out=difference)
        maximum = max(maximum, float(difference.max(initial=0)))
    return maximum


def _apply_geometry_legacy(rgb_display: np.ndarray, face: dict | None, params: dict,
                   liquify: list | None = None, alpha: np.ndarray | None = None, *,
                   boundary=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply bounded local deformation in display sRGB, preserving source arrays.

    The params mapping may contain unrelated renderer parameters. Face settings
    are -100..100 except face_slim (0..100). Manual brush radius is a fraction of
    image width, matching the editor's other brushes. Multiple strokes form one deterministic displacement
    field, so recipe replay does not repeatedly resample the image. Extremely
    overlapping strokes are attenuated to keep the field from folding.
    """
    rgb = np.asarray(rgb_display, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1 or not np.isfinite(rgb).all():
        raise ValueError("几何调整需要有限数值的 H×W×3 RGB 图片")
    height, width = rgb.shape[:2]
    a = None
    if alpha is not None:
        a = np.asarray(alpha, dtype=np.float32)
        if a.shape != (height, width) or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
            raise ValueError("透明通道尺寸或数值无效")
    if not isinstance(params, dict):
        raise ValueError("几何参数必须是对象")
    values = {key: _number(params.get(key, 0), 0 if key == "face_slim" else -100, 100, key) for key in FACE_KEYS}
    automatic = _face_fields(face, values, width, height)
    fields = automatic + _manual_fields(liquify, width, height)
    if not fields or min(width, height) < 3:
        return rgb.copy(), None if a is None else a.copy()
    if max(width, height) >= 32767:
        raise ValueError("当前液化处理支持单边小于 32767 像素的照片")
    rectangles = [_bounds(field, width, height) for field in fields]
    x0 = min(rect[0] for rect in rectangles)
    y0 = min(rect[1] for rect in rectangles)
    x1 = max(rect[2] for rect in rectangles)
    y1 = max(rect[3] for rect in rectangles)
    if x1 <= x0 or y1 <= y0:
        return rgb.copy(), None if a is None else a.copy()
    dx = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    dy = np.zeros_like(dx)
    edge_width = max(1.0, min(width, height) * .015)
    for index, (field, rect) in enumerate(zip(fields, rectangles)):
        if boundary is not None and automatic and index == len(automatic):
            boundary.for_face(face).constrain(dx, dy, width, height, x0, y0)
        xa, ya, xb, yb = rect
        if xb <= xa or yb <= ya:
            continue
        ys, xs = np.ogrid[ya:yb, xa:xb]
        px = xs.astype(np.float32) - field.center[0]
        py = ys.astype(np.float32) - field.center[1]
        u, v = field.axes
        local_u = px * u[0] + py * u[1]
        local_v = px * v[0] + py * v[1]
        radius = np.sqrt((local_u / field.radii[0]) ** 2 + (local_v / field.radii[1]) ** 2)
        transition = np.clip((radius - field.inner) / (1 - field.inner), 0, 1)
        weight = 1 - transition * transition * (3 - 2 * transition)
        # Exactly zero on the image border; smoothly fade nearby movement.
        margin = max(edge_width, field.edge_feather)
        edge_x = np.minimum(xs, width - 1 - xs).astype(np.float32) / margin
        edge_y = np.minimum(ys, height - 1 - ys).astype(np.float32) / margin
        edge = np.clip(np.minimum(edge_x, edge_y), 0, 1)
        weight *= edge * edge * (3 - 2 * edge)
        if field.kind == "translate":
            displacement_x = -float(field.values[0]) * weight
            displacement_y = -float(field.values[1]) * weight
        else:
            if field.kind == "scale":
                delta_u = local_u * (1 / field.values[0] - 1)
                delta_v = local_v * (1 / field.values[1] - 1)
            else:
                cosine = math.cos(field.values[0])
                sine = math.sin(field.values[0])
                delta_u = local_u * (cosine - 1) + local_v * sine
                delta_v = -local_u * sine + local_v * (cosine - 1)
            displacement_x = (delta_u * u[0] + delta_v * v[0]) * weight
            displacement_y = (delta_u * u[1] + delta_v * v[1]) * weight
        dx[ya-y0:yb-y0, xa-x0:xb-x0] += displacement_x
        dy[ya-y0:yb-y0, xa-x0:xb-x0] += displacement_y
    if boundary is not None and automatic and len(fields) == len(automatic):
        boundary.for_face(face).constrain(dx, dy, width, height, x0, y0)
    attenuation = _safety_scale(dx, dy, width, height, contour=False, automatic=bool(automatic) and not liquify)
    dx *= attenuation
    dy *= attenuation
    dx += np.arange(x0, x1, dtype=np.float32)[None, :]
    dy += np.arange(y0, y1, dtype=np.float32)[:, None]
    np.clip(dx, 0, width - 1, out=dx)
    np.clip(dy, 0, height - 1, out=dy)
    result = rgb.copy()
    output_alpha = None if a is None else a.copy()
    # With transparency, interpolate premultiplied RGB to avoid colored fringes.
    if a is None:
        warped = cv2.remap(rgb, dx, dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        warped_alpha = cv2.remap(a, dx, dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped = cv2.remap(rgb * a[..., None], dx, dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped /= np.maximum(warped_alpha[..., None], 1e-8)
        # Preserve stored RGB for unchanged fully transparent pixels as well.
        unchanged = (dx == np.arange(x0, x1, dtype=np.float32)[None, :]) & (dy == np.arange(y0, y1, dtype=np.float32)[:, None])
        warped[unchanged] = rgb[y0:y1, x0:x1][unchanged]
        output_alpha[y0:y1, x0:x1] = warped_alpha
    result[y0:y1, x0:x1] = warped
    if not np.isfinite(result).all():
        raise ValueError("几何调整产生无效像素")
    return np.ascontiguousarray(result, dtype=np.float32), output_alpha


# The historical linear sampler above remains separate from path strokes.
def _validate_liquify(liquify, protect=None):
    """One shared strict contract for direct rendering and recipe validation."""
    if liquify is None: liquify=[]
    if protect is None: protect=[]
    if not isinstance(liquify,list) or len(liquify)>500:
        raise ValueError("liquify must be a list of at most 500 strokes")
    if not isinstance(protect,list) or len(protect)>2000:
        raise ValueError("liquify_protect must be a list of at most 2000 strokes")
    def point(value,label):
        _point(value,label)
        return [_number(value[0],0,1,label),_number(value[1],0,1,label)]
    output=[]; protection=[]; count=0
    for item in liquify:
        if not isinstance(item,dict): raise ValueError("liquify stroke must be an object")
        mode=item.get("mode")
        if "start" in item or "end" in item:
            if set(item)!={"mode","start","end","radius","strength"} or mode not in ("push","grow","shrink"):
                raise ValueError("invalid legacy liquify stroke")
            start=point(item["start"],"liquify.start")
            end=point(item["end"],"liquify.end")
            count+=2
            result={"mode":mode,"start":start,"end":end}
        else:
            allowed={"mode","points","radius","strength"}
            if mode=="push_path": allowed.add("hardness")
            elif mode in ("grow","shrink"): allowed.add("duration")
            elif mode!="restore": raise ValueError("invalid liquify mode")
            if set(item)-allowed or not {"mode","points","radius","strength"}<=set(item):
                raise ValueError("invalid liquify fields")
            points=item["points"]
            minimum=2 if mode=="push_path" else 1
            if not isinstance(points,list) or not minimum<=len(points)<=5000:
                raise ValueError("liquify path needs 2..5000 points (1..5000 for restore/radial)")
            if mode in ("grow","shrink") and len(points)!=1:
                raise ValueError("radial liquify uses exactly one center")
            result={"mode":mode,"points":[point(p,"liquify.points") for p in points]}
            count+=len(points)
            if mode=="push_path":
                result["hardness"]=_number(item.get("hardness",.6),0,1,"liquify.hardness")
            if mode in ("grow","shrink"):
                result["duration"]=_number(item.get("duration",1),0,10,"liquify.duration")
        result["radius"]=_number(item.get("radius"),0,.3,"liquify.radius")
        result["strength"]=_number(item.get("strength"),0,1,"liquify.strength")
        output.append(result)
    for item in protect:
        if not isinstance(item,dict) or set(item)!={"mode","points","radius"} or item["mode"] not in ("add","erase"):
            raise ValueError("invalid liquify protection stroke")
        points=item["points"]
        if not isinstance(points,list) or not 1<=len(points)<=5000:
            raise ValueError("protection needs 1..5000 points")
        count+=len(points)
        protection.append({"mode":item["mode"],"points":[point(p,"protect.points") for p in points],
                           "radius":_number(item["radius"],0,.3,"protect.radius")})
    if count>100000: raise ValueError("liquify/protection total points exceed 100000")
    return output,protection


def _brush_patch(center,radius,hardness,width,height):
    """Normalized-image-width coordinates, analytic circular support."""
    if radius<=0:return None
    cx,cy=center
    xa=max(0,int(math.floor(cx-radius))); xb=min(width,int(math.ceil(cx+radius))+1)
    ya=max(0,int(math.floor(cy-radius))); yb=min(height,int(math.ceil(cy+radius))+1)
    if xa>=xb or ya>=yb:return None
    yy,xx=np.ogrid[ya:yb,xa:xb]
    d=np.sqrt(((xx-cx)/radius)**2+((yy-cy)/radius)**2).astype(np.float32)
    inner=min(float(hardness),.999)
    t=np.clip((d-inner)/(1-inner),0,1)
    weight=1-t*t*(3-2*t)
    if hardness>=1:weight=(d<1).astype(np.float32)
    return (slice(ya,yb),slice(xa,xb)),weight


def _path_samples(points,radius,width,height):
    """Arc-length sampling; inserting collinear points does not change dabs."""
    xy=np.asarray(points,np.float64)*[width-1,height-1]
    if len(xy)==1: return xy
    delta=np.diff(xy,axis=0);lengths=np.linalg.norm(delta,axis=1)
    keep=np.r_[True,lengths>1e-10];xy=xy[keep]
    if len(xy)==1:return xy
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    cum=np.r_[0,np.cumsum(lengths)]
    # Number of dabs depends on normalized radius/path, not preview pixels.
    steps=max(1,int(math.ceil(cum[-1]/max(radius*.20,1e-9))))
    if steps>100000:raise ValueError("liquify path sampling budget exceeded")
    at=np.linspace(0,cum[-1],steps+1)
    return np.column_stack([np.interp(at,cum,xy[:,j]) for j in (0,1)])


def _add_fields(dx,dy,fields,width,height,*,top=0):
    # Same local inverse _Field formula as legacy, but without resampling.
    edge_width=max(1.,min(width,height)*.015)
    def strips():
        # On high-resolution frames a single body field can span most of
        # the image. Limit intermediate displacement planes to one strip.
        for field in fields:
            if field.kind == "contour":
                from .contour import bounds
                xa, ya, xb, yb = bounds(field, width, height)
            else:
                xa, ya, xb, yb = _bounds(field, width, height)
            ya, yb = max(top, ya), min(top + len(dx), yb)
            if xa >= xb or ya >= yb:
                continue
            for row in range(ya, yb, 256):
                yield field, xa, row, xb, min(yb, row + 256)
    for field, xa, ya, xb, yb in strips():
        yy,xx=np.ogrid[ya:yb,xa:xb]
        px=xx.astype(np.float32)-field.center[0];py=yy.astype(np.float32)-field.center[1]
        u,v=field.axes;lu=px*u[0]+py*u[1];lv=px*v[0]+py*v[1]
        if field.kind == "contour":
            from .contour import displacement
            du, dv = displacement(field, lu, lv)
            dx[ya-top:yb-top, xa:xb] += du * u[0] + dv * v[0]
            dy[ya-top:yb-top, xa:xb] += du * u[1] + dv * v[1]
            continue
        rad=np.sqrt((lu/field.radii[0])**2+(lv/field.radii[1])**2)
        t=np.clip((rad-field.inner)/(1-field.inner),0,1);w=1-t*t*(3-2*t)
        if field.head_limit is not None:
            gx, gy, boundary, taper = field.head_limit
            d = xx.astype(np.float32) * gx + yy.astype(np.float32) * gy
            gate = np.clip((d - boundary) / taper, 0., 1.)
            w *= gate * gate * (3. - 2. * gate)
        if field.side:
            side = np.clip(.5 + field.side * lu / max(2., field.radii[0] * .175), 0, 1)
            w *= side * side * (3 - 2 * side)
        margin=max(edge_width,field.edge_feather)
        ex=np.minimum(xx,width-1-xx).astype(np.float32)/margin
        ey=np.minimum(yy,height-1-yy).astype(np.float32)/margin
        e=np.clip(np.minimum(ex,ey),0,1);w*=e*e*(3-2*e)
        if field.kind=="translate":sx=-float(field.values[0])*w;sy=-float(field.values[1])*w
        else:
            if field.kind=="scale":du=lu*(1/field.values[0]-1);dv=lv*(1/field.values[1]-1)
            else:
                c=math.cos(field.values[0]);s=math.sin(field.values[0])
                du=lu*(c-1)+lv*s;dv=-lu*s+lv*(c-1)
            sx=(du*u[0]+dv*v[0])*w;sy=(du*u[1]+dv*v[1])*w
        dx[ya-top:yb-top,xa:xb]+=sx;dy[ya-top:yb-top,xa:xb]+=sy


def _add_constrained(dx, dy, fields, room, width, height):
    """Constrain this person's fields before adding them to the composition."""
    if room is None:
        _add_fields(dx, dy, fields, width, height)
        return
    # Keep the additional planes bounded even for 80 MP portraits.
    for top in range(0, height, 256):
        u = np.zeros((min(256, height-top), width), np.float32)
        v = np.zeros_like(u)
        _add_fields(u, v, fields, width, height, top=top)
        if u.any() or v.any():
            room.constrain(u, v, width, height, top=top)
            dx[top:top+len(u)] += u
            dy[top:top+len(u)] += v


def _protection_mask(protect,width,height):
    mask=np.zeros((height,width),np.float32)
    for stroke in protect:
        radius=stroke["radius"]*width
        if radius<=0:continue
        coverage=np.zeros_like(mask)
        for center in _path_samples(stroke["points"],radius,width,height):
            item=_brush_patch(center,radius,.8,width,height)
            if item is not None:
                region,w=item;np.maximum(coverage[region],w,out=coverage[region])
        if stroke["mode"]=="add":np.maximum(mask,coverage,out=mask)
        else:mask*=1-coverage
    return mask


def _manual_displacement(liquify,width,height):
    dx=np.zeros((height,width),np.float32);dy=np.zeros_like(dx)
    for stroke in liquify:
        if "start" in stroke:
            _add_fields(dx,dy,_manual_fields([stroke],width,height),width,height)
            continue
        mode=stroke["mode"];radius=stroke["radius"]*width;strength=stroke["strength"]
        if radius<=0 or strength==0:continue
        samples=_path_samples(stroke["points"],radius,width,height)
        if mode=="push_path":
            for start,end in zip(samples[:-1],samples[1:]):
                delta=(end-start)*strength
                # Segment subdivision bounds the per-dab move.
                item=_brush_patch((start+end)*.5,radius,stroke["hardness"],width,height)
                if item is not None:
                    region,w=item;dx[region]-=float(delta[0])*w;dy[region]-=float(delta[1])*w
        elif mode=="restore":
            # Union coverage per stroke: independent of mouse event density.
            coverage=np.zeros_like(dx)
            for center in samples:
                item=_brush_patch(center,radius,.6,width,height)
                if item is not None:
                    region,w=item;np.maximum(coverage[region],w,out=coverage[region])
            factor=1-coverage*strength
            dx*=factor;dy*=factor
        else:
            center=samples[0];item=_brush_patch(center,radius,.35,width,height)
            if item is not None:
                region,w=item;ys,xs=region;yy,xx=np.ogrid[ys.start:ys.stop,xs.start:xs.stop]
                # duration is an absolute held-time, not increments per frame.
                scale=1+(.2 if mode=="grow" else -.2)*strength*min(stroke["duration"],3)
                scale=max(.4,scale)
                dx[region]+=(xx-center[0])*(1/scale-1)*w
                dy[region]+=(yy-center[1])*(1/scale-1)*w
    return dx,dy


def _finish_displacement(dx,dy,protect,width,height,*,contour=False,automatic=False):
    if protect:
        factor=1-_protection_mask(protect,width,height);dx*=factor;dy*=factor
    # Fix borders and fade movement nearby. Applied once after restore/protection.
    edge_width=max(1.,min(width,height)*.015)
    ex=np.clip(np.minimum(np.arange(width),width-1-np.arange(width))/edge_width,0,1).astype(np.float32)
    ey=np.clip(np.minimum(np.arange(height),height-1-np.arange(height))/edge_width,0,1).astype(np.float32)
    # Only the border bands have a weight below one. Avoid a full extra
    # float plane when processing high-resolution images.
    band = int(math.ceil(edge_width))
    if min(height,width) <= 2*band:
        bands = ((slice(None),slice(None)),)
    else:
        middle = slice(band,-band)
        bands = ((slice(band),slice(None)),(slice(-band,None),slice(None)),
                 (middle,slice(band)),(middle,slice(-band,None)))
    for ys,xs in bands:
        edge = np.minimum(ex[None,xs],ey[ys,None])
        edge *= edge*(3-2*edge)
        dx[ys,xs] *= edge
        dy[ys,xs] *= edge
    scale = _safety_scale(dx, dy, width, height, contour=contour, automatic=automatic)
    dx*=scale;dy*=scale
    return dx,dy


def _cell_bound(dx, dy, contour):
    """Bound each bilinear cell before taking a maximum across the image.

    Each partial varies linearly between the two parallel edges of the
    cell. Combining their local absolute maxima is conservative throughout
    that cell. Global maxima from different parts of the image need not
    occur together, e.g. at a near-vertical jaw and a horizontal rail.
    """
    def slopes(values):
        x = np.abs(np.diff(values, axis=1))
        y = np.abs(np.diff(values, axis=0))
        return np.maximum(x[1:], x[:-1]), np.maximum(y[:, 1:], y[:, :-1])

    peak = 0.
    step = max(8, min(256, 250_000 // dx.shape[1]))
    for start in range(0, len(dx)-1, step):
        rows = slice(start, start+step+1)
        xx, xy = slopes(dx[rows])
        yx, yy = slopes(dy[rows])
        if contour:
            bound = .5 * (xx + yy + np.hypot(xx-yy, xy+yx))
        else:
            bound = np.maximum(xx+xy, yy+yx)
        peak = max(peak, float(bound.max(initial=0)))
    return peak


def _safety_scale(dx, dy, width, height, *, contour, automatic=False):
    """Final global bound, shared with the historical linear sampler."""
    xx,xy = _max_difference(dx,1),_max_difference(dx,0)
    yx,yy = _max_difference(dy,1),_max_difference(dy,0)
    if contour:
        # A steeply slanted jaw mainly shears. Limit the symmetric part of
        # the displacement gradient, which bounds the distance lost along
        # every direction, without treating all shear as compression.
        # For the bilinear grid, absolute derivative bounds xx, xy, yx, yy
        # hold throughout each cell. The larger eigenvalue below bounds
        # |v' J v| for any unit v. The final map retains at least 20% of
        # each separation along its original direction, preventing folds.
        bound = .5 * (xx + yy + math.hypot(xx-yy, xy+yx))
    else:
        bound=max(xx+xy,yy+yx)
    # Keep the historical response of manual strokes. Pay for a tighter local
    # bound only when the inexpensive test would reduce a portrait edit.
    if automatic and bound > .8 and min(dx.shape) >= 2:
        bound = _cell_bound(dx, dy, contour)
    largest=max(float(np.abs(dx).max(initial=0)),float(np.abs(dy).max(initial=0)))
    return min(1.,.8/max(bound,1e-8),min(width,height)*.15/max(largest,1e-8))


def liquify_displacement(liquify,protect,width,height):
    """Return float32 inverse displacements in pixels, NOT absolute maps.

    Geometry is defined in normalized oriented-image coordinates; rasterization
    and safety attenuation have finite-resolution tolerances. No global cache or
    source pixel mutation. Restore affects manual liquify, not face sliders.
    """
    if type(width) is not int or type(height) is not int or min(width,height)<1 or max(width,height)>=32767:
        raise ValueError("invalid displacement dimensions")
    if width*height>80000000:raise ValueError("displacement exceeds 80MP budget")
    strokes,protection=_validate_liquify(liquify,protect)
    dx,dy=_manual_displacement(strokes,width,height)
    return _finish_displacement(dx,dy,protection,width,height)


ALL_FACE_KEYS = (*FACE_KEYS, *EXTRA_GEOMETRY)


def geometry_key(state: dict) -> list[dict]:
    """Only non-active people who actually change the projection."""
    result = []
    for row in state.get("people", []):
        values = {k: row["params"][k] for k in ALL_FACE_KEYS if row["params"].get(k)}
        if values:
            result.append({"face": row["face"], "params": values})
    return sorted(result, key=lambda row: row["face"]["bbox"])


def has_geometry(params: dict, state: dict) -> bool:
    return bool(state.get("liquify") or any(params.get(k) for k in ALL_FACE_KEYS) or geometry_key(state))


def geometry_extras(doc, params: dict, state: dict) -> dict:
    """Shared arguments for the rendered photo and canvas inverse coordinate map."""
    extra = {}
    if state.get("liquify_protect"):
        extra["protect"] = state["liquify_protect"]
    others = geometry_key(state)
    if others:
        extra["people"] = others
    if any(params.get(k) for k in POSE_KEYS) or any(
            row["params"].get(k) for row in others for k in POSE_KEYS):
        if state.get("people"):
            raise ValueError("身体形态仅适用于单人照，请将其归零或使用局部液化")
        from .pose import pose_for
        extra["pose"] = pose_for(doc, state.get("face"))
    if others or any(params.get(k) for k in ALL_FACE_KEYS):
        from .portrait_boundary import for_document
        boundary = for_document(doc, state)
        if boundary is not None:
            extra["boundary"] = boundary
    return extra


def _checked_values(params: dict) -> dict:
    if not isinstance(params, dict):
        raise ValueError("几何参数必须是对象")
    values = {k: _number(params.get(k, 0), 0 if k == "face_slim" else -100, 100, k) for k in FACE_KEYS}
    values.update({k: _number(params.get(k, 0), *EXTRA_RANGES[k], k) for k in EXTRA_GEOMETRY})
    # A dormant transition must not select the modern sampling path over a
    # historical face-width, eye or jaw recipe with no active V contour.
    for key,amount in zip(JAW_FLOW,pair_amounts(values,"v_face")):
        if amount<=0.:
            values[key]=0.
    return values


def apply_geometry(rgb_display, face, params, liquify=None, alpha=None, protect=None,
                   *, people=None, pose=None, boundary=None):
    """Compose everyone, manual paths and protection in one inverse resample.

    The optional source constraint does not change sampler selection. Legacy
    recipes keep their historical border taper and linear interpolation.
    """
    strokes, protection = _validate_liquify(liquify, protect)
    if people is not None and (not isinstance(people, list) or len(people) > 4):
        raise ValueError("额外人物形态记录无效")
    rows = [(face, _checked_values(params))]
    for other in people or []:
        if not isinstance(other, dict) or "face" not in other or "params" not in other:
            raise ValueError("额外人物形态字段无效")
        rows.append((other["face"], _checked_values(other["params"])))
    active = [(f, v) for f, v in rows if any(v.values())]
    if any(not f for f, _ in active):
        raise ValueError("请先识别人脸，再调整五官或脸型")
    if len(active) > 1:
        active.sort(key=lambda pair: pair[0]["bbox"])
    modern = (bool(protection) or any("points" in s for s in strokes) or len(active) > 1
              or any(v[k] for _, v in active for k in EXTRA_GEOMETRY))
    if not modern:
        single_face, single_params = active[0] if active else (face, params)
        return _apply_geometry_legacy(rgb_display, single_face, single_params, liquify, alpha,
                                      boundary=boundary)
    rgb=np.asarray(rgb_display,dtype=np.float32)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<1 or not np.isfinite(rgb).all():
        raise ValueError("invalid RGB image")
    height,width=rgb.shape[:2]
    if max(width,height)>=32767 or width*height>80000000:raise ValueError("geometry image too large")
    a=None if alpha is None else np.asarray(alpha,dtype=np.float32)
    if a is not None and (a.shape!=(height,width) or not np.isfinite(a).all() or np.any(a<0) or np.any(a>1)):
        raise ValueError("invalid alpha")
    from .face_shape import detail_fields
    if boundary is not None and protection:
        boundary = boundary.with_protection(protection)
    groups = []
    for person, values in active:
        fields = detail_fields(person, values, width, height)
        if fields:
            groups.append((fields, boundary.for_face(person) if boundary else None))
        if any(values[k] for k in POSE_KEYS):
            if len(rows) != 1:
                raise ValueError("身体形态仅适用于单人照")
            from .pose import body_fields
            fields = body_fields(pose, person, values, width, height)
            groups.append((fields, boundary.for_face(person, pose) if boundary else None))
    dx,dy=_manual_displacement(strokes,width,height)
    for fields, room in groups:
        if room is not None and not strokes and len(groups) == 1:
            _add_fields(dx, dy, fields, width, height)
            room.constrain(dx, dy, width, height)
        else:
            _add_constrained(dx, dy, fields, room, width, height)
    contour = any(f.kind == "contour" for fields, _ in groups for f in fields)
    dx,dy=_finish_displacement(dx,dy,protection,width,height,contour=contour,automatic=bool(groups) and not strokes)
    touched=(dx!=0)|(dy!=0)
    if not np.any(touched):return rgb.copy(),None if a is None else a.copy()
    xx=np.arange(width,dtype=np.float32)[None,:];yy=np.arange(height,dtype=np.float32)[:,None]
    dx += xx
    dy += yy
    mx = np.clip(dx, 0, width - 1, out=dx)
    my = np.clip(dy, 0, height - 1, out=dy)
    outa=None
    from .resample import sample
    if a is None:
        out=sample(rgb,mx,my)
    else:
        outa=sample(a,mx,my)
        out=sample(rgb*a[...,None],mx,my)
        out/=np.maximum(outa[...,None],1e-8)
        # At a transparency edge an RGB channel and alpha can have
        # different local extrema. Bound unassociated colour on recovery.
        np.clip(out,0.,1.,out=out)
        np.copyto(outa, a, where=~touched)
    np.copyto(out, rgb, where=(~touched)[...,None])
    if not np.isfinite(out).all():raise ValueError("invalid geometry output")
    return np.ascontiguousarray(out,dtype=np.float32),outa
