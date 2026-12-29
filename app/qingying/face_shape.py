"""Independent viewer-side facial controls using existing inverse fields."""
from __future__ import annotations

from dataclasses import replace
from math import radians

import numpy as np

from .portrait_specs import EXTRA_GEOMETRY, POSE_KEYS, SIDE_PAIRS, pair_amounts

_DETAIL = tuple(k for k in EXTRA_GEOMETRY if k not in POSE_KEYS)


def mouth_support(pts, down, fw, fh):
    """Fit a smile without stretching the nose above the raised corners."""
    corners = (pts[61] + pts[291]) * .5
    lips = (pts[0] + pts[17]) * .5
    center = corners + down * (.64 * float((lips - corners) @ down))
    width = np.clip(np.linalg.norm(pts[61] - pts[291]), fw * .2, fw * .54)
    height = np.linalg.norm(pts[0] - pts[17])
    clearance = min(float((center - pts[i]) @ down) for i in (2, 98, 327))
    depth = np.clip(min(1.24 * height, clearance), fh * .069, fh * .18)
    return center, (.89 * width, depth)


def detail_fields(face, values, width: int, height: int):
    """Construct fields at the actual raster size; no shape edits by default."""
    from .geometry import _face_fields, _Field, FACE_KEYS, _OVAL
    common = {k: values.get(k, 0.) for k in FACE_KEYS}
    if not any(values.get(k, 0) for k in _DETAIL):
        return _face_fields(face, common, width, height)
    if not face:
        raise ValueError("请先定位面部，再调整五官")
    pts = np.asarray(face.get("landmarks", []), dtype=np.float32)
    if pts.shape != (478, 2) or not np.isfinite(pts).all() or np.any(pts < 0) or np.any(pts > 1):
        raise ValueError("需要 478 个人脸关键点才能调整形态")
    pts = pts * np.array([width - 1, height - 1], dtype=np.float32)
    eyes = ((pts[33] + pts[133]) * .5, (pts[362] + pts[263]) * .5)
    horiz = eyes[1] - eyes[0]
    distance = float(np.linalg.norm(horiz))
    if distance < 3:
        raise ValueError("人脸过小或关键点重叠，无法稳定调整五官")
    horiz /= distance
    down = np.array([-horiz[1], horiz[0]], np.float32)
    if (pts[152] - pts[10]) @ down < 0:
        down *= -1
    axes = np.stack([horiz, down])
    fw, fh = np.ptp(pts[list(_OVAL)] @ axes.T, axis=0)
    if min(fw, fh) < 8:
        raise ValueError("人脸过小，无法可靠调整形态")
    from .contour import fields as contour_fields
    fields = contour_fields(pts, axes, values, fw, fh)

    # Reuse exactly the old master-control calibration, including the coupled
    # face width/slimming relationship. A smooth transition across the midline
    # allows unequal settings without a hard seam through the face.
    pairs = (("face_width", "face_slim"), ("jaw_width",), ("forehead_height",),
             ("eye_size",), ("eye_spacing",), ("eye_tilt",))
    blank = dict.fromkeys(FACE_KEYS, 0.)
    for group in pairs:
        if not any(values.get(trim, 0) for key in group for trim in SIDE_PAIRS[key]):
            continue
        sides = {key: pair_amounts(values, key) for key in group}
        if all(left == right for left, right in sides.values()):
            common.update({key: pair[0] for key, pair in sides.items()})
            continue
        common.update(dict.fromkeys(group, 0.))
        for i, sign in enumerate((-1, 1)):
            amounts = {key: pair[i] for key, pair in sides.items()}
            if not any(amounts.values()):
                continue
            parts = _face_fields(face, {**blank, **amounts}, width, height)
            if group[0].startswith("eye_") or group[0] in ("jaw_width", "face_width"):
                fields.append(parts[i])
            else:
                fields.extend(replace(part, side=sign) for part in parts)
    fields.extend(_face_fields(face, common, width, height))

    def add(center, radii, kind, delta, inner=.52):
        fields.append(_Field(np.asarray(center, np.float32), axes,
                             tuple(max(float(r), 1.5) for r in radii), kind, tuple(delta), inner))

    def shift(center, radii, step):
        if np.any(step):
            add(center, radii, "translate", step, .37)

    # Curvilinear outline edits use points *on* the face avoiding whole-face
    # scale that would move eyes or nose. Positive width expands outward.
    for i, sign in enumerate((-1, 1)):
        def v(key):
            return pair_amounts(values, key)[i] / 100.

        for key, ids, rx, ry, amount in (
            ("forehead_width", (103, 332), .245, .19, .024),
            ("temple_width", (127, 356), .205, .16, .022),
            ("cheekbone_width", (93, 323), .235, .17, .022),
            ("chin_width", (176, 400), .215, .14, .018),
        ):
            value = v(key)
            if value:
                if key == "cheekbone_width":
                    inner = (33, 98) if i == 0 else (263, 327)
                    gap = min(sign * float((pts[ids[i]] - pts[j]) @ horiz) for j in inner)
                    rx = np.clip(gap / fw, .11, rx)
                    room = np.clip((gap / fw - .03) / .10, 0., 1.)
                    value *= room * room * (3 - 2 * room)
                shift(pts[ids[i]], (fw * rx, fh * ry), horiz * (sign * value * fw * amount))

        outer, inner = ((33, 133), (263, 362))[i]
        eye = eyes[i]
        ew = max(float(np.linalg.norm(pts[outer] - pts[inner])), .10 * fw)
        eye_radii = (ew * .91, ew * .68)
        if v("eye_width") or v("eye_height"):
            add(eye, eye_radii, "scale", (1 + .14 * v("eye_width"), 1 + .20 * v("eye_height")), .64)
        shift(eye, eye_radii, down * (.12 * ew * v("eye_vertical")))
        shift(pts[inner], (ew * .42, ew * .33), horiz * (-sign * ew * .064 * v("eye_inner")))
        shift(pts[outer], (ew * .43, ew * .35), horiz * (sign * ew * .075 * v("eye_outer")))
        shift(pts[(145, 374)[i]], (ew * .50, ew * .26), down * (ew * .055 * v("lower_lid")))

        # MediaPipe mesh brow centres, fallback for degenerate test/legacy meshes.
        brow = np.mean(pts[([70, 63, 105, 66, 107], [336, 296, 334, 293, 300])[i]], axis=0)
        if (eye - brow) @ down < .12 * ew or np.linalg.norm(eye - brow) > 1.25 * ew:
            brow = eye - down * (.46 * ew)
        # A short brow-to-lid interval must not turn a brow rotation into
        # a shear across the iris. Limit both extent and travel together.
        upper = (159, 386)[i]
        clearance = float((pts[upper] - brow) @ down)
        depth = np.clip(clearance, .18 * ew, .44 * ew)
        room = min(1., depth / (.32 * ew))
        brow_radii = (ew, depth)
        shift(brow, brow_radii, room * (down * (.098 * ew * v("brow_height")) +
              horiz * (sign * ew * .102 * v("brow_spacing"))))
        if v("brow_angle"):
            add(brow, brow_radii, "rotate", (-sign * radians(6) * v("brow_angle") * room, 0), .55)

    def value(key):
        return values.get(key, 0.) / 100.

    # Size and lateral position should move the nasal base as well as
    # the bridge. Anchor the centre to the observed alae, then stop the
    # support before the upper lip to keep expression controls separate.
    span = np.linalg.norm(pts[327] - pts[98])
    alae = (pts[98] + pts[327]) * .5 if .075 * fw < span < .45 * fw else pts[4]
    nose_center = pts[168] * .24 + alae * .76
    eye_gap = min((nose_center - pts[i]) @ down for i in (133, 362))
    lip_gap = (pts[0] - nose_center) @ down
    depth = np.clip(min(eye_gap, lip_gap), .090 * fh, .235 * fh)
    nose_radius = (np.clip(1.14 * span, .2 * fw, .34 * fw), depth)
    if value("nose_size"):
        scale = 1. + .105 * value("nose_size")
        add(nose_center, nose_radius, "scale", (scale, scale), .61)
    if value("nose_bridge"):
        bridge = pts[168] * .64 + pts[4] * .36
        add(bridge, (fw * .146, fh * .134), "scale", (1 + .145 * value("nose_bridge"), 1), .50)
    shift(nose_center, nose_radius, horiz * (.025 * fw * value("nose_horizontal")))

    mouth, radii = mouth_support(pts, down, fw, fh)
    mw = max(float(np.linalg.norm(pts[61] - pts[291])), fw * .20)
    mh = max(float(np.linalg.norm(pts[0] - pts[17])), fh * .052)
    if value("mouth_size"):
        scale = 1. + .15 * value("mouth_size")
        add(mouth, radii, "scale", (scale, scale), .64)
    if value("mouth_tilt"):
        add(mouth, radii, "rotate", (-radians(6) * value("mouth_tilt"), 0), .67)
    shift(mouth, radii, (horiz * (.033 * fw * value("mouth_horizontal")) +
                        down * (.024 * fh * value("mouth_vertical"))))
    shift(pts[0], (.48 * mw, .47 * mh), -down * (.109 * mh * value("upper_lip")))
    shift(pts[17], (.48 * mw, .47 * mh), down * (.109 * mh * value("lower_lip")))
    return fields
