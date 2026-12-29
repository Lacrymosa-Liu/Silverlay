"""Keep inferred landmarks on a covering out of automatic portrait edits."""
from __future__ import annotations

import numpy as np


_SITES = {
    "left_eye": (33, 133, 159, 145, 158, 153),
    "right_eye": (362, 263, 386, 374, 385, 380),
    "nose": (1, 2, 4, 98, 327, 195),
    "lips": (61, 291, 0, 17, 13, 14),
    "chin": (149, 148, 152, 377, 378),
}


def _iris_obstruction(stack, iris, span):
    """Check room for an iris and its falloff, even with both canthi visible."""
    if len(iris) < 5:
        return False
    centre = iris[0]
    radius = float(np.median(np.linalg.norm(iris[1:]-centre, axis=1)))
    if not .015*span < radius < .085*span:
        return False
    radius *= 1.5
    x0, y0 = np.maximum(0, np.floor(centre-radius).astype(int))
    x1, y1 = np.maximum(0, np.ceil(centre+radius).astype(int)+1)
    tile = stack[y0:y1, x0:x1]
    if not tile.size:
        return False
    y, x = np.ogrid[y0:y0+tile.shape[0], x0:x0+tile.shape[1]]
    disk = (x-centre[0])**2 + (y-centre[1])**2 <= radius**2
    # Match the interior material stops used by portrait_boundary.
    blocked = tile[..., (1, 2, 4, 5)].max(axis=2) > 160
    return np.count_nonzero(blocked & disk) >= max(2., .02*disk.sum())


def observe(stack, face):
    """Sample small patches in the unedited, source-aligned confidence map.

    A mesh can supply plausible points inside glasses, hair or a mask.
    Require a competing semantic class to actually win on several points.
    An uninformative map must not open a previously rejected pose.
    """
    h, w = stack.shape[:2]
    p = np.asarray(face["landmarks"], np.float32) * np.float32([w-1, h-1])
    span = float(np.linalg.norm(p[454] - p[234]))
    radius = np.clip(span * .012, 1., 6.)
    offsets = np.float32([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]) * radius
    # Clamped jaw or temple coordinates should block the whole-face fit
    # even when only a small part of the silhouette left the photograph.
    contour = p[[152, 234, 454]]
    result = {"cut_outline": bool(np.any((contour <= 0.) | (contour >= (w-1, h-1))))}
    for zone, ids in _SITES.items():
        sites = p[list(ids)]
        if zone == "chin":
            # The contour itself can legitimately straddle the backdrop.
            sites = sites * .70 + p[17] * .30
        q = np.rint(sites[:, None, :] + offsets).astype(np.int32)
        pixels = stack[q[..., 1].clip(0, h-1), q[..., 0].clip(0, w-1)]
        scores = pixels.mean(axis=1) / 255.
        skin = scores[:, 3]
        other = scores[:, (0, 1, 2, 4, 5)].max(axis=1)
        covered = (other > .46) & (other - skin > .20)
        result["support_" + zone] = float(skin.mean())
        result["covered_" + zone] = bool(np.count_nonzero(covered) >= 3)
    for offset, side in ((468, "left_eye"), (473, "right_eye")):
        if _iris_obstruction(stack, p[offset:offset+5], span):
            result["covered_" + side] = True
    return result


def adapt(stats, measured):
    """Require reliable eyes, mouth and nose for a whole-face solution."""
    stats.update(measured)
    if stats.get("covered_left_eye") or stats.get("covered_right_eye"):
        stats["eye_geometry_ok"] = False
    if (stats.get("cut_outline") or any(stats.get("covered_" + zone) for zone in _SITES)
            or stats.get("hand_nose", 0.) > .38
            or stats.get("hand_lips", 0.) > .46 or stats.get("hand_eyes", 0.) > .40):
        stats["shape_ok"] = False


def exposed_eye(proxy, face, stats):
    """Only a strong unilateral covering can justify a one-sided proposal."""
    from . import engine, eye_makeup

    if (stats.get("hand_unavailable") or stats.get("yaw_proxy", 1.) >= .53
            or stats.get("roll_proxy", 1.) >= .42 or stats.get("occlusion_hint", 1.) >= .08):
        return ""
    for index, (side, other) in enumerate((("left", "right"), ("right", "left"))):
        if (not stats.get("covered_" + other + "_eye")
                or stats.get("support_" + other + "_eye", 1.) > .38
                or stats.get("covered_" + side + "_eye", True)
                or stats.get("support_" + side + "_eye", 0.) < .78
                or stats.get("hand_eye_" + side, 1.) > .12):
            continue
        p = np.asarray(face["landmarks"], np.float32) * np.float32([proxy.width-1, proxy.height-1])
        if p.shape != (478, 2) or not np.isfinite(p).all():
            break
        rgb = np.clip(engine.linear_to_srgb(proxy.rgb), 0., 1.)
        if eye_makeup.exposed_eye_clear(rgb, p, index):
            return side
    return ""


def _interior_fields(face, width, height, patch):
    """Keep only controls whose whole falloff fits inside this crop."""
    from . import geometry
    from .face_shape import detail_fields

    result = {}
    for key, value in patch.items():
        # Probe at nonzero strength even for a dedicated shape reset.
        fields = detail_fields(face, geometry._checked_values({key: 1.}), width, height)
        if not fields:
            continue
        for field in fields:
            x0, y0, x1, y1 = geometry._bounds(field, width, height)
            if min(x0, y0, width-x1, height-y1) < 1:
                break
        else:
            result[key] = value
    return result


def visible_fit(face, width, height, form, stats, amount, policy=None):
    """Offer strictly local controls when a whole-face fit is unsafe.

    Never infer a masked jaw or shift both eyes on evidence from one.
    Only add keys belonging to a visible region. Keep the remaining keys
    out of the patch so existing manual choices survive a partial fit.
    """
    from . import fit_face

    if form == "none" or stats.get("shape_ok"):
        return fit_face.fit(face, width, height, form, stats, amount, policy)
    unavailable = {}, {"applied": False, "reason": "可见区域不足，保留比例"}
    yaw = stats.get("yaw_proxy", 1.)
    roll = stats.get("roll_proxy", 1.)
    if (yaw >= .63 or roll >= .62 or stats.get("width_proxy", 0.) < 100
            or stats.get("occlusion_hint", 1.) >= .10
            or any(stats.get(k) for k in ("occluded_features", "cut_face", "cut_eyes", "cut_mouth"))
            or "support_nose" not in stats):
        return unavailable
    local = bool(stats.get("cut_outline"))
    if local and (yaw > .46 or roll > .38 or stats.get("hand_unavailable")):
        return unavailable
    frame = fit_face._frame(face, width, height, local=local)
    if frame is None:
        return unavailable
    p, basis, fw, fh = frame
    observed = fit_face._measure(*frame)
    y = p @ basis[1]
    if not .88 < fh/fw < 1.47:
        return unavailable
    eye_line = np.mean(y[[33, 133, 362, 263]])
    if not .065 < (y[1]-eye_line)/fh < .34:
        return unavailable

    def clear(region):
        return (stats["support_" + region] >= .62
                and not stats["covered_" + region])

    # A thin glasses rim is not reliably segmented. Keep the upper extent
    # of the alar field away from both lower lids in a high-risk frame.
    wings = (y[98]+y[327])*.5
    extent = np.clip(y[0]-wings, fh*.074, fh*.152)
    rim_clear = (wings - extent - max(y[145], y[374])) / fw
    frame_risk = stats.get("eye_frame_risk", 0.)
    eye_safe = (clear("left_eye") and clear("right_eye") and stats.get("eye_geometry_ok")
                and min(stats.get("eye_visibility_left", 0.), stats.get("eye_visibility_right", 0.)) > .43
                and stats.get("hand_eyes", 0.) < .20 and frame_risk < .40
                and .12 < observed[12] < .30 and .024 < observed[13] < .15)
    nose_safe = (clear("nose") and stats.get("hand_nose", 0.) < .20
                 and stats.get("hand_eyes", 0.) < .42 and stats.get("hand_lips", 0.) < .46
                 and (frame_risk < .45 or rim_clear > .055)
                 and .135 < observed[15] < .36 and .18 < observed[16] < .44)
    lips_safe = (clear("lips") and stats.get("hand_lips", 0.) < .22
                 and .22 < observed[17] < .57 and .042 < observed[18] < .20
                 and stats.get("smile_gap", 1.) < .27)
    side = stats.get("exposed_eye") if not eye_safe else None
    if side in ("left", "right"):
        # Calibrate to the visible eye alone. The opposite lid and corners
        # may be entirely inferred from a fringe or a hand.
        a, b, upper, lower = _SITES[side + "_eye"][:4]
        observed[12] = np.linalg.norm(p[b] - p[a]) / fw
        observed[13] = (y[lower] - y[upper]) / fw
    else:
        side = None
    if not (eye_safe or side or nose_safe or lips_safe):
        return unavailable

    # These controls have constant scale around the observed centre. They
    # deliberately avoid the outer contour, brows, nasal bridge and eye spacing.
    pose = (1. - .42*fit_face._smooth(.30, .64, yaw)) * (1. - .15*roll)
    gain = amount * .01 * pose
    jaw, eye, nose, expression, lift = policy or (1.,)*5
    target, _ = fit_face._goal(observed, fh/fw, form, stats, gain,
                               (jaw, .56+.44*eye, .55+.45*nose, .46+.54*expression, lift),
                               direction=stats.get("fit_direction", ""))
    patch = {}

    def scale(i):
        return (target[i] - observed[i]) / max(.01, observed[i])

    if eye_safe:
        patch["eye_size"] = min(.082*gain, .67*scale(12)+.33*scale(13)) / .002
    elif side:
        # Isotropic scale about the photographed centre. Never drag the
        # other eyelid, change spacing or apply a paired cosmetic treatment.
        step = .66 * (.67*scale(12) + .33*scale(13))
        patch["eye_size_" + side] = min(.048 * gain, step) / .002
    if nose_safe:
        patch["nose_width"] = max(-.066*gain, scale(15)) / .0012
    if lips_safe:
        patch["lip_size"] = scale(18) / .002
        patch["mouth_width"] = scale(17) / .0015

    if local:
        patch = _interior_fields(face, width, height, patch)
        if not patch:
            return unavailable
    if not amount:
        # A dedicated shape pass at zero resets only the enabled controls.
        # A full auto pass at zero preserves all previous geometry.
        return dict.fromkeys(patch, 0.), {"applied": False, "partial": True, "reason": "保留比例"}
    patch = {k: round(float(v), 1) for k, v in patch.items()}
    if not any(patch.values()):
        return unavailable
    prediction = fit_face.predicted(face, width, height, {}, patch, local=local)
    info = {"applied": True, "partial": True, "reason": _partial_reason(patch),
            "predicted_delta_pct": prediction}
    if side and ("eye_size_" + side) in patch and len(patch) > 1:
        # The editor can retain a prior single-eye trim after analysis.
        # Measure the remaining proposal here while we still have the mesh.
        remaining = {k: v for k, v in patch.items() if k != "eye_size_" + side}
        info["without_eye_delta_pct"] = fit_face.predicted(
            face, width, height, {}, remaining, local=local)
    return patch, info


def _partial_reason(patch):
    parts = (("eye_size", "双眼"), ("eye_size_left", "画面左眼"), ("eye_size_right", "画面右眼"),
             ("nose_width", "鼻翼"), ("lip_size", "唇形"))
    zones = [name for key, name in parts if key in patch]
    return "仅调整可见的" + "、".join(zones) if zones else "保留比例"


def keep_eye_trim(report, key):
    """Describe exactly the subset applied, including in analysis-only mode."""
    patch = {k: v for k, v in report["patch"].items() if k != key}
    fit = dict(report["fit"])
    reason = fit["reason"]
    fit["reason"] = _partial_reason(patch)
    fit["applied"] = any(patch.get(k) for k in ("nose_width", "mouth_width", "lip_size"))
    remaining = fit.pop("without_eye_delta_pct", None)
    if fit["applied"]:
        if remaining is None:
            # Older reports lack the separate projection. The retained
            # trim contributes no new eye enlargement to this proposal.
            remaining = dict(fit["predicted_delta_pct"], eyes=0., lid=0.)
            remaining.setdefault("jaw", 0.)
        fit["predicted_delta_pct"] = remaining
    else:
        fit.pop("predicted_delta_pct", None)
    warnings = [text for text in report["warnings"] if not text.startswith(reason)]
    warnings.append(fit["reason"] + "，沿用已有单眼微调")
    kept = dict(report, patch=patch, fit=fit, warnings=warnings)
    if not fit["applied"] and report.get("direction"):
        kept["direction"] = dict(report["direction"], face_preset="none")
    return kept
