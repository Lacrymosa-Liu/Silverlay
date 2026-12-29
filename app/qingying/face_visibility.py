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


def observe(stack, face):
    """Sample small patches in the unedited, source-aligned confidence map.

    A mesh can supply plausible points inside glasses, hair or a mask.
    Require a competing semantic class to actually win on several points.
    An uninformative map must not open a previously rejected pose.
    """
    h, w = stack.shape[:2]
    p = np.asarray(face["landmarks"], np.float32) * np.float32([w-1, h-1])
    radius = np.clip(np.linalg.norm(p[454] - p[234]) * .012, 1., 6.)
    offsets = np.float32([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]) * radius
    result = {}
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
    return result


def adapt(stats, measured):
    """Require reliable eyes, mouth and nose for a whole-face solution."""
    stats.update(measured)
    if stats.get("covered_left_eye") or stats.get("covered_right_eye"):
        stats["eye_geometry_ok"] = False
    if (any(stats.get("covered_" + zone) for zone in _SITES)
            or stats.get("hand_nose", 0.) > .38
            or stats.get("hand_lips", 0.) > .46 or stats.get("hand_eyes", 0.) > .40):
        stats["shape_ok"] = False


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
    frame = fit_face._frame(face, width, height)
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
    if not (eye_safe or nose_safe or lips_safe):
        return unavailable

    # These controls have constant scale around the observed centre. They
    # deliberately avoid the outer contour, brows, nasal bridge and eye spacing.
    pose = (1. - .42*fit_face._smooth(.30, .64, yaw)) * (1. - .15*roll)
    gain = amount * .01 * pose
    jaw, eye, nose, expression, lift = policy or (1.,)*5
    target, _ = fit_face._goal(observed, fh/fw, form, stats, gain,
                               (jaw, .56+.44*eye, .55+.45*nose, .46+.54*expression, lift))
    patch = {}
    zones = []

    def scale(i):
        return (target[i] - observed[i]) / max(.01, observed[i])

    if eye_safe:
        patch["eye_size"] = min(.082*gain, .67*scale(12)+.33*scale(13)) / .002
        zones.append("双眼")
    if nose_safe:
        patch["nose_width"] = max(-.066*gain, scale(15)) / .0012
        zones.append("鼻翼")
    if lips_safe:
        patch["lip_size"] = scale(18) / .002
        patch["mouth_width"] = scale(17) / .0015
        zones.append("唇形")

    if not amount:
        # A dedicated shape pass at zero resets only the enabled controls.
        # A full auto pass at zero preserves all previous geometry.
        return dict.fromkeys(patch, 0.), {"applied": False, "partial": True, "reason": "保留比例"}
    patch = {k: round(float(v), 1) for k, v in patch.items()}
    if not any(patch.values()):
        return unavailable
    return patch, {"applied": True, "partial": True, "reason": "仅调整可见的" + "、".join(zones),
                   "predicted_delta_pct": fit_face.predicted(face, width, height, {}, patch)}
