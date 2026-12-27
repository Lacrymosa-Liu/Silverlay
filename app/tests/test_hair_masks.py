import numpy as np

from qingying.hair import _stroke_coverage, apply_hair_cleanup
from qingying.hair_candidates import propose_strokes
from qingying.hair_masks import face_protect_mask
from qingying.portrait import _LEFT_BROW, _LEFT_EYE, _LIPS, _LOWER_NOSE, _OVAL, _RIGHT_BROW, _RIGHT_EYE


def _ellipse(indices, cx, cy, rx, ry):
    t = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
    return np.column_stack((cx + rx * np.cos(t), cy + ry * np.sin(t)))


def _face(cx=.5, cy=.5, size=.3, seed=0):
    """Synthetic but plausible landmark layout (size = face width, normalised)."""
    k = size / .3
    pts = np.full((478, 2), (cx, cy), np.float32)
    pts += np.random.default_rng(seed).normal(0, .01 * k, pts.shape)
    pts[_OVAL] = _ellipse(_OVAL, cx, cy, size / 2, size / 2)
    pts[_LEFT_EYE] = _ellipse(_LEFT_EYE, cx - .08 * k, cy - .05 * k, .04 * k, .015 * k)
    pts[_RIGHT_EYE] = _ellipse(_RIGHT_EYE, cx + .08 * k, cy - .05 * k, .04 * k, .015 * k)
    pts[_LEFT_BROW] = _ellipse(_LEFT_BROW, cx - .08 * k, cy - .09 * k, .045 * k, .008 * k)
    pts[_RIGHT_BROW] = _ellipse(_RIGHT_BROW, cx + .08 * k, cy - .09 * k, .045 * k, .008 * k)
    pts[_LIPS] = _ellipse(_LIPS, cx, cy + .08 * k, .05 * k, .015 * k)
    pts[_LOWER_NOSE] = _ellipse(_LOWER_NOSE, cx, cy + .03 * k, .02 * k, .008 * k)
    return {"landmarks": pts.tolist()}


# --- face protection: explicit status, fail closed ---------------------------

def test_missing_or_broken_faces_are_never_reported_safe():
    assert face_protect_mask((100, 100), None) == (None, "no_face")
    assert face_protect_mask((100, 100), []) == (None, "no_face")
    assert face_protect_mask((100, 100), {"landmarks": [[.5, .5]] * 10}) == (None, "invalid")
    assert face_protect_mask((100, 100), {"landmarks": "x"}) == (None, "invalid")
    assert face_protect_mask((100, 100), 5) == (None, "invalid")
    off = _face(); off["landmarks"] = (np.asarray(off["landmarks"]) + 3).tolist()  # out of frame
    assert face_protect_mask((400, 400), off) == (None, "invalid")
    tiny = {"landmarks": (np.full((478, 2), .5) + np.random.default_rng(1).normal(0, 1e-4, (478, 2))).tolist()}
    assert face_protect_mask((400, 400), tiny) == (None, "invalid")  # degenerate geometry


def test_eye_and_lash_band_are_protected():
    mask, status = face_protect_mask((400, 400), _face())
    assert status == "ok" and mask.dtype == np.uint8 and mask.shape == (400, 400)
    row, col = round(.45 * 399), round(.42 * 399)
    assert mask[row, col] == 255
    assert mask[row - 7, col] == 255  # just above the lid line: lashes
    assert mask[5, 5] == 0


def test_every_face_is_protected_and_bad_ones_are_reported():
    a, b = _face(.25, .5, .2, 1), _face(.75, .5, .2, 2)
    mask, status = face_protect_mask((800, 1600), [a, b])
    assert status == "ok"
    k = .2 / .3
    for cx in (.25, .75):
        for ex in (cx - .08 * k, cx + .08 * k):
            assert mask[round((.5 - .05 * k) * 799), round(ex * 1599)] == 255
    mask, status = face_protect_mask((800, 1600), [a, {"landmarks": []}])
    assert status == "partial" and mask is not None


# --- candidates: the real written + sampled footprint must avoid protection --

def _candidate_footprints_clear(shape, candidates, protected):
    for c in candidates:
        stroke = c["stroke"]
        (x0, y0, x1, y1), coverage, search = _stroke_coverage(
            shape, np.asarray(stroke["points"], np.float32), stroke["radius"])
        band = int(np.ceil(search)) + 1
        ys, xs = np.nonzero(coverage > 0)
        for y, x in zip(ys + y0, xs + x0):
            if protected[max(0, y - band):y + band + 1, max(0, x - band):x + band + 1].any():
                return False
    return True


def test_strand_far_from_protection_is_offered_and_near_one_is_not():
    rgb = np.full((200, 200, 3), .8, np.float32)
    rgb[60, 30:110] = .05   # far strand
    rgb[140, 30:110] = .05  # strand whose donor band would reach protection
    protected = np.zeros((200, 200), np.uint8)
    protected[143:150, 60:80] = 255
    candidates = propose_strokes(rgb, (0, 0, 200, 200), None, protected)
    rows = sorted(round(np.mean([p[1] for p in c["stroke"]["points"]]) * 199) for c in candidates)
    assert rows == [60]
    assert _candidate_footprints_clear((200, 200), candidates, protected)


def test_collapsed_features_inside_a_good_outline_are_rejected():
    face = _face()
    pts = np.asarray(face["landmarks"])
    for part in (_LEFT_EYE, _RIGHT_EYE, _LEFT_BROW, _RIGHT_BROW, _LIPS, _LOWER_NOSE):
        pts[part] = (.5, .5)
    assert face_protect_mask((400, 400), {"landmarks": pts.tolist()}) == (None, "invalid")


def test_render_protects_eyes_from_hand_drawn_strokes_and_never_samples_them():
    rgb = np.full((120, 120, 3), .7, np.float32)
    rgb[40:80, 60] = .1
    protected = np.zeros((120, 120), np.uint8)
    protected[55:65, 55:66] = 255
    stroke = {"points": [[60 / 119, 40 / 119], [60 / 119, 79 / 119]], "radius": 2 / 120, "strength": 1.}
    out = apply_hair_cleanup(rgb, {"hair_cleanup": [stroke]}, None, protected)
    assert np.array_equal(out[protected > 0], rgb[protected > 0])
    assert np.abs(out - rgb).max() > .1  # the rest of the strand was still removed
    recoloured = rgb.copy(); recoloured[protected > 0] = (1, 0, 0)
    out2 = apply_hair_cleanup(recoloured, {"hair_cleanup": [stroke]}, None, protected)
    edited = (np.abs(out - rgb).max(-1) > 0) & (protected == 0)
    assert np.array_equal(out[edited], out2[edited])  # protected pixels are not donors


def test_nothing_outside_the_selection_box_is_written():
    rng = np.random.default_rng(90042)
    rgb = np.full((32, 40000, 3), .8, np.float32)
    rgb[10, 20:180] = .05
    rgb += rng.standard_normal(rgb.shape).astype(np.float32) * .004
    rgb = np.clip(rgb, 0, 1)
    # Dot's probe box: the strand's donor band would reach above y=8, so it is refused.
    assert propose_strokes(rgb, (0, 8, 200, 30), None, None) == []
    box = (0, 0, 210, 32)  # roomy box: offered, and still nothing changes outside it
    candidates = propose_strokes(rgb, box, None, None)
    assert len(candidates) == 1
    out = apply_hair_cleanup(rgb, {"hair_cleanup": [c["stroke"] for c in candidates]}, None)
    inside = np.zeros(rgb.shape[:2], bool); inside[box[1]:box[3], box[0]:box[2]] = True
    assert np.array_equal(out[~inside], rgb[~inside])
    assert np.abs(out - rgb).max() > .1


def test_wide_image_clip_floor_cannot_write_into_protection():
    # Dot's probe: on a 40000 px wide image the .0001 radius floor is 4 px, wider
    # than the measured strand, so a centre-line check alone let writes through.
    h, w = 30, 40000
    rgb = np.full((h, w, 3), .8, np.float32)
    rgb[15, 1000:1060] = .05
    protected = np.zeros((h, w), np.uint8)
    protected[19:22, 1000:1060] = 255  # 4-6 px below the strand
    unguarded = propose_strokes(rgb, (960, 0, 1100, 30), None, None)
    assert len(unguarded) == 1  # the probe is real: without protection it writes there
    out = apply_hair_cleanup(rgb, {"hair_cleanup": [c["stroke"] for c in unguarded]}, None)
    assert (np.abs(out - rgb).max(-1) > 0)[protected > 0].sum() > 0
    assert propose_strokes(rgb, (960, 0, 1100, 30), None, protected) == []


def test_failed_new_box_leaves_nothing_to_confirm():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from qingying.hair_candidate_dialog import HairCandidateDialog
    QApplication.instance() or QApplication([])
    rgb = np.full((1100, 1800, 3), .8, np.float32)
    rgb[70, 40:150] = .05
    dialog = HairCandidateDialog(rgb)
    s = dialog.scale
    dialog.detect((0, 0, 190 * s, 140 * s))
    assert dialog.candidates
    dialog.items.item(0).setCheckState(Qt.CheckState.Checked)
    dialog.detect((300 * s, 100 * s, 1750 * s, 1000 * s))  # > 1 MP: detection fails
    assert dialog.candidates == [] and dialog.chosen() == []
    dialog.confirm()
    assert dialog.selected_strokes == [] and dialog.result() == 0
