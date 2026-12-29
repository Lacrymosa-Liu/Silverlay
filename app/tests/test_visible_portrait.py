"""Photographic occlusions take precedence over plausible mesh coordinates."""
from __future__ import annotations

import numpy as np
import pytest

from qingying import analysis, face_contact, face_visibility, geometry, portrait_boundary, segmentation
from tests.test_face_adaptive_geometry import _face
from tests.test_personal_fit import mesh
from tests.test_portrait_boundary import _grid
from tests.test_studio_portrait import _photo
from tests.portrait_benchmark import measure_field


def _mask(zone, size=471):
    stack = np.zeros((size, size, 6), np.uint8)
    stack[..., 3] = 234
    y, x = np.ogrid[:size, :size]
    x, y = x/(size-1), y/(size-1)
    if zone == "lower":
        block, label = (y > .49) & (x > .20) & (x < .80), 5
    elif zone == "eye":
        block, label = (x < .48) & (y < .49), 1
    elif zone == "hand":
        block, label = (x < .512) & (x > .425) & (y < .575), 2
    elif zone == "unknown":
        stack.fill(0)
        return stack
    else:
        return stack
    stack[block] = 0
    stack[..., label][block] = 234
    return stack


def _signals(face, stack, **extra):
    stats = dict(mesh()[1], eye_geometry_ok=True, eye_frame_risk=0., eye_visibility_left=1.,
                 eye_visibility_right=1., fit_direction="f_polished")
    stats.update(extra)
    face_visibility.adapt(stats, face_visibility.observe(stack, face))
    return stats


def _partial(face, stats, amount=82):
    return face_visibility.visible_fit(face, 471, 471, "vline", stats, amount)


@pytest.mark.parametrize("kind", ["lower", "eye"])
def test_obstructed_regions_have_no_proposal_or_makeup(kind):
    face = _face()
    stats = _signals(face, _mask(kind))
    assert not stats["shape_ok"]
    patch, info = _partial(face, stats)
    assert info["partial"] and info["applied"]
    cosmetics = dict(eye_liner=60., lower_lid_light=30., lip_tint=50., lip_color="rose",
                     teeth_whiten=53., nose_light=40., orbital_depth=52., brow_define=35.)
    analysis._protect_gaze(cosmetics, stats)
    if kind == "lower":
        assert stats["covered_lips"] and stats["covered_nose"]
        assert set(patch) == {"eye_size"} and patch["eye_size"] > 10.
        assert not cosmetics["lip_tint"] and not cosmetics["teeth_whiten"]
        assert "lip_color" not in cosmetics and not cosmetics["nose_light"]
        assert cosmetics["eye_liner"] > 0.
    else:
        assert stats["covered_left_eye"] and not stats["covered_right_eye"]
        assert "eye_size" not in patch and patch["nose_width"] < -10.
        assert not any(cosmetics[k] for k in ("orbital_depth","eye_liner","lower_lid_light","brow_define"))
        assert cosmetics["lip_tint"] == 50.


@pytest.mark.parametrize("feature", ["hand_lips", "hand_nose", "hand_eyes"])
def test_fingers_veto_covered_controls_even_on_a_skin_coloured_surface(feature):
    face = _face()
    stats = _signals(face, _mask("clear"), **{feature: .91})
    patch, info = _partial(face, stats)
    assert info["partial"]
    field = {"hand_lips":"lip_size", "hand_nose":"nose_width", "hand_eyes":"eye_size"}[feature]
    assert field not in patch and "face_width" not in patch


@pytest.mark.parametrize("blocked", [dict(cut_face=True), dict(cut_eyes=True),
    dict(cut_mouth=True), dict(occluded_features=True), dict(roll_proxy=.74),
    dict(yaw_proxy=.72), dict(width_proxy=65.)])
def test_no_fallback_for_unreliable_geometry_or_complete_obstruction(blocked):
    face = _face()
    stats = _signals(face, _mask("lower"), **blocked)
    assert not _partial(face, stats)[1]["applied"]


def test_an_uncertain_map_cannot_enable_a_shape_rejected_by_the_eye_check():
    face = _face()
    stats = _signals(face, _mask("unknown"), shape_ok=False, eye_geometry_ok=False)
    assert not _partial(face, stats)[1]["applied"]
    assert not any(stats["covered_"+k] for k in ("nose","lips","left_eye","right_eye"))


def test_protected_covering_is_stationary_without_freezing_the_eyes():
    face, stack = _face(), _mask("lower")
    scene = portrait_boundary._scene(stack, np.full(stack.shape[:2], .4, np.float32))
    guard = portrait_boundary.Boundary(scene, (face,))
    patch, _ = _partial(face, _signals(face, stack), 98)
    safe = _grid(face, patch, guard, size=471)
    actual = measure_field(face, safe)
    assert actual["delta_pct"]["eyes"] > 4.
    y, x = np.ogrid[:471, :471]
    drift = np.hypot(safe[..., 0]*470-x, safe[..., 1]*470-y)
    assert drift[stack[..., 5]>180].max() < .002
    assert not geometry.has_geometry(_partial(face, _signals(face, stack), 0)[0], {})


@pytest.fixture
def masked_photo(monkeypatch):
    doc = _photo(471)
    doc.source_hash = "a"*64
    face, stack = _face(), _mask("lower")
    original = analysis._measure

    def measure(*args):
        result = original(*args)
        result[0].update(_signals(face, _mask("clear")))
        result[0].update(occluded_features=False, cut_eyes=False, cut_mouth=False, cut_face=False)
        return result

    monkeypatch.setattr(segmentation, "_semantic", lambda *_: (stack, np.full((471,471), .4, np.float32)))
    monkeypatch.setattr(face_contact, "inspect", lambda *_: {})
    monkeypatch.setattr(analysis, "_measure", measure)
    return doc, face


@pytest.mark.parametrize("scope,intent", [("shape","natural"), ("full","natural"),
    ("full","editorial"), ("full","portrait"), ("full","glow"), ("full","studio")])
def test_mask_on_real_analysis_path_cannot_activate_a_second_sculpt(masked_photo, scope, intent):
    doc, face = masked_photo
    report = analysis.analyze_document(doc, {"face":face}, intent=intent, scope=scope,
        strength=96, shape=90, subject="f_polished", look="signature", include_hair=False,
        include_light=False, include_detail=False, include_scene=False)
    assert report["fit"]["partial"]
    assert report["measurements"]["shape_ok"] and report["measurements"]["partial_shape"]
    assert set(report["patch"]).intersection(geometry.ALL_FACE_KEYS) == {"eye_size"}
    assert not report["patch"].get("lip_tint") and not report["patch"].get("nose_light")
    assert not any("保留原比例" in warning for warning in report["warnings"])


def test_partial_shape_tile_and_zero_reset_preserve_unrelated_edits(masked_photo):
    from qingying import batch, direction_ui, display_color, engine
    doc, face = masked_photo
    options = dict(intent="natural", scope="shape", strength=95., shape=83.,
                   look="signature", subject="f_polished", face_preset="vline")
    initial = {"jaw_width": 23., "nose_width": 13.}
    state = {"face": face}
    p, s, _ = batch.auto_pair(doc, initial, state, **options)
    assert p["eye_size"] > 10.
    cache = engine.RenderCache()

    def tile():
        return direction_ui._example(doc, doc, cache, (p, s), [face], options,
                                     display_color.Profile(), lambda: False)
    edited = tile()
    options["shape"] = 0.
    assert edited != tile()
    clear, _, report = batch.auto_pair(doc, p, s, **options)
    assert report["measurements"]["shape_ok"] and not report["fit"]["applied"]
    assert not clear["eye_size"]
    assert all(clear[k] == v for k, v in initial.items())
    options["scope"] = "full"
    kept, _, report = batch.auto_pair(doc, p, s, **options)
    assert report["measurements"]["shape_ok"] and not report["fit"]["applied"]
    assert all(kept[k] == p[k] for k in geometry.ALL_FACE_KEYS)


def test_small_fringe_above_iris_can_clip_the_warp_with_both_corners_visible():
    stack, face = _mask("clear"), _face()
    x, y = np.rint(np.array(face["landmarks"][468])*470).astype(int)
    # The edge lies above the pupil. Neither eye corner is obstructed.
    patch = stack[y-23:y-10, x-8:x+8]
    patch[:] = 0
    patch[..., 1] = 222
    stats = _signals(face, stack)
    assert stats["support_left_eye"] > .65
    assert stats["covered_left_eye"] and not stats["covered_right_eye"]
    local, info = _partial(face, stats)
    assert info["partial"] and "eye_size" not in local and local["nose_width"] < -5.
    patch[:] = 0
    patch[..., 1] = 90
    assert not _signals(face, stack)["covered_left_eye"]
