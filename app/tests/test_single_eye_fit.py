"""A hidden eye is never evidence for a shared adjustment."""
from copy import deepcopy

import numpy as np
import pytest

from qingying import analysis, batch, engine, eye_makeup, face_contact, face_visibility
from qingying import geometry, portrait_boundary, segmentation
from tests import portrait_benchmark as measure
from tests.test_face_adaptive_geometry import _face
from tests.test_portrait_boundary import _grid
from tests.test_studio_portrait import _photo
from tests.test_visible_portrait import _mask, _partial, _signals


def _side(side):
    face, doc = _face(), _photo(471)
    stack = _mask("eye")
    if side == "left":
        stack = stack[:, ::-1].copy()
    stats = _signals(face, stack, **face_contact.measure(face, 471, 471, (), stack))
    return face, doc, stack, stats


@pytest.mark.parametrize("visible,hidden", [("left", "right"), ("right", "left")])
def test_measure_local_scale_and_stationary_covering_at_multiple_strengths(visible, hidden):
    f, doc, stack, signals = _side(visible)
    signals.update(eye_frame_risk=1., eye_visibility_left=0., eye_visibility_right=0.)
    assert not signals["eye_geometry_ok"]
    signals["exposed_eye"] = face_visibility.exposed_eye(doc, f, signals)
    assert signals["exposed_eye"] == visible
    scene = portrait_boundary._scene(stack, np.full(stack.shape[:2], .4, np.float32))
    guard = portrait_boundary.Boundary(scene, (f,))
    widths = []
    for level in (0, 25, 74, 98):
        patch, result = _partial(f, signals, level)
        assert result["partial"] and result["applied"] == bool(level)
        assert {k for k in patch if k.startswith("eye")} == {"eye_size_" + visible}
        field = _grid(f, patch, guard, size=471)
        actual = measure.measure_field(f, field)
        eyes = actual["eye_sides"]
        assert eyes[hidden]["peak_px"] < .001
        assert eyes[visible]["center_px"] < .015
        assert actual["iris_strain_pct"] < .2
        y, x = np.ogrid[:471, :471]
        drift = np.hypot(field[..., 0]*470-x, field[..., 1]*470-y)
        assert drift[stack[..., 1] > 200].max() < .005
        widths.append(eyes[visible]["width_pct"])
    assert 0. == widths[0] < widths[1] < widths[2] < widths[3] <= 4.9
    assert widths[2] > 1.9


@pytest.mark.parametrize("flags", [
    {"hand_unavailable": True}, {"hand_eye_right": .4}, {"covered_right_eye": True},
    {"support_left_eye": .66}, {"support_right_eye": .51}, {"occlusion_hint": .1},
    {"yaw_proxy": .54}, {"roll_proxy": .56},
])
def test_missing_or_ambiguous_evidence_does_not_override_bilateral_protection(flags):
    f, doc, _, stats = _side("right")
    stats.update(flags)
    assert not face_visibility.exposed_eye(doc, f, stats)


@pytest.mark.parametrize("kind", ["closed", "iris", "glasses", "thin_bridge", "no_iris"])
def test_require_plausible_visible_iris_opening_and_no_paired_glasses(monkeypatch, kind):
    f, doc, _, stats = _side("right")
    if kind == "closed":
        f["landmarks"][374] = f["landmarks"][386]
    elif kind == "iris":
        f["landmarks"][473] = f["landmarks"][263]
    elif kind == "glasses":
        monkeypatch.setattr(eye_makeup, "_frame_risk", lambda *args: .9)
    elif kind == "thin_bridge":
        monkeypatch.setattr(eye_makeup, "_paired_frame_risk", lambda *args: .9)
    else:
        f["landmarks"] = f["landmarks"][:468]
    assert not face_visibility.exposed_eye(doc, f, stats)


def test_one_covered_eye_does_not_reenable_paint_or_overwrite_other_features(monkeypatch):
    face, doc, stack, stats = _side("right")
    doc.source_hash = "e"*64
    original = analysis._measure

    def observe(*args):
        result = original(*args)
        result[0].update(stats)
        result[0].update(occluded_features=False, cut_eyes=False, cut_face=False, cut_mouth=False)
        return result

    monkeypatch.setattr(analysis, "_measure", observe)
    monkeypatch.setattr(segmentation, "_semantic", lambda *_: (stack, np.full((471, 471), .45, np.float32)))
    monkeypatch.setattr(face_contact, "inspect", lambda *_: face_contact.measure(face, 471, 471))
    options = dict(intent="cover", subject="f_polished", strength=92., face_preset="vline",
                   include_detail=False, include_light=False, include_scene=False, include_hair=False)
    before = {"jaw_width": 13., "eye_size_left": -14.}
    state = {"face": face}
    saved = deepcopy(state)
    new, updated, report = batch.auto_pair(doc, before, state, shape=74, **options)
    assert state == saved
    assert report["fit"]["partial"] and report["measurements"]["exposed_eye"] == "right"
    assert new["eye_size_right"] > 10 and not new["eye_size"]
    assert new["eye_size_left"] == -14. and new["jaw_width"] == 13.
    assert not any(new[k] for k in ("eye_liner", "eye_brighten", "eye_shadow", "eye_iris"))
    reset, _, _ = batch.auto_pair(doc, new, updated, scope="shape", shape=0., **options)
    assert not reset["eye_size_right"] and reset["eye_size_left"] == -14.
    kept, _, _ = batch.auto_pair(doc, new, updated, shape=0., **options)
    assert all(kept[k] == new[k] for k in geometry.ALL_FACE_KEYS)


def test_which_eye_is_longer_does_not_choose_the_only_crop():
    f, doc, _, _ = _side("left")
    raw = np.rint(engine.linear_to_srgb(doc.rgb) * 255.).astype(np.uint8)
    crops = measure._samples(raw, [f])
    assert crops["eye_left0"].shape == crops["eye_right0"].shape == (152, 280, 3)
    assert not np.array_equal(crops["eye_left0"], crops["eye_right0"])


@pytest.mark.parametrize("other", [{"nose_width": -16.}, {}])
def test_existing_trim_wins_full_auto_and_dedicated_shape_can_replace_it(other):
    initial = {"eye_size_right": -8.}
    patch = {"eye_size_right": 21., **other, "skin_smooth": 31.}
    reason = "仅调整可见的画面右眼"
    summary = dict(applied=True, partial=True, reason=reason, predicted_delta_pct=dict(eyes=2., lid=2., nose=-1.8))
    report = dict(patch=patch, fit=summary, scope="full", measurements=dict(exposed_eye="right"),
                  direction=dict(face_preset="vline"),
                  warnings=[reason + "，保留其余比例", "背景检查"])
    saved = deepcopy(report)
    retained = analysis.respect_pins(initial, report)
    assert report == saved
    assert "eye_size_right" not in retained["patch"]
    assert retained["fit"]["applied"] == bool(other)
    assert retained["direction"]["face_preset"] == ("vline" if other else "none")
    if other:
        assert retained["fit"]["predicted_delta_pct"]["eyes"] == 0.
        from qingying.mix_ui import rationale
        assert "眼宽 0.0%" in " ".join(rationale(retained))
    else:
        assert "predicted_delta_pct" not in retained["fit"]
    assert retained["warnings"][0] == "背景检查"
    assert "沿用" in retained["warnings"][-1]
    assert analysis.apply_suggestion(initial, retained)["eye_size_right"] == -8.
    assert analysis.apply_suggestion(initial, dict(report, scope="shape"))["eye_size_right"] == 21.


def test_inspector_uses_the_actual_remaining_projection_after_pinning():
    from qingying import fit_face
    from qingying.mix_ui import rationale
    face, _, _, stats = _side("right")
    stats.update(exposed_eye="right")
    patch, fit = _partial(face, stats, 74)
    assert patch["eye_size_right"] and patch["nose_width"]
    report = dict(fit=fit, patch=patch, measurements=stats, scope="full", warnings=[])
    kept = analysis.respect_pins({"eye_size_right": -7.}, report)
    assert "eye_size_right" not in kept["patch"]
    assert "without_eye_delta_pct" not in kept["fit"]
    assert "预计下颌宽" in " ".join(rationale(kept))
    actual = fit_face.predicted(face, 471, 471, {}, kept["patch"])
    assert kept["fit"]["predicted_delta_pct"] == actual
    assert actual["eyes"] < fit["predicted_delta_pct"]["eyes"]
