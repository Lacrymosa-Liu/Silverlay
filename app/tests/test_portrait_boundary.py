"""Protect photographed structures without flattening unrelated face edits."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from qingying import geometry, portrait_boundary as boundary, projection, segmentation
from tests.portrait_benchmark import measure_field
from tests.portrait_boundary_probe import line_metrics, silhouette_metrics, _background, _limits, _windows
from tests.test_studio_portrait import _face
from tests.test_personal_fit import mesh


def _fixture(size=501, contrast=.4):
    face = mesh()[0]
    stack = np.zeros((size, size, 6), np.uint8)
    points = np.array(face["landmarks"])[list(geometry._OVAL)] * (size-1)
    skin = np.zeros(stack.shape[:2], np.uint8)
    cv2.fillConvexPoly(skin, np.rint(points).astype(np.int32), 1)
    stack[..., 0] = 234*(1-skin)
    stack[..., 3] = 234*skin
    guide = np.full(stack.shape[:2], .71, np.float32)
    # Vertical seam close to the cheek, plus an equally bright edge on the face.
    x = round(.824*(size-1))
    guide[:, x:x+4] -= contrast
    guide[:, size//2:size//2+4] -= contrast
    return face, stack, guide


def _grid(face, controls, guard=None, size=501, **kwargs):
    def transform(rgb):
        return geometry.apply_geometry(rgb, face, controls, boundary=guard, **kwargs)
    return projection.sampling_grid(size, size, transform)


@pytest.mark.parametrize("contrast", [.37, .018])
@pytest.mark.parametrize("extra", [{}, {"eye_width": 18, "cheekbone_width": -34}])
def test_vertical_anchor_and_far_features_use_same_sampler_and_fold_cap(contrast, extra):
    face, stack, guide = _fixture(contrast=contrast)
    scene = boundary._scene(stack, guide)
    assert scene.lines is not None and scene.lines[250, 250] > 50
    guard = boundary.Boundary(scene, (face,))
    controls = dict(face_width=-61, eye_size=42, nose_width=-52, **extra)
    baseline, log = {}, {}
    with _limits(face, controls, baseline):
        raw = _grid(face, controls)
    with _limits(face, controls, log):
        safe = _grid(face, controls, guard)
    seam = [[.824, .18], [.824, .76]]
    assert line_metrics(raw, seam)["normal_px"] > 2.
    assert line_metrics(safe, seam)["peak_px"] < .02
    # Strong, overlapping eye controls may already engage the fold cap.
    # A narrow scene seam must not make that limit worse.
    assert log["global_scale"] >= baseline["global_scale"] - 1e-5
    for zone in ("eyes", "nose", "lips"):
        np.testing.assert_allclose(log["before_after_cap_px"][zone],
                                   baseline["before_after_cap_px"][zone], atol=.01)
    a, b = (measure_field(face, g)["delta_pct"] for g in (raw, safe))
    for span in ("eyes", "nose", "mouth", "lip"):
        assert b[span] == pytest.approx(a[span], abs=.08)
    assert b["jaw"] < -2.
    assert np.all(np.diff(safe[..., 0], axis=1) > 0.)


def test_absolute_line_error_detects_pure_translation():
    y, x = np.mgrid[:201, :201].astype(np.float32)
    translated = np.dstack(((x-3.)/200., y/200., x*0.))
    result = line_metrics(translated, [[.4, .2], [.4, .7]])
    assert result["normal_px"] == pytest.approx(3., abs=.001)
    assert result["bend_rms_px"] < .001


def test_peak_crops_use_source_positions_and_keep_mixed_wall_sites_in_report():
    y, x = np.mgrid[:385, :513].astype(np.float32)
    field = np.dstack((x/512, y/384, 0.*x))
    stack = np.zeros((385, 513, 6), np.uint8)
    empty = _background(field, stack)
    assert empty["peak_site_px"] is None and empty["interior_peak_px"] is None
    stack[:, 170:, 0] = 220
    field[208, 171, 0] += 3./512
    field[210, 310, 0] += 1./512
    measured = _background(field, stack)
    assert measured["peak_site_px"] == [171, 208]
    assert measured["peak_px"] == 3 and measured["over_half_px"] == 2
    assert measured["interior_peak_px"] == 1 and measured["interior_over_half_px"] == 1
    sites = {"worst": measured["peak_site_px"], "empty": None, "corner": [512, 0]}
    tiles = _windows(field, sites)
    assert set(tiles) == {"worst", "corner"}
    np.testing.assert_array_equal(tiles["worst"][115, 150], field[208, 171])
    np.testing.assert_array_equal(tiles["corner"][0, -1], field[0, -1])


@pytest.mark.parametrize("angle, gap", [(0, 2), (24, 12), (48, 6), (-36, 6)])
@pytest.mark.parametrize("legacy", [False, True])
def test_face_motion_cannot_restart_behind_a_sloping_stop_or_throttle_eyes(angle, gap, legacy):
    size = 345
    face, stack, guide = _fixture(size)
    y, x = np.mgrid[:size, :size].astype(np.float32)
    theta = np.deg2rad(angle)
    normal = x*np.cos(theta) + y*np.sin(theta)
    line = normal - normal[stack[..., 3] > 150].max() - gap
    to_stop = np.maximum(0., np.abs(line)-1.).astype(np.float32)
    # Model the same edge in both arms. Remove only the second boundary.
    scene = replace(boundary._scene(stack, guide), lines=to_stop)
    controls = (dict(face_width=-100, eye_size=43, nose_width=-58, face_length=28) if legacy else
                dict(face_width=-68, jaw_width=-36, eye_width=25, nose_width=-58, cheekbone_width=-20))
    reference, trial = {}, {}
    with _limits(face, controls, reference):
        before = _grid(face, controls, boundary.Boundary(replace(scene, backdrop=None), (face,)), size)
    with _limits(face, controls, trial):
        after = _grid(face, controls, boundary.Boundary(scene, (face,)), size)

    def beyond(field):
        travel = np.hypot(field[..., 0]*(size-1)-x, field[..., 1]*(size-1)-y)
        return travel[line > 3].max()

    assert beyond(after) < .01
    if gap == 2:
        assert beyond(before) > .5
    assert trial["global_scale"] >= reference["global_scale"] - .0001
    for zone in ("eyes", "nose", "lips"):
        np.testing.assert_allclose(trial["before_after_cap_px"][zone],
                                   reference["before_after_cap_px"][zone], atol=.01)
    a, b = (measure_field(face, p)["delta_pct"] for p in (before, after))
    assert b["jaw"] < -2.5 and b["jaw"] == pytest.approx(a["jaw"], abs=.5)


def test_motion_is_continuous_and_monotone_at_narrow_semantic_boundary():
    y, x = np.mgrid[:280, :460].astype(np.float32)
    room = boundary._Room(np.maximum(310.-x, 0.), span=200.)
    previous = np.zeros_like(x)
    for amount in (1., 4., 8., 14., 27.):
        dx, dy = np.full_like(x, amount), np.zeros_like(y)
        room.constrain(dx, dy, 460, 280)
        assert np.all(dx >= previous-2e-5)
        assert not dx[:, 310:].any()
        assert np.abs(np.diff(dx, axis=1)).max() <= .401
        assert dx[170, 50] == pytest.approx(amount)
        assert geometry._safety_scale(dx, dy, 460, 280, contour=False) == 1.
        previous = dx


def test_source_guidance_is_optional_shared_and_independent_of_target_size(monkeypatch):
    face, stack, guide = _fixture()
    calls = []
    monkeypatch.setattr(segmentation, "_semantic", lambda d: (calls.append(d) or (stack, guide)))
    monkeypatch.setattr(boundary, "_cache", boundary.OrderedDict())
    state = {"face": face}
    settings = {"face_width": -44, "eye_width": 26, "nose_width": -51, "jaw_width": -20}
    doc = SimpleNamespace(width=501, height=501, source_hash="b"*64, metadata={})
    assert geometry.geometry_extras(doc, {}, dict(state, liquify=[{}])) == {}
    assert geometry.geometry_extras(SimpleNamespace(), settings, state) == {}
    assert not calls
    p = projection.projector(doc, settings, state)
    small = projection.sampling_grid(501, 501, p)
    direct = _grid(face, settings, geometry.geometry_extras(doc, settings, state)["boundary"])
    np.testing.assert_array_equal(small, direct)
    big = projection.sampling_grid(1001, 1001, p)
    assert len(calls) == 1
    assert np.max(np.abs(small - big[::2, ::2])) * 500 < .15


def test_missing_model_falls_back_to_mesh_and_keeps_manual_brush(monkeypatch):
    face = mesh()[0]
    doc = SimpleNamespace(width=501, height=501, source_hash="f"*64, metadata={})

    def missing(_):
        raise RuntimeError("model missing")

    monkeypatch.setattr(segmentation, "_semantic", missing)
    monkeypatch.setattr(boundary, "_cache", boundary.OrderedDict())
    guard = boundary.for_document(doc, {"face": face})
    assert guard.scene.subject is None
    props = {"face_width": -68}
    raw, safe = _grid(face, props), _grid(face, props, guard)
    assert abs(safe[250, 450, 0]-.9) < 1e-6 < abs(raw[250, 450, 0]-.9)
    for move in (dict(mode="push", start=[.91, .5], end=[.925, .5]),
                 dict(mode="push_path", points=[[.91, .5], [.925, .5]])):
        ops = [dict(move, radius=.05, strength=.5)]
        manual = _grid(face, {}, liquify=ops)
        np.testing.assert_array_equal(_grid(face, {}, guard, liquify=ops), manual)
        edited = _grid(face, props, guard, liquify=ops)
        assert edited[250, 455, 0] == pytest.approx(manual[250, 455, 0], abs=.0002)
        assert edited[250, 455, 0] < .907


def test_painted_anchor_preserves_distant_nose_and_erase_restores_motion():
    face, stack, guide = _fixture()
    guard = boundary.Boundary(boundary._scene(stack, guide), (face,))
    controls = dict(jaw_width=-58, eye_width=21, nose_width=-49)
    anchor = face["landmarks"][172]
    stroke = dict(points=[anchor], mode="add", radius=.012)
    off = _grid(face, controls, guard)
    fixed = _grid(face, controls, guard, protect=[stroke])
    x, y = np.rint(np.array(anchor)*500).astype(int)
    assert abs(float(off[y, x, 0])*500-x) > 2.
    assert abs(float(fixed[y, x, 0])*500-x) < .01
    nose = [measure_field(face, v)["delta_pct"]["nose"] for v in [off, fixed]]
    assert nose[1] == pytest.approx(nose[0], abs=.15)
    erased = _grid(face, controls, guard, protect=[stroke, dict(stroke, mode="erase", radius=.025)])
    np.testing.assert_array_equal(off, erased)


def test_nearby_person_is_protected_when_other_face_is_inactive_or_selected():
    a, b = _face(.344, .49, .30, 2), _face(.651, .49, .30, 2)
    scene = boundary._Scene((501, 501))
    guard = boundary.Boundary(scene, (a, b))
    values = {"face_width": -82}
    field = _grid(a, values, guard)
    switched = _grid(b, {}, guard, people=[dict(face=a, params=values)])
    np.testing.assert_array_equal(field, switched)
    unprotected = _grid(a, values)
    assert abs(measure_field(b, unprotected)["delta_pct"]["upper"]) > .3
    assert abs(measure_field(b, field)["delta_pct"]["upper"]) < .1
    assert measure_field(a, field)["delta_pct"]["upper"] < -2.


@pytest.mark.parametrize("tall", [False, True])
def test_automatic_pose_meets_scene_anchor_without_moving_head_or_distant_eye(tall):
    from tests.test_studio_portrait import _pose
    size = 701 if tall else 401
    face = _face(.5, .16, .116)
    pose = _pose()
    y, x = np.mgrid[:size, :size].astype(np.float32) / (size-1)
    wall = x > .719
    stack = np.zeros((size, size, 6), np.uint8)
    stack[..., 0] = wall * 234
    stack[..., 3] = (~wall) * 234
    # Short separated joints like a brick wall, near the right sleeve.
    guide = np.full(wall.shape, .48, np.float32)
    guide[wall & ((y * 50) % 1. < .24) & ((x*32) % 1. < .72)] = .78
    guard = boundary.Boundary(boundary._scene(stack, guide), (face,))
    params = {"shoulder_width": -84, "body_slim": 76, "waist_slim": 55}
    eye = {"eye_width": 34, "nose_width": -37}
    raw = _grid(face, params, size=size, pose=pose)
    fixed = _grid(face, params, guard, size=size, pose=pose)
    seam = [[.74, .24], [.74, .6]]
    assert line_metrics(raw, seam)["normal_px"] > 1.
    assert line_metrics(fixed, seam)["peak_px"] < .03
    assert abs(fixed[round(size*.3), round(size*.64), 0] - .64) > .004
    assert abs(measure_field(face, fixed)["p95_px"]) < .01
    only = _grid(face, eye, guard, size=size)
    mixed = _grid(face, params | eye, guard, size=size, pose=pose)
    np.testing.assert_allclose(only[:size//5], mixed[:size//5], atol=.00001)


def test_premultiplied_alpha_is_fixed_on_scene_and_samples_with_color():
    face, stack, guide = _fixture()
    room = boundary.Boundary(boundary._scene(stack, guide), (face,))
    y, x = np.mgrid[:501, :501].astype(np.float32)/500
    rgb = np.dstack([x, y, x*0])
    alpha = np.clip((x-.55)*4, 0., 1.)
    for params in ({"face_width": 61}, {"cheekbone_width": 80}):
        moved, a = geometry.apply_geometry(rgb, face, params, alpha=alpha, boundary=room)
        assert np.isfinite(moved).all() and 0 <= a.min() <= a.max() <= 1
        assert np.max(abs(a-alpha)) > .002
        np.testing.assert_array_equal(a[:, 412:], alpha[:, 412:])
        np.testing.assert_allclose(moved[:, 412:], rgb[:, 412:], atol=1e-6)


def test_wrong_background_label_in_mesh_cannot_cancel_nose_but_paint_can():
    face, stack, guide = _fixture()
    stack[..., 0] = 234
    stack[..., 3] = 0
    guide[:, 1::3] -= .08
    guard = boundary.Boundary(boundary._scene(stack, guide), (face,))
    profile = dict(nose_width=-50, eye_width=26)
    edited = _grid(face, profile, guard)
    delta = measure_field(face, edited)["delta_pct"]
    assert delta["nose"] < -5. and delta["eyes"] > 3.
    stroke = dict(points=[face["landmarks"][98], face["landmarks"][327]], mode="add", radius=.018)
    locked = _grid(face, profile, guard, protect=[stroke])
    after = measure_field(face, locked)["delta_pct"]
    assert abs(after["nose"]) < .01
    assert after["eyes"] == pytest.approx(delta["eyes"], abs=.03)


@pytest.mark.parametrize("contour", [False, True])
def test_separated_slopes_do_not_throttle_a_distant_feature(contour):
    dx = np.zeros((563, 55), np.float32)
    dx[:130, 16:40] = .62
    dx[:130] *= np.linspace(1., 0., 130)[:, None]
    dx[335:405] = .6
    dy = np.zeros_like(dx)
    dy[247:270] = .61
    assert geometry._safety_scale(dx, dy, 55, 563, contour=contour) < 1.
    assert geometry._safety_scale(dx, dy, 55, 563, contour=contour, automatic=True) == 1.


@pytest.mark.parametrize("contour", [False, True])
def test_cell_bound_covers_every_corner_even_across_strips(contour):
    dx, dy = np.random.default_rng(7341).normal(0., .22, (2, 518, 17)).astype(np.float32)
    dx[256, 9] = 3.
    peak = geometry._cell_bound(dx, dy, contour)
    scale = geometry._safety_scale(dx, dy, 17, 518, contour=contour, automatic=True)
    assert 0 < scale < 1 and scale * peak <= .800001
    du = np.stack([dx, dy], axis=-1)
    for h in (0, 1):
        x = np.diff(du[h:h+517], axis=1)
        for v in (0, 1):
            y = np.diff(du[:, v:v+16], axis=0)
            jac = np.stack((x, y), axis=-1)
            if contour:
                loss = np.abs(np.linalg.eigvalsh((jac + jac.swapaxes(-2, -1))*.5))
            else:
                loss = np.abs(jac).sum(axis=-1)
            assert loss.max() <= peak + 1e-6
            assert np.linalg.det(np.eye(2) + scale * jac).min() > 0.


def test_sleeve_probe_distinguishes_normal_displacement_from_travel_along_a_seam():
    y, x = np.mgrid[:201, :201].astype(np.float32)
    translated = np.dstack(((x-3.)/200., (y+4.)/200., x*0.))
    shoulders = np.array([[50., 90.], [150., 90.]])
    curves = [[[.15, .3], [.45, .3], [.70, .3]],
              [[.8, .5], [.8, .65], [.8, .75]]]
    report = silhouette_metrics(translated, shoulders, curves)
    assert set(report) == {"inside", "edge", "near", "adjacent", "outside"}
    for band in report.values():
        assert band["samples"] == 6
        assert band["median_px"] == pytest.approx(5., abs=.001)
        assert band["normal_median_px"] == pytest.approx(3.5, abs=.001)
        assert band["normal_peak_px"] == pytest.approx(4., abs=.001)
        assert band["residual_px"] < .001
    with pytest.raises(ValueError):
        silhouette_metrics(translated, shoulders, [[[.2, .3]] * 4])


def test_parallel_checks_do_not_clamp_offscreen_sites_to_a_fixed_border():
    y, x = np.mgrid[:201, :201].astype(np.float32)
    field = np.dstack((x/200., y/200., x*0.))
    shoulders = np.array([[50., 90.], [150., 90.]])
    report = silhouette_metrics(field, shoulders, [[[.1, .02], [.4, .02], [.7, .02]]])
    assert "outside" not in report and report["edge"]["samples"] == 3


@pytest.mark.parametrize("softness", [0., 2.5, 7.])
def test_pose_cannot_restart_beyond_a_stationary_sleeve(softness):
    # Use a constant requested field to expose an island of motion on the
    # wall even if a strong edge already hides motion at the actual sleeve.
    h, w = 260, 650
    _, x = np.mgrid[:h, :w]
    stack = np.zeros((h, w, 6), np.uint8)
    wall = np.float32(x > 400)
    if softness:
        wall = cv2.GaussianBlur(wall, (0, 0), softness)
    stack[..., 0] = np.rint(234 * wall).astype(np.uint8)
    stack[..., 4] = 234 - stack[..., 0]
    guide = np.where(x > 400, .39, .83).astype(np.float32)
    scene = boundary._scene(stack, guide)
    assert scene.backdrop is not None
    pose = np.zeros((33, 3))
    pose[[11, 12], :2] = [[.1, .5], [.8, .5]]
    room = boundary.Boundary(scene, ()).for_face(None, pose)
    dx, dy = np.full_like(wall, 12.), np.zeros_like(wall)
    room.constrain(dx, dy, w, h)
    assert dx[120, 256] == pytest.approx(12.)
    assert dx[120, 400] > .01
    assert dx[120, 413:].max() == 0.
    assert dx[stack[..., 0] >= 210].max() < .16
    assert np.max(np.abs(np.diff(dx, axis=1))) < .42
    assert geometry._safety_scale(dx, dy, w, h, contour=False, automatic=True) == 1.
