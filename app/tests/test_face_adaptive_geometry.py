"""Measure the real sampling grid, independently of the requested slider values."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from qingying import geometry, projection
from tests.portrait_benchmark import measure_field
from tests.test_personal_fit import mesh


def _face(angle=0., spread=.15):
    face, _ = mesh()
    points = np.array(face["landmarks"])
    # A long bridge and low alae expose the old bridge-centred field.
    points[[98, 327]] = [[.5-spread/2, .575], [.5+spread/2, .575]]
    points[[168, 4, 2, 0]] = [[.5, .367], [.50, .546], [.5, .59], [.5, .651]]
    cos, sin = np.cos(angle), np.sin(angle)
    points = (points - .5) @ np.array([[cos, sin], [-sin, cos]]) + .5
    face["landmarks"] = points.tolist()
    return face


def _project(face, patch, size=472):
    doc = SimpleNamespace(width=size, height=size)
    project = projection.projector(doc, patch, dict(face=face))
    field = projection.sampling_grid(size, size, project)
    result = measure_field(face, field)
    assert result["residual_px"] < .025
    return result["delta_pct"], field


@pytest.mark.parametrize("angle,spread", [(.0, .109), (.26, .145), (-.31, .178)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_alar_width_moves_both_wings_without_changing_eye_spacing_or_lips(angle, spread, sign):
    face = _face(angle, spread)
    a, _ = _project(face, {"nose_width": sign*36})
    b, _ = _project(face, {"nose_width": sign*78})
    assert 3. < sign*a["nose"] < 5.
    assert 7. < sign*b["nose"] < 10.
    for key in ("eyes", "lid", "spacing", "mouth", "lip", "jaw", "height"):
        assert abs(b[key]) < .15


@pytest.mark.parametrize("key,target", [("nose_size", "nose"), ("nose_length", "nose_length")])
def test_nose_fields_are_local_at_both_scales(key, target):
    face = _face(.14)
    for amount in (-76, 76):
        a, _ = _project(face, {key: amount}, 342)
        b, _ = _project(face, {key: amount}, 1010)
        assert np.sign(amount)*b[target] > 3.
        assert abs(a[target] - b[target]) < .2
        for span in ("eyes", "lid", "spacing", "mouth", "lip", "jaw"):
            assert abs(b[span]) < .1


def test_nose_width_is_consistent_between_single_and_composed_operator():
    face = _face(-.25)
    plain, _ = _project(face, {"nose_width": -67})
    mixed, _ = _project(face, {"nose_width": -67, "brow_angle": 14})
    assert mixed["nose"] == pytest.approx(plain["nose"], abs=.1)
    assert geometry.has_geometry({"nose_width": 1}, {})


@pytest.mark.parametrize("angle", [.0, -.3, .28])
@pytest.mark.parametrize("sign", [-1, 1])
def test_jaw_angles_move_without_scaling_smile_nose_or_eyes(angle, sign):
    face = _face(angle)
    near, _ = _project(face, {"jaw_width": sign * 35})
    far, _ = _project(face, {"jaw_width": sign * 81})
    assert 3. < sign * near["jaw"] < 4.
    assert 7.5 < sign * far["jaw"] < 8.5
    for key in ("eyes", "lid", "spacing", "mouth", "lip", "nose", "height"):
        assert abs(far[key]) < .1


@pytest.mark.parametrize("hide,trim", [(172, "jaw_width_right"), (397, "jaw_width_left")])
def test_turned_face_does_not_push_projected_angle_through_smile(hide, trim):
    face = _face()
    points = face["landmarks"]
    points[hide] = points[61 if hide == 172 else 291].copy()
    delta, field = _project(face, {"jaw_width": 80})
    _, only_visible = _project(face, {trim: 80})
    assert 3.5 < delta["jaw"] < 4.5
    assert abs(delta["mouth"]) < .1 and abs(delta["nose"]) < .1
    # The two samplers have different subpixel interpolation.
    assert np.abs(field - only_visible).max() * field.shape[0] < .12


@pytest.mark.parametrize("key,span", [
    ("mouth_width", "mouth"), ("mouth_size", "mouth"), ("lip_size", "lip")])
@pytest.mark.parametrize("sign", [-1, 1])
def test_smile_and_lip_controls_clear_the_nasal_base(key, span, sign):
    face = _face(.24)
    delta, _ = _project(face, {key: sign * 73})
    assert sign * delta[span] > 5.
    for other in ("eyes", "lid", "spacing", "nose", "nose_length", "jaw"):
        assert abs(delta[other]) < .1


@pytest.mark.parametrize("angle", [0., -.33, .29])
@pytest.mark.parametrize("key,target,threshold", [
    ("face_width", "upper", 5.),
    ("cheekbone_width", "cheek", 2.5),
    ("face_length", "height", 1.5),
])
@pytest.mark.parametrize("sign", [-1, 1])
def test_endpoints_change_proportions_without_resizing_the_features(angle, key, target, threshold, sign):
    face = _face(angle)
    normal, _ = _project(face, {key: sign * 46})
    strong, _ = _project(face, {key: sign * 81})
    assert 0 < sign * normal[target] < sign * strong[target]
    assert sign * strong[target] > threshold
    for span in ("eyes", "lid", "spacing", "nose", "nose_length", "lip", "mouth"):
        assert abs(strong[span]) < .15


@pytest.mark.parametrize("key", ["face_width", "face_slim"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_viewer_side_head_width_does_not_duplicate_the_opposite_operator(key, side):
    face = _face(.2)
    both, _ = _project(face, {key: 72})
    one, _ = _project(face, {key + "_" + side: 72})
    assert abs(both["upper"]) > 4.
    assert 2 * one["upper"] == pytest.approx(both["upper"], abs=.1)
    for span in ("eyes", "lid", "spacing", "nose", "mouth", "lip"):
        assert abs(one[span]) < .15
