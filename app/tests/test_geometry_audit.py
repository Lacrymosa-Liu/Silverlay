"""Check the independent measurement path against analytical coordinate maps."""
import numpy as np
import pytest

from tools import audit_geometry as audit
from tests.test_studio_portrait import _face


def test_inverse_probe_and_forward_projection_agree_on_identity():
    field = audit.probe(330, 288, [{"face": _face(), "params": {}}])
    assert np.count_nonzero(field) == 0
    points = np.array([[0., 0.], [16.331, 34.6], [329., 287.]])
    result, residual = audit.project(field, points)
    np.testing.assert_array_equal(points, result)
    assert residual == 0.
    assert audit.jacobians(field) == {"field_min": 1., "field_max": 1., "folded_cells": 0}


def test_affine_projection_matches_exact_solution_and_determinant():
    y, x = np.indices((140, 180), dtype=np.float32)
    field = np.stack([.11*x+.07*y-5., -.032*x+.015*y+2.], axis=-1)
    points = np.asarray([[25., 25.], [78., 92.], [112., 128.]])
    solved, residual = audit.project(field, points)
    matrix = np.array([[1.11, .07], [-.032, 1.015]])
    np.testing.assert_allclose(solved, (points-[-5., 2.]) @ np.linalg.inv(matrix).T, atol=.001)
    assert residual < .001
    checks = audit.jacobians(field)
    assert checks["field_min"] == pytest.approx(np.linalg.det(matrix), abs=1e-5)
    assert checks["field_max"] == pytest.approx(np.linalg.det(matrix), abs=1e-5)


def test_negative_jacobian_and_reflected_mesh_are_reported_separately():
    y, x = np.indices((6, 10), dtype=np.float32)
    field = np.stack([-2.*x, 0.*y], axis=2)
    assert audit.jacobians(field)["folded_cells"] == 45
    vertices = np.array([[0., 0.], [2., 0.], [1., 2.]])
    metrics = audit.mesh_distortion(vertices, vertices*[-1., 1.], np.array([[0, 1, 2]]))
    assert metrics["reversed_triangles"] == 1
    assert metrics["peak_stretch"] == pytest.approx(1.)


def test_actual_portrait_field_projects_all_vertices_and_pins_boundaries():
    face = _face()
    p = np.asarray(face["landmarks"])*[519, 479]
    field = audit.probe(520, 480, [{"face": face, "params": {"v_face": 52., "eye_width": 26.}}])
    q, error = audit.project(field, p)
    assert len(q) == 478 and error < .002
    assert audit.proportions(p, q)["movement"] > .5
    result = audit.boundary(field, [p], [True])
    assert result["frame_edge"] == result["folded_cells"] == 0
    assert result["distant"] < 3.


def test_mesh_includes_both_iris_rings_and_no_out_of_bounds_indices():
    indices = audit.triangles()
    assert indices.shape[1] == 3
    assert set(np.unique(indices)) == set(range(478))
    assert np.count_nonzero(indices == 468) == 4
    assert np.count_nonzero(indices == 473) == 4


def test_geometry_batch_deduplicates_by_content_and_rejects_ambiguous_names(tmp_path):
    other = tmp_path/"other"
    other.mkdir()
    first = tmp_path/"sample.jpg"
    first.write_bytes(b"one")
    repeated = tmp_path/"another.jpg"
    repeated.write_bytes(first.read_bytes())
    assert audit._sources([first, repeated]) == [first.resolve()]
    second = other/"sample.jpg"
    second.write_bytes(b"two")
    with pytest.raises(ValueError, match="file stem"):
        audit._sources([first, second])
