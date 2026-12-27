import copy

import cv2
import numpy as np
import pytest

from qingying.geometry import FACE_KEYS, apply_geometry


def sample_face():
    points = np.full((478, 2), .5, dtype=np.float32)
    oval = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397,
            365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172,
            58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
    for index, angle in zip(oval, np.linspace(-np.pi/2, 3*np.pi/2, len(oval), endpoint=False)):
        points[index] = [.5 + .23*np.cos(angle), .5 + .32*np.sin(angle)]
    positions = {33:(.35,.4),133:(.45,.4),362:(.55,.4),263:(.65,.4),
                 159:(.4,.38),145:(.4,.42),386:(.6,.38),374:(.6,.42),
                 98:(.46,.53),327:(.54,.53),168:(.5,.43),4:(.5,.54),
                 61:(.42,.64),291:(.58,.64),0:(.5,.62),17:(.5,.67),13:(.5,.632),14:(.5,.655),
                 10:(.5,.18),152:(.5,.82),234:(.27,.5),454:(.73,.5)}
    for index, value in positions.items():
        points[index] = value
    return {"landmarks": points.tolist(), "bbox": [.27,.18,.46,.64], "face_count": 1}


def grid(height=200, width=240):
    y, x = np.meshgrid(np.linspace(0,1,height,dtype=np.float32), np.linspace(0,1,width,dtype=np.float32), indexing="ij")
    return np.stack([x,y,.5+.25*np.sin(x*25)*np.cos(y*25)],axis=2)


def stroke(mode="push", start=(.5,.5), end=(.58,.5), radius=.2, strength=1):
    return {"mode":mode,"start":list(start),"end":list(end),"radius":radius,"strength":strength}


def test_zero_settings_are_strict_identity_and_independent():
    source = grid()
    alpha = source[...,0].copy()
    result, result_alpha = apply_geometry(source, None, {}, [], alpha)
    np.testing.assert_array_equal(result, source)
    np.testing.assert_array_equal(result_alpha, alpha)
    assert not np.shares_memory(result, source)
    assert not np.shares_memory(result_alpha, alpha)


@pytest.mark.parametrize("key", FACE_KEYS)
def test_every_face_control_changes_pixels_locally(key):
    source = grid()
    original = source.copy()
    face = sample_face()
    face_copy = copy.deepcopy(face)
    result, alpha = apply_geometry(source, face, {key:70})
    assert alpha is None
    assert np.max(np.abs(result-source)) > 1e-4, key
    np.testing.assert_array_equal(result[:8], source[:8])
    np.testing.assert_array_equal(result[-8:], source[-8:])
    np.testing.assert_array_equal(result[:,:8], source[:,:8])
    np.testing.assert_array_equal(result[:,-8:], source[:,-8:])
    np.testing.assert_array_equal(source, original)
    assert face == face_copy
    assert np.isfinite(result).all() and result.dtype == np.float32


def test_manual_push_moves_in_requested_direction_without_a_face():
    source = grid()
    result, _ = apply_geometry(source, None, {}, [stroke()])
    # Pushing to the right fetches pixels from the left around the brush center.
    assert result[100,130,0] < source[100,130,0] - .01
    np.testing.assert_array_equal(result[:50], source[:50])
    np.testing.assert_array_equal(source, grid())


@pytest.mark.parametrize("mode", ["grow","shrink"])
def test_manual_radial_tools_actually_deform(mode):
    source = grid()
    result, _ = apply_geometry(source, None, {}, [stroke(mode=mode)])
    assert np.max(np.abs(result-source)) > .002
    np.testing.assert_array_equal(result[:30], source[:30])


def test_alpha_uses_same_geometry_and_premultiplication():
    source = grid()
    alpha = source[...,0].copy()
    original_alpha = alpha.copy()
    result, changed_alpha = apply_geometry(source, None, {}, [stroke()], alpha)
    no_alpha, _ = apply_geometry(source, None, {}, [stroke()])
    # Alpha interpolation exactly matches the corresponding unpremultiplied
    # coordinate ramp; RGB is premultiplied for compositing correctness.
    np.testing.assert_allclose(changed_alpha, no_alpha[...,0], atol=1e-7)
    np.testing.assert_array_equal(alpha, original_alpha)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:20], source[:20])


def test_image_edges_stay_fixed_even_with_edge_brush():
    source = grid()
    result, _ = apply_geometry(source, None, {}, [stroke(start=(0,.5),end=(.1,.5))])
    for actual, expected in [(result[0],source[0]),(result[-1],source[-1]),(result[:,0],source[:,0]),(result[:,-1],source[:,-1])]:
        np.testing.assert_array_equal(actual,expected)
    assert np.max(np.abs(result-source)) > .001


def test_recipe_replay_and_undo_are_deterministic():
    source = grid()
    face = sample_face()
    params = {"face_slim":30,"eye_size":20,"mouth_width":-15}
    operations = [stroke(),stroke("grow",start=(.35,.65),radius=.1,strength=.5)]
    first, _ = apply_geometry(source,face,params,operations)
    replay, _ = apply_geometry(source,face,copy.deepcopy(params),copy.deepcopy(operations))
    np.testing.assert_array_equal(first,replay)
    restored, _ = apply_geometry(source,face,{},[])
    np.testing.assert_array_equal(restored,source)


def test_multiple_resolutions_have_matching_normalized_geometry():
    face = sample_face()
    params = {"face_slim":40,"eye_size":35,"nose_width":-20,"chin_length":20}
    small, _ = apply_geometry(grid(160,192),face,params,[stroke(strength=.4)])
    large, _ = apply_geometry(grid(320,384),face,params,[stroke(strength=.4)])
    reduced = cv2.resize(large,(192,160),interpolation=cv2.INTER_AREA)
    assert float(np.mean(np.abs(reduced-small))) < .004


def test_overlapping_strokes_stay_finite_and_do_not_fold_ramps():
    source = grid()
    result, _ = apply_geometry(source,None,{},[stroke() for _ in range(50)])
    assert np.isfinite(result).all()
    assert float(np.diff(result[...,0],axis=1).min()) > -1e-6
    assert float(np.diff(result[...,1],axis=0).min()) > -1e-6


@pytest.mark.parametrize("params,face,operations", [
    ({"eye_size":20},None,[]),
    ({"face_width":101},sample_face(),[]),
    ({"face_slim":-1},sample_face(),[]),
    ({"nose_width":float("nan")},sample_face(),[]),
    ({},None,[stroke(radius=.4)]),
    ({},None,[stroke(strength=float("inf"))]),
    ({},None,[stroke(start=(-.1,.5))]),
    ({},None,[stroke(mode="unknown")]),
])
def test_invalid_state_rejected(params,face,operations):
    with pytest.raises(ValueError):
        apply_geometry(grid(),face,params,operations)
