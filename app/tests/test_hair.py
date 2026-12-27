"""Fine-line reconstruction against known images, not implementation copies."""
import copy

import cv2
import numpy as np
import pytest

from qingying.hair import apply_hair_cleanup


def stroke(points, shape, radius=2.5, strength=1):
    h, w = shape
    return {"points": [[x/(w-1), y/(h-1)] for x, y in points],
            "radius": radius/w, "strength": strength}


def paint_line(image, points, color, thickness=1):
    output = image.copy()
    cv2.polylines(output, [np.asarray(points, np.int32)], False, color, thickness, cv2.LINE_8)
    return output


def test_black_strand_on_light_background_removed_without_quantization():
    clean = np.full((100, 180, 3), [.72123, .83456, .91234], np.float32)
    path = [(90, 18), (90, 82)]
    source = paint_line(clean, path, (.02, .02, .02), 2)
    out = apply_hair_cleanup(source, {"hair_cleanup": [stroke(path, source.shape[:2])]})
    np.testing.assert_allclose(out[20:80, 90], clean[20:80, 90], atol=2e-5)
    np.testing.assert_array_equal(out[:, :80], source[:, :80])
    assert out.dtype == np.float32


def test_light_strand_on_dark_background_and_exact_unmasked_pixels():
    clean = np.full((120, 180, 3), [.05555, .07891, .12456], np.float32)
    path = [(30, 60), (150, 60)]
    source = paint_line(clean, path, (.95, .9, .8), 2)
    before = source.copy()
    out = apply_hair_cleanup(source, {"hair_cleanup": [stroke(path, source.shape[:2])]})
    np.testing.assert_allclose(out[60, 35:145], clean[60, 35:145], atol=2e-5)
    np.testing.assert_array_equal(out[:55], source[:55])
    np.testing.assert_array_equal(out[66:], source[66:])
    np.testing.assert_array_equal(source, before)


def test_curved_continuous_stroke_repairs_between_mouse_samples():
    clean = np.full((160, 200, 3), .6, np.float32)
    path = [(35, 30), (60, 55), (80, 100), (125, 130), (170, 125)]
    source = paint_line(clean, path, (.05, .04, .03), 1)
    out = apply_hair_cleanup(source, {"hair_cleanup": [stroke(path, source.shape[:2], radius=2)]})
    corrupted = np.any(source != clean, axis=2)
    assert float(np.abs(out-clean)[corrupted].mean()) < .001
    # No change to distant textured/image regions: selection stays local.
    np.testing.assert_array_equal(out[:20], source[:20])


def test_textured_background_is_continued_inside_fine_selection_only():
    y, x = np.mgrid[:160, :220].astype(np.float32)
    tone = .45 + .08*np.sin(y/9) + .06*np.cos(x/13) + .12*x/220
    clean = np.stack([tone, tone*.86+.07, tone*.7+.18], -1).astype(np.float32)
    path = [(109, 15), (109, 145)]
    source = paint_line(clean, path, (.02, .015, .01), 1)
    out = apply_hair_cleanup(source, {"hair_cleanup": [stroke(path, source.shape[:2], radius=2)]})
    damaged = np.any(source != clean, axis=2)
    error_before = float(np.abs(source-clean)[damaged].mean())
    error_after = float(np.abs(out-clean)[damaged].mean())
    assert error_after < error_before*.08
    assert error_after < .012
    np.testing.assert_array_equal(out[:, :105], source[:, :105])
    np.testing.assert_array_equal(out[:, 114:], source[:, 114:])


def test_empty_zero_and_partial_strength_have_predictable_behavior():
    source = np.full((100, 180, 3), .55, np.float32)
    path = [(80, 15), (80, 85)]
    source = paint_line(source, path, (.05, .05, .05), 1)
    record = stroke(path, source.shape[:2])
    state = {"hair_cleanup": [record]}
    saved = copy.deepcopy(state)
    full = apply_hair_cleanup(source, state)
    half = apply_hair_cleanup(source, {"hair_cleanup": [{**record, "strength": .5}]})
    zero = apply_hair_cleanup(source, {"hair_cleanup": [{**record, "strength": 0}]})
    np.testing.assert_array_equal(zero, source)
    np.testing.assert_array_equal(apply_hair_cleanup(source, {}), source)
    np.testing.assert_allclose(half, source+(full-source)*.5, atol=6e-8)
    assert state == saved


def test_alpha_and_hidden_rgb_are_preserved_and_not_used_as_donors():
    h, w = 120, 180
    clean = np.full((h, w, 3), [.4, .6, .7], np.float32)
    alpha = np.ones((h, w), np.float32)
    alpha[:, :80] = 0
    alpha[:, 80:83] = .5
    path = [(86, 20), (86, 100)]
    source = paint_line(clean, path, (.01, .01, .01))
    alternate = source.copy()
    source[alpha < 1] = [1, 0, 0]
    alternate[alpha < 1] = [0, 1, 0]
    before_alpha = alpha.copy()
    state = {"hair_cleanup": [stroke(path, (h, w), radius=2.2)]}
    out = apply_hair_cleanup(source, state, alpha)
    other = apply_hair_cleanup(alternate, state, alpha)
    np.testing.assert_array_equal(out[alpha < 1], source[alpha < 1])
    np.testing.assert_array_equal(alpha, before_alpha)
    np.testing.assert_array_equal(out[alpha == 1], other[alpha == 1])
    assert float(out[60, 86].mean()) > .45


def test_preview_and_full_resolution_agree_for_thin_line_on_gradient():
    y, x = np.mgrid[:480, :720].astype(np.float32)
    clean = np.stack([.3+x/1800, .4+y/1600, .6+x/3600], -1)
    path = [(359, 60), (359, 420)]
    source = paint_line(clean, path, (.05, .04, .03), 3)
    state = {"hair_cleanup": [stroke(path, source.shape[:2], radius=5)]}
    full = apply_hair_cleanup(source, state)
    proxy = cv2.resize(source, (360, 240), interpolation=cv2.INTER_AREA)
    small = apply_hair_cleanup(proxy, state)
    reference = cv2.resize(full, (360, 240), interpolation=cv2.INTER_AREA)
    assert float(np.abs(small-reference).mean()) < .0002
    assert float(np.abs(small-reference).max()) < .025


def test_single_dot_edge_stroke_and_repeated_strokes_remain_finite():
    source = np.full((100, 200, 3), .45, np.float32)
    source[50, 100] = 0
    state = {"hair_cleanup": [stroke([(100, 50)], source.shape[:2], radius=1.5),
                              stroke([(0, 0), (2, 15)], source.shape[:2], radius=1),
                              stroke([(100, 50)], source.shape[:2], radius=1.5)]}
    out = apply_hair_cleanup(source, state)
    assert np.isfinite(out).all()
    assert float(out[50, 100].mean()) > .44
    np.testing.assert_array_equal(out[80:], source[80:])


@pytest.mark.parametrize("record", [
    {"points": [], "radius": .001, "strength": 1},
    {"points": [[-.1, .5]], "radius": .001, "strength": 1},
    {"points": [[.5, .5]], "radius": 0, "strength": 1},
    {"points": [[.5, .5]], "radius": .021, "strength": 1},
    {"points": [[.5, .5]], "radius": .001, "strength": float("nan")},
    {"points": [[.5, .5]], "radius": .001, "strength": True},
])
def test_invalid_strokes_are_refused(record):
    with pytest.raises(ValueError):
        apply_hair_cleanup(np.zeros((30, 30, 3), np.float32), {"hair_cleanup": [record]})


def test_stroke_budget_refused_before_processing():
    record = {"points": [[.5, .5]], "radius": .001, "strength": 0}
    with pytest.raises(ValueError):
        apply_hair_cleanup(np.zeros((20, 20, 3), np.float32), {"hair_cleanup": [record]*201})
