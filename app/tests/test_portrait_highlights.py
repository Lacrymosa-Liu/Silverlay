"""Clipped highlights should roll off, without greying or reversing controls."""
import cv2
import numpy as np
import pytest

from qingying import portrait_features


def _source():
    rgb = np.full((181, 181, 3), (.91, .69, .55), np.float32)
    # A clipped glint, a bright shoulder and ordinary warm skin.
    for x, peak in zip((45, 90, 135), ((1., 1., 1.), (.96, .95, .94), (.91, .86, .82))):
        cv2.circle(rgb, (x, 90), 6, peak, -1)
    return rgb, np.ones(rgb.shape[:2], np.float32)


@pytest.mark.parametrize("style", [
    dict(skin_even=.01),
    dict(skin_even=41., skin_sculpt=50., skin_uniform=57.),
])
def test_v3_shine_removal_preserves_specular_peak_and_strength_order(style):
    rgb, mask = _source()
    source = rgb.copy()
    levels = (0., .001, 4., 8., 12., 18., 25., 50., 75., 100.)
    samples = []
    for amount in levels:
        opts = dict(style, skin_algorithm_version=3, skin_shine=amount)
        out = portrait_features.apply_features(rgb, mask, None, opts)
        samples.append(cv2.cvtColor(out, cv2.COLOR_RGB2Lab)[90, (45, 90, 135)])
    light = np.array(samples)[..., 0]
    # Allow one Lab lookup-table step, but no lightening as the dial turns.
    assert np.max(np.diff(light, axis=0)) < .18
    assert np.all(light[0] - light[-1] > 1.5)
    assert np.all(light[:, 0] > light[:, 1] + 3.)
    assert 95. < light[-1, 0] < 98.
    assert light[0, 2] - light[-1, 2] > 7.
    assert 1. < np.linalg.norm(samples[-1][0, 1:]) < 6.
    np.testing.assert_array_equal(rgb, source)


def test_only_bright_near_neutral_skin_that_darkened_is_limited():
    original = np.array([[[99., 1., 1.], [100., 0., 0.], [90., 24., 15.],
                          [99., 0., 0.], [81., 2., 3.], [99., 0., 0.]]], np.float32)
    lab = original + np.array([-10., 4., 6.], np.float32)
    lab[0, 3, 0] = 100.
    lab[0, 5, 0] = 99.
    mask = np.ones(lab.shape[:2], np.float32)
    mask[0, 1] = 0.
    previous = lab.copy()
    portrait_features._protect_reflections(lab, original, mask, .5)
    np.testing.assert_array_equal(lab[:, 1:], previous[:, 1:])
    ratio = (lab - original)[0, 0] / (previous - original)[0, 0]
    assert 0. < ratio[0] < .4
    np.testing.assert_allclose(ratio, ratio[0], atol=1e-5)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_erased_edit_and_older_recipes_keep_their_paths(monkeypatch, version):
    rgb, mask = _source()
    mask[:, :70] = 0.
    params = dict(skin_algorithm_version=version, skin_even=55., skin_shine=70.)
    actual = portrait_features.apply_features(rgb, mask, None, params)
    np.testing.assert_array_equal(actual[:, :70], rgb[:, :70])
    monkeypatch.setattr(portrait_features, "_protect_reflections", lambda *_: None)
    plain = portrait_features.apply_features(rgb, mask, None, params)
    if version < 3:
        np.testing.assert_array_equal(actual, plain)
    else:
        assert actual[90, 90, 1] > plain[90, 90, 1] + .01
        np.testing.assert_array_equal(actual[120:], plain[120:])
