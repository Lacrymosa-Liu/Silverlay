"""Photometric and ownership invariants for the source-space lustre branch."""
import cv2
import numpy as np
import pytest

from qingying.hair_ribbons import relief


def _lock(curved=False):
    y, x = np.indices((300, 320), np.float32)
    if curved:
        radius = np.hypot(x - 160., y - 150.)
        offset = radius - 67.
        tx = (150. - y) / np.maximum(radius, 1.)
        ty = (x - 160.) / np.maximum(radius, 1.)
    else:
        offset = x - 160.
        tx, ty = np.zeros_like(x), np.ones_like(y)
    band = np.exp(-.5 * (offset / 8.5)**2)
    return [24. + 17. * band, np.ones_like(x), tx, ty,
            np.ones_like(x), band, np.zeros_like(y), 280.]


@pytest.mark.parametrize("curved", [False, True])
def test_coherent_highlights_and_recesses_survive_downsampling(curved):
    args = _lock(curved)
    for plane in args[:-1]:
        plane.flags.writeable = False
    result = relief(*args)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    assert result.shape == args[0].shape
    assert np.percentile(result[args[5] > .9], 10) > 8.
    assert -3.81 <= result.min() < -1. and result.max() <= 13.01
    preview = cv2.resize(result, (40, 38), interpolation=cv2.INTER_AREA)
    assert preview.max() > 8.
    assert abs(result[0, 0]) < .01
    # Tangent sign is arbitrary, even from pixel to pixel.
    sign = np.where(np.indices(result.shape).sum(0) % 2, -1., 1.).astype(np.float32)
    args[2] = args[2] * sign
    args[3] = args[3] * sign
    np.testing.assert_allclose(relief(*args), result, atol=1.e-5)


def test_short_interruption_and_cross_lock_reflection():
    args = _lock()
    args[0][148:152] = 24.
    assert relief(*args)[150, 160] > 8.
    args = _lock()
    args[2], args[3] = args[3], args[2]
    assert relief(*args)[150, 160] > 8.


@pytest.mark.parametrize("index,value", [(1, 0.), (4, 0.), (5, 0.), (6, 1.), (0, 34.)])
def test_no_light_without_supported_fibres_and_a_real_reflection(index, value):
    args = _lock()
    args[index].fill(value)
    assert not relief(*args).any()


def test_invalid_neighbours_do_not_supply_colour_or_light():
    args = _lock()
    args[1][:, :154] = 0.
    args[6][:, 183:] = 1.
    invalid = (args[1] == 0.) | (args[6] == 1.)
    first = relief(*args)
    assert first.max() > 1. and not first[invalid].any()
    for i in (0, 2, 3, 4, 5):
        args[i][invalid] = 100. if i == 0 else 1.
    np.testing.assert_array_equal(relief(*args), first)


def test_no_boost_to_pinpoints_clipped_rims_or_deep_roots():
    args = _lock()
    args[0].fill(20.)
    args[0][150, 160] = 60.
    args[5].fill(0.)
    args[5][150, 160] = 1.
    assert np.max(abs(relief(*args))) < .1
    args = _lock()
    args[0][100:115] = 99.
    args[0][175:190] = 2.
    result = relief(*args)
    assert not result[100:115].any() and not result[175:190].any()


def test_one_sided_backlight_does_not_generate_a_second_rim():
    args = _lock()
    args[0][:, :160] = 14.
    args[0][:, 160:] = 68.
    args[5][:, :160] = 0.
    args[5][:, 160:] = 1.
    assert abs(relief(*args)).max() < .1
