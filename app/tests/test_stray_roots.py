"""Keep real roots even when the segmentation misses a small parting."""
import numpy as np
import pytest

from qingying import stray_auto


def _trace(sign):
    y, x = np.indices((110, 175), np.float32)
    gray = 130. - sign*17.*np.exp(-.5*((y-55.)/.92)**2)
    points = np.zeros((132, 8), np.float32)
    points[:, 0] = np.arange(20, 152)
    points[:, 1:] = [55., 0., 1., 17., 3., sign, 1.]
    return x, y, gray, points


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('kind', ['step', 'veil', 'tuft', 'both'])
def test_stop_before_overlapping_hair_without_cutting_the_open_tip(sign, reverse, kind):
    x, y, gray, p = _trace(sign)
    distance = np.minimum(x-16., 158.-x) if kind == 'both' else x-16.
    if kind == 'veil':
        gray[x < 43.] -= sign*10.
        gray[(x < 43.) & (y < 49.)] -= sign*20.
    elif kind == 'tuft':
        gray[(x < 43.) & (y < 49.)] -= sign*34.
        gray[(x < 43.) & (y == 55.)] -= sign*44.
    else:
        gray[(x < 43.) & (y < 54.)] -= sign*28.
        if kind == 'both':
            gray[(x > 135.) & (y > 55.)] -= sign*32.
    stray_auto._stop_at_lock(gray, distance, 370., p[::-1] if reverse else p)
    np.testing.assert_array_equal(p[:18, 7], 0.)
    assert np.all(np.diff(p[:36, 7]) >= 0.)
    assert ((p[:36, 7] > 0.) & (p[:36, 7] < 1.)).sum() >= 3
    np.testing.assert_array_equal(p[36:-30, 7], 1.)
    np.testing.assert_array_equal(p[-10:, 7], 0. if kind == 'both' else 1.)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind', ['far-edge', 'gradient', 'brick', 'drift', 'crossing', 'distant', 'short'])
def test_clean_exposed_fibres_keep_the_original_tip_weights(sign, kind):
    x, y, gray, p = _trace(sign)
    distance = np.minimum(x-16., 158.-x)
    if kind == 'far-edge':
        gray[y < 49.] -= sign*40.
    elif kind == 'gradient':
        gray += .24*x+.42*y
    elif kind == 'brick':
        gray += 19.*np.sin(.21*x)
        gray[(y < 54.) & (x < 34.)] -= sign*28.
    elif kind == 'drift':
        gray[x < 48.] -= sign*20.
        gray[(x < 48.) & (y < 49.)] -= sign*12.
    elif kind == 'crossing':
        gray[(x == 23.) | (x == 24.) | (abs(x-80) < 5.)] -= sign*34.
    else:
        gray[y < 54.] -= sign*27.
        if kind == 'short':
            p = p[:10]
        else:
            distance.fill(90.)
    p[:, 7] = np.linspace(.12, .92, len(p))
    original = p.copy()
    stray_auto._stop_at_lock(gray, distance, 370., p)
    np.testing.assert_array_equal(p, original)
