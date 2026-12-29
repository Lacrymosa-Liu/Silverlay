"""Subpixel tracing tests with known clean luminance and independent paths."""

import numpy as np
import pytest

from qingying import stray_lines


def _scene():
    y, x = np.mgrid[:256, :310].astype(np.float32)
    arc = 119+38*np.sin((x-8)/85)
    diagonal = 38+.623*x
    span = (x > 21) & (x < 287)
    clean = 165+x*.034+y*.003
    grain = np.random.default_rng(75).normal(0., 1.07, x.shape).astype(np.float32)
    fine = np.exp(-.5*((y-arc)/.6)**2)*span
    coarse = np.exp(-.5*((y-diagonal)/1.1)**2)*span
    return clean, grain, fine, coarse


def _detect(gray, domain=None):
    if domain is None:
        domain = np.ones(gray.shape, bool)
    return [p for q, s in stray_lines.trace(gray, domain, 38.)
            if (p := stray_lines.profile(gray, q, s)) is not None]


@pytest.mark.parametrize("sign", [1, -1])
def test_faint_fractional_curve_is_continuous_in_both_polarities(sign):
    clean, grain, fine, _ = _scene()
    gray = clean + grain - sign*7*fine
    saved = gray.copy()
    line, = _detect(gray)
    np.testing.assert_array_equal(gray, saved)
    assert line.sign == sign
    x, y = line.points.T
    assert np.ptp(x) > 245
    assert np.percentile(abs(y-119-38*np.sin((x-8)/85)), 95) < .5
    assert line.reliable.mean() > .9
    assert .4 < line.sigma < 1.05


@pytest.mark.parametrize("sign", [1, -1])
def test_junction_follows_tangents_and_discards_opposite_halo(sign):
    clean, grain, fine, coarse = _scene()
    lines = _detect(clean + grain - 28*fine - sign*24*coarse)
    assert len(lines) == 2
    arc, diagonal = sorted(lines, key=lambda p: p.sigma)
    assert arc.sign == 1 and diagonal.sign == sign
    for line in lines:
        x, y = line.points.T
        expected = (119+38*np.sin((x-8)/85)) if line is arc else (38+.623*x)
        assert np.ptp(x) > 250
        assert np.percentile(abs(y-expected), 95) < .6


def test_gap_in_permission_cannot_be_inferred_as_a_junction():
    clean, grain, fine, _ = _scene()
    allowed = np.ones(fine.shape, bool)
    allowed[:, 151:156] = False
    paths = _detect(clean + grain - 18*fine, allowed)
    assert paths
    for line in paths:
        x = line.points[:, 0]
        assert x.max() < 151 or x.min() >= 155.5


def test_step_noise_flat_and_tiny_regions_supply_no_curve():
    clean, grain, _, _ = _scene()
    y, x = np.indices(clean.shape)
    step = (y > 119+38*np.sin((x-8)/85)).astype(np.float32)
    for gray in [clean + 30*step, clean+grain, np.ones_like(clean), clean[:10]]:
        assert not _detect(gray)
    assert not _detect(clean, np.zeros(clean.shape, bool))


@pytest.mark.parametrize('angle', [0., 13., 45., 81., 121., 164.])
@pytest.mark.parametrize('sign', [1., -1.])
def test_narrow_signed_window_does_not_follow_the_opposite_slope(angle, sign):
    y, x = np.indices((171, 186), np.float32)
    a = np.deg2rad(angle)
    u = (x-93.)*np.cos(a)+(y-85.)*np.sin(a)
    t = -(x-93.)*np.sin(a)+(y-85.)*np.cos(a)
    d = u-.002*t*t
    base = 96.+.04*x+.03*y+28.*(1.+np.tanh((d-5.)/1.65))
    grain = np.random.default_rng(2029).normal(0., 1.15, x.shape)
    image = np.float32(base+grain-sign*9.*np.exp(-.5*(d/.64)**2)*(abs(t) < 23.))
    domain = abs(t) < 26.

    def longest(expected):
        counts = []
        for q, s, _ in stray_lines.measured_traces(image, domain, 19., fine_sign=expected):
            assert s == expected
            i, j = np.rint(q).astype(int).T
            assert domain[j, i].all()
            counts.append(np.sum((abs(d[j, i]) < 1.) & (abs(t[j, i]) < 21.)))
        return max(counts, default=0)

    assert longest(sign) >= 38
    assert longest(-sign) < 6


def test_narrow_search_requires_known_polarity():
    field = np.ones((48, 48), np.float32)
    with pytest.raises(ValueError):
        list(stray_lines.measured_traces(field, field > 0, 19., fine_sign=0.))
