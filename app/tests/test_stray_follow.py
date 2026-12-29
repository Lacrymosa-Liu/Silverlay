"""A strong continuation may cross another strand, never a material veto."""

import cv2
import numpy as np
import pytest

from qingying import stray_follow, stray_lines


def _tail(case, sign):
    y, x = np.indices((86, 142), np.float32)
    domain = np.ones(x.shape, bool)
    guide = np.column_stack([x[0, 8:51], np.full(43, 42., np.float32)])
    noise = np.random.default_rng(13).normal(0., 1.25, x.shape).astype(np.float32)
    gray = 132.+noise
    bend = 42.+.006*np.maximum(0., x-50.)**2
    onset = x > 50
    gray -= sign*12.*np.exp(-.5*((y-42.)/.84)**2)*~onset
    if case == 'crease':
        gray -= sign*20.*np.exp(-.5*((y-bend)/4.)**2)*onset
    elif case == 'step':
        gray -= sign*22.*(y >= bend)*onset
    elif case == 'weave':
        gray -= sign*11.*np.cos(.64*(y-42.)+.04*(x-50.))*onset
    elif case == 'pores':
        gray += cv2.GaussianBlur(noise, (7, 7), .8)*4.
    else:
        if case == 'gap':
            onset = x > 62.
        amplitude = -17. if case == 'reverse' else 12.
        gray -= sign*amplitude*np.exp(-.5*((y-bend)/.84)**2)*onset
        if case == 'cross':
            gray -= sign*30.*np.exp(-.5*((y-45.+.93*(x-73.))/.75)**2)
        if case == 'veto':
            domain[:, 76] = False
    line = stray_lines.profile(gray, guide, sign)
    assert line is not None
    return [(q, reliable) for direction, q, _, reliable in
            stray_follow.follow(gray, domain, line, 1., 68) if direction == 1]


@pytest.mark.parametrize('sign', [-1., 1.])
def test_track_fainter_curve_past_a_stronger_crossing(sign):
    [(q, support)] = _tail('cross', sign)
    assert len(q) > 55 and support.mean() > .7
    expected = 42.+.006*(q[:, 0]-50.)**2
    assert np.percentile(abs(q[:, 1]-expected), 90) < .6


@pytest.mark.parametrize('case', ['crease', 'step', 'pores', 'weave', 'gap', 'reverse'])
@pytest.mark.parametrize('sign', [-1., 1.])
def test_do_not_turn_into_texture_or_restart_after_a_gap(case, sign):
    assert not _tail(case, sign)


def test_a_single_protected_column_breaks_the_trace():
    [(q, _)] = _tail('veto', 1.)
    assert 68 < q[:, 0].max() < 76
