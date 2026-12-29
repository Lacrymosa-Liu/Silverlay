"""Short, rooted strands need independent evidence on a garment."""
import cv2
import numpy as np
import pytest

from qingying import engine, stray_lines, stray_textile
from tests.test_stray_skin import _scene


@pytest.mark.parametrize('sign', [1., -1.])
@pytest.mark.parametrize('mode', ['rooted', 'detached', 'trim', 'thread', 'accessory', 'alpha'])
def test_render_short_rooted_tip_only(monkeypatch, sign, mode):
    _, face, _, clean, _, stack = _scene(monkeypatch, 'cloth')
    y, x = np.indices(clean.shape[:2], np.float32)
    t = y-(664 if mode == 'detached' else 632)
    across = x-203.
    if mode != 'trim':
        across -= .012*(t-7.)**2
    delta = ((t >= 0.) & (t < 23.))*np.exp(-.5*(across/.86)**2)
    core = (t > 6) & (t < 18) & (delta > .6)
    color = [1., .05, 1.] if mode == 'thread' else [1., 1., 1.]
    image = clean-sign*.09*delta[..., None]*np.float32(color)
    doc = engine.Document('', engine.srgb_to_linear(image))
    if mode == 'accessory':
        stack[640:645, 185:220] = [0, 0, 0, 0, 0, 255]
    if mode == 'alpha':
        doc.alpha = np.ones(core.shape, np.float32)
        doc.alpha[641:644] = .8
    out = engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})
    if mode == 'rooted':
        assert np.mean(abs(out[core]-clean[core])) < .004
        np.testing.assert_allclose(out[abs(across) > 5.], image[abs(across) > 5.], atol=2e-5)
    else:
        np.testing.assert_allclose(out, image, atol=2e-5)


@pytest.mark.parametrize('sign', [1., -1.])
def test_two_close_filaments_differ_from_a_repeating_weave(sign):
    y, x = np.indices((130, 100), np.float32)
    axis = 41.+.003*(y-60.)**2
    track = np.column_stack((axis[21:106, 0], y[21:106, 0]))

    def scene(positions):
        deviation = sum((1.6 if d else 1.)*np.exp(-.5*((x-axis-d)/.93)**2)
                        for d in positions)
        return 128.-sign*16.*deviation

    pair = scene([0., 6.])
    assert stray_lines.profile(pair, track, sign) is None
    profile = stray_textile.compact(pair, track, sign)
    assert profile is not None and .7 < profile.sigma < 1.25
    assert profile.reliable.mean() > .9
    assert stray_textile.compact(scene([-12., -6., 0., 6., 12.]), track, sign) is None
    wide = cv2.GaussianBlur(pair, (15, 15), 2.6)
    assert stray_textile.compact(wide, track, sign) is None
