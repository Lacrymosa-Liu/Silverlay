"""A narrow signed search must not become general permission to edit skin."""
import numpy as np
import pytest

from qingying import engine, stray_detail, stray_skin, stray_wisp
from tests.test_stray_skin import _scene


@pytest.mark.parametrize('sign', [1., -1.])
@pytest.mark.parametrize('mode', [
    'open', 'alone', 'opposite', 'barrier', 'uncertain', 'accessory', 'alpha', 'thick', 'fringe',
])
def test_temple_requires_independent_strand_and_skin_on_both_sides(monkeypatch, sign, mode):
    _, face, _, clean, _, stack = _scene(monkeypatch)
    y, x = np.indices(clean.shape[:2], np.float32)
    skin = (x >= 420) & (x < 548) & (y >= 87) & (y < 227)
    stack[skin] = [0, 0, 0, 255, 0, 0]
    clean[skin] = [.65, .50, .43]
    lock = (x >= 548) & (x < 568) & (y >= 105) & (y < 226)
    stack[lock] = [0, 255, 0, 0, 0, 0]
    clean[lock] = [.18, .11, .06]
    long = ((y >= 99) & (y < 210))*np.exp(-.5*((x-511.-.00083*(y-169.)**2)/.92)**2)
    t = y-154.
    across = x-526.-.006*t*t
    sigma = 3. if mode == 'thick' else .79
    short = (abs(t) < 16.)*np.exp(-.5*(across/sigma)**2)
    if mode == 'alone':
        long *= 0
    if mode == 'opposite':
        long *= -1
    if mode == 'barrier':
        stack[(x == 519) & (y < 221)] = [0, 0, 0, 0, 0, 255]
    if mode == 'uncertain':
        stack[skin & (x > 519)] = [0, 80, 45, 130, 0, 0]
    if mode == 'accessory':
        stack[abs(t) < 3] = [0, 0, 0, 0, 0, 255]
    if mode == 'fringe':
        short += sum((abs(t) < 28.)*np.exp(-.5*((across-k)/.8)**2) for k in [-20, -10, -5, 5, 10])
    image = clean-sign*(.125*long+.056*short)[..., None]
    doc = engine.Document('', engine.srgb_to_linear(image))
    if mode == 'alpha':
        doc.alpha = np.ones(t.shape, np.float32)
        doc.alpha[abs(t) < 3] = .5

    def render():
        return engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})

    core = (abs(across) < .6) & (abs(t) < 11)
    out = render()
    np.testing.assert_allclose(out[lock], image[lock], atol=2e-5)
    if mode == 'open':
        assert np.mean(abs(out[core]-clean[core])) < .003
        monkeypatch.setattr(stray_wisp, 'nearby', lambda *args: ())
        np.testing.assert_allclose(render()[core], image[core], atol=2e-5)
    else:
        np.testing.assert_allclose(out[core], image[core], atol=2e-5)


def test_existing_continuations_win_even_when_a_new_trace_is_longer():
    t = np.arange(55, dtype=np.float32)
    q = np.column_stack((t+12., t+10.))

    def path(points):
        return stray_skin._Path(points, np.ones(len(points)), 2., 1., 2)

    prior = (path(q[3:23]), path(q[21:-2]))
    cross = path(np.column_stack((t+12., 65.-t)))
    additions = list(stray_detail.distinct([path(q), cross], (90, 90), existing=prior))
    assert additions == [cross]
