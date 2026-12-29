"""A weak ponytail must be confirmed twice and may not become a donor."""
import numpy as np
import pytest

from qingying import body_skin, engine, segmentation, stray_auto, stray_contour
from tests.test_stray_auto import face, scene


def _tail(monkeypatch, sign=1.):
    doc, rgb, _, stack = scene(kind='none')
    y, x = np.indices(rgb.shape[:2], np.float32)
    weak = (x >= 505) & (x < 531) & (y > 379) & (y < 505)
    stack[weak] = [164, 80, 3, 3, 3, 2]
    rgb[weak] = .075
    axis = 537.+19.*np.sin((y-411.)*np.pi/88.)
    active = (y >= 411) & (y < 499)
    rgb -= ((active*sign*23./255.)*np.exp(-.5*((x-axis)/.9)**2))[..., None]
    core = (abs(x-axis) < .7) & (y > 430) & (y < 489)
    local = np.zeros((*weak.shape, 2), np.float32)
    local[..., 1] = stack[..., 1] > 140
    local[weak, 1] = .92
    local[..., 0] = 1.-local[..., 1]
    doc.rgb = engine.srgb_to_linear(rgb)
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    return doc, rgb, stack, local, weak, core


@pytest.mark.parametrize('sign', [1., -1.])
def test_recheck_only_opens_the_exterior(monkeypatch, sign):
    doc, src, stack, local, weak, core = _tail(monkeypatch, sign)
    original, _, _ = stray_auto._support(stack, face(), (), None)
    assert not original[core].any() and original[weak].any()
    monkeypatch.setattr(stray_contour, '_local', lambda *a: local)
    domain, _, _ = stray_auto._support(stack, face(), (), None, source=doc)
    assert domain[core].all() and not domain[weak].any()
    modified = engine.render(doc, {'hair_stray_background': 100}, portrait_state={'face': face()})
    np.testing.assert_allclose(src[weak], modified[weak], atol=2.e-5)
    assert np.mean(abs(modified[core]-.82)) < .12*np.mean(abs(src[core]-.82))


@pytest.mark.parametrize('mode', ['crown', 'tail', 'background', 'alpha', 'hand', 'other', 'jewel'])
def test_a_recheck_cannot_override_a_veto(monkeypatch, mode):
    doc, src, stack, local, weak, core = _tail(monkeypatch)
    monkeypatch.setattr(stray_contour, '_local', lambda *a: local)
    hands, others = (), ()
    if mode == 'crown':
        local[~weak, 1] = 0.
    if mode == 'tail':
        local[weak, 1] = .4
    if mode == 'background':
        local[core, 0] = .25
    if mode == 'alpha':
        doc.alpha = np.float32(~core)
    if mode == 'hand':
        hands = (np.float32([[.82, .65], [.94, .65], [.94, .81], [.82, .81]]),)
    if mode == 'other':
        others = ((.81, .62, .15, .19),)
    if mode == 'jewel':
        stack[core] = [227, 0, 0, 0, 0, 28]
    support = stray_auto._support(stack, face(), others, doc.alpha, hands, doc)
    assert not support[0][core].any()


@pytest.mark.parametrize('failure', ['missing', 'nan', 'shape'])
def test_optional_view_failure_keeps_original_domain(monkeypatch, failure):
    doc, _, stack, *_ = _tail(monkeypatch)
    calls = []

    def failed(image):
        calls.append(image.shape)
        if failure == 'missing':
            raise RuntimeError('local segmentation failed')
        if failure == 'shape':
            return np.zeros((32, 32, 2), np.float32)
        return np.full((640, 640, 6), np.nan, np.float32)

    monkeypatch.setattr(body_skin, '_segment', failed)
    baseline = stray_auto._support(stack, face(), (), None)
    actual = stray_auto._support(stack, face(), (), None, source=doc)
    for a, b in zip(baseline, actual):
        np.testing.assert_array_equal(a, b)
    assert calls == [(640, 640, 3)]
    stack[stack[..., 1] == 80] = [255, 0, 0, 0, 0, 0]
    stray_auto._support(stack, face(), (), None, source=doc)
    assert len(calls) == 1
