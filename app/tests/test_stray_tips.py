"""Tests for short outer hairs and confounders with the same centre peak."""
import numpy as np
import pytest

from qingying import engine, segmentation, stray_auto, stray_lines, stray_tips
from tests.test_stray_auto import face, scene


def _tiny(monkeypatch, sign, length=30, kind='curve', contrast=14.):
    doc, rgb, _, stack = scene(kind='none')
    y, x = np.indices(rgb.shape[:2], np.float32)
    bg = stack[..., 0] > 127
    clean = rgb.copy()
    base = .535+.03*np.sin(.023*x)
    base += np.random.default_rng(42).normal(0., .45/255., x.shape).astype(np.float32)
    clean[bg] = base[bg, None]
    t = (x-(538. if kind == 'far' else 476.))/length
    bending = (0. if kind == 'wire' else 1.42)*np.sin(np.pi*np.clip(t, 0, 1))
    axis = 270.+t*.21*length+bending
    delta = sign*np.exp(-.5*((y-axis)/.74)**2)*(t >= 0)*(t <= 1)
    if kind == 'step':
        delta += (y > axis)*1.7
    if kind == 'weave':
        delta += (abs(y-axis) > 2)*np.sin((x+y)*1.2)
    src = clean-delta[..., None]*(contrast/255.)
    core = (t >= .12) & (t <= .87) & (abs(y-axis) < .6)
    if kind == 'clip':
        stack[:, 478:493] = [0, 0, 0, 0, 0, 255]
    doc.rgb = engine.srgb_to_linear(src)
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    return doc, src, clean, core, axis


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('length,contrast', [(19, 14.), (26, 8.), (33, 14.)])
def test_short_weak_exit_is_local_and_uses_the_tip_gate(monkeypatch, sign, length, contrast):
    doc, src, clean, core, axis = _tiny(monkeypatch, sign, length, contrast=contrast)
    out = engine.render(doc, {'hair_stray_background': 100}, portrait_state={'face': face()})
    assert abs(out[core]-clean[core]).mean() < .18*abs(src[core]-clean[core]).mean()
    off = abs(np.arange(len(axis))[:, None]-axis) > 6.
    np.testing.assert_allclose(out[off], src[off], atol=2.e-5)
    monkeypatch.setattr(stray_tips, 'exposed', lambda *a: None)
    assert stray_auto.apply(doc, src, face(), 100) is src


@pytest.mark.parametrize('kind', ['far', 'wire', 'step', 'weave', 'clip'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_nearby_contrast_alone_is_insufficient(monkeypatch, kind, sign):
    doc, src, *_ = _tiny(monkeypatch, sign, kind=kind)
    assert stray_auto.apply(doc, src, face(), 100) is src


def test_interpolation_cannot_promote_a_sparse_trace(monkeypatch):
    # A sparse arc passes the short test. Its chord remains too
    # small for the long test, even after the path has been interpolated.
    t = np.linspace(0., 3.45, 31, dtype=np.float32)
    x, y = 40.+11.*np.cos(t), 30.+11.*np.sin(t)
    peaks = (x, y, x, y, x, y, np.ones_like(x))
    monkeypatch.setattr(stray_lines, '_peaks', lambda *a: peaks)
    monkeypatch.setattr(stray_lines, '_links', lambda *a: None)
    monkeypatch.setattr(stray_lines, '_chains', lambda _: [np.arange(len(t))])
    field = np.ones((64, 80), bool)
    xy, _, supported = next(stray_lines.measured_traces(field, field, 17.))
    assert len(xy) == 38
    assert supported == pytest.approx(22.*np.sin(3.45/2)/.63)
    assert not list(stray_lines.trace(field, field, 36.))
