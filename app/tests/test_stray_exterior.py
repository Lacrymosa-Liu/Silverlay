"""Whole rendered arcs over structure, imperfect lighting and crossings."""
import numpy as np
import pytest

from qingying import engine, hand_masks, segmentation, stray_auto
from tests.test_stray_auto import face, scene


def _fixture(monkeypatch, kind, sign, amplitude, sigma):
    doc, rgb, _, stack = scene(kind='none')
    y, x = np.indices(rgb.shape[:2], np.float32)
    base = .655+.04*np.sin(x/60)+.035*y/len(y)
    if kind == 'wall':
        base += .095*np.tanh((y-274)/4.)+.03*np.tanh((y-313)/1.9)
        base -= .13*np.exp(-.5*((y-261.+x*.028)/1.6)**2)
        base -= .085*np.exp(-.5*((y-319.+x*.038)/1.45)**2)
    base += np.random.default_rng(174).normal(size=y.shape)*(1.15/255.)
    clean = rgb.copy()
    bg = stack[..., 0] > 127
    clean[bg] = base[bg, None]
    axis = 477.+34.*np.sin((y-214.)*(np.pi/135.))
    offset = axis-x
    active = (y >= 214.) & (y < 349.) & bg
    if kind == 'wire':
        offset = 472.+.4*(y-216.)-x
    if kind == 'curl':
        offset = np.hypot(x-493., y-281.)-43.
        active = (abs(np.arctan2(y-281., x-493.)) < 2.04) & bg
    level = amplitude*(1.+.33*np.sin(y/13.))/255.
    src = clean-(np.exp(-.5*(offset/sigma)**2)*level*sign*active)[..., None]
    if kind == 'pair':
        second = x-462.-.43*(y-191.)+7.5*np.sin((y-175.)/31.)
        src -= (np.exp(-.5*(second/.84)**2)*level*1.15*active)[..., None]
    core = active & (abs(offset) < .73) & (y < 340) & (y > 224)
    doc.rgb = engine.srgb_to_linear(src)
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    return doc, clean, src, core, stack


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind, amplitude, sigma', [
    ('faint', 9., .57), ('wall', 23., 1.), ('pair', 26., .75)])
def test_faint_strands_over_structure_and_junctions(monkeypatch, kind, amplitude, sigma, sign):
    doc, clean, src, core, stack = _fixture(monkeypatch, kind, sign, amplitude, sigma)
    out = engine.render(doc, {'hair_stray_background': 100}, portrait_state={'face': face()})
    if kind == 'pair':
        # Score the *union*. Removing a single branch cannot pass.
        core = np.max(abs(clean-src), axis=2) > 14/255.
    before = abs(src[core]-clean[core]).mean()
    assert abs(out[core]-clean[core]).mean() < .23*before
    off = stack[..., 0] == 0
    if kind == 'wall':
        y, x = np.indices(core.shape)
        off |= abs(x-477.-34.*np.sin((y-214.)*(np.pi/135.))) > 10.
    np.testing.assert_allclose(src[off], out[off], atol=2.e-5)


@pytest.mark.parametrize('kind', ['wire', 'curl'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_keep_variable_contrast_wires_and_returning_curls(monkeypatch, kind, sign):
    doc, clean, src, _, _ = _fixture(monkeypatch, kind, sign, 35., .85)
    assert abs(src-clean).max() > .12
    assert stray_auto.apply(doc, src, face(), 100) is src


def test_hand_veto_and_retry_after_detector_failure(monkeypatch):
    doc, _, src, _, stack = _fixture(monkeypatch, 'faint', -1, 14., .9)
    doc.source_hash = 'e'*64
    # Only a small part of the hand was recognised by segmentation.
    stack[200:210, 530:540] = [0, 0, 255, 0, 0, 0]
    hand = np.float32([[.735, .30], [.85, .30], [.85, .6], [.735, .6]])

    def missing(_):
        raise RuntimeError('model unavailable')

    stray_auto.close()
    try:
        monkeypatch.setattr(hand_masks, 'detect', missing)
        assert stray_auto.inspect(doc, face())['status'] == 'unavailable'
        monkeypatch.setattr(hand_masks, 'detect', lambda _: [hand])
        assert stray_auto.apply(doc, src, face(), 100) is src
        stray_auto.close()
        monkeypatch.setattr(hand_masks, 'detect', lambda _: [])
        assert stray_auto.apply(doc, src, face(), 100) is not src
    finally:
        stray_auto.close()


def test_readonly_alpha_is_part_of_permission(monkeypatch):
    doc, _, src, core, _ = _fixture(monkeypatch, 'faint', -1, 14., .9)
    doc.source_hash = 'f'*64
    doc.alpha = np.zeros(core.shape, np.float32)
    doc.alpha.flags.writeable = False
    assert stray_auto.apply(doc, src, face(), 100) is src
    doc.alpha = np.ones(core.shape, np.float32)
    doc.alpha.flags.writeable = False
    assert stray_auto.apply(doc, src, face(), 100) is not src


@pytest.mark.parametrize('sign', [-1., 1.])
@pytest.mark.parametrize('sigma', [.92, 2.6])
def test_low_headroom_requires_an_isolated_narrow_peak(monkeypatch, sign, sigma):
    doc, rgb, _, stack = scene(kind='none')
    bg = stack[..., 0] > 127
    y, x = np.indices(bg.shape, np.float32)
    level = .18 if sign > 0 else .82
    axis = 477.+34.*np.sin((y-214.)*(np.pi/135.))
    ribbon = (y >= 214.) & (y < 349.) & bg
    delta = sign*23.*np.exp(-.5*((x-axis)/sigma)**2)*ribbon/255.
    rgb[bg] = (level-delta)[bg, None]
    doc.rgb = engine.srgb_to_linear(rgb)
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    out = stray_auto.apply(doc, rgb, face(), 100)
    if sigma > 2.:
        assert out is rgb
    else:
        core = (abs(delta) > .06) & (y > 224.) & (y < 340.)
        assert abs(out[core]-level).mean() < .01
