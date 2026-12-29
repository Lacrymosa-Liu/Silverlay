"""Bidirectional native detail with source edges, marks and colour retained."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from qingying import engine, portrait_scale
from tests.test_studio_portrait import _face, _photo


def test_v3_texture_slider_has_two_directions_through_normal_render(monkeypatch):
    from qingying import hand_masks, segmentation
    doc = _photo(448)
    # Explicit visibility for a procedural fixture that is not a photograph.
    stack = np.zeros((448,448,6), np.uint8)
    stack[..., 3] = 233
    monkeypatch.setattr(segmentation, "_semantic", lambda *_: (stack, None))
    monkeypatch.setattr(hand_masks, "detect", lambda *_: [])
    y, x = np.indices((448,448), np.float32)
    # The studio chart has 12-pixel stripes. Add actual 3–4 pixel detail
    # so the fine-band control, independent of those stripes, is measurable.
    fine = .012*np.sin(x*1.74)*np.cos(y*1.58)
    doc.rgb = engine.srgb_to_linear(engine.linear_to_srgb(doc.rgb)+fine[...,None])
    before = doc.rgb.copy()
    state = {"face": _face()}

    def render(amount):
        params = dict(skin_algorithm_version=3, skin_guard=97., skin_texture=amount)
        return engine.render(doc, params, portrait_state=state)

    base = engine.render(doc, {})
    np.testing.assert_array_equal(render(0), base)
    soft, softer, visible = (render(x)-base for x in (-32, -78, 78))
    assert np.sum(softer * visible) < -.01
    assert np.abs(softer).sum() > 1.9*np.abs(soft).sum() > .01
    np.testing.assert_array_equal(softer[:16], np.zeros_like(softer[:16]))
    np.testing.assert_array_equal(before, doc.rgb)


@pytest.mark.parametrize("amount", [-80., 80.])
def test_signed_texture_is_independent_of_low_frequency_and_erased_pixels(amount):
    h, w = 316, 363
    y, x = np.indices((h,w), np.float32)
    tone = 46.+25.*x/w
    pores = 1.35*np.sin(x*1.92)*np.cos(y*2.)
    colour = np.zeros_like(x) + 14.
    source = cv2.cvtColor(np.stack((tone+pores,colour,colour),axis=2),cv2.COLOR_Lab2RGB)
    mask = np.ones_like(x)
    mask[:60] = 0
    result = portrait_scale.native_skin_texture(source, source, mask, None, amount, lambda: None)
    np.testing.assert_array_equal(result[:60], source[:60])
    original, new = (cv2.cvtColor(a,cv2.COLOR_RGB2Lab)[75:,12:-12,0] for a in (source,result))
    assert abs(np.mean(new-original)) < .08
    def fine(L):
        return np.mean(np.abs(L-cv2.GaussianBlur(L,(0,0),.8)))
    ratio = fine(new)/fine(original)
    assert (.32 < ratio < .88) if amount < 0 else (1.10 < ratio < 1.8)


def test_native_detail_limits_amplification_on_white_noise_but_keeps_real_structure():
    rng = np.random.default_rng(241)
    grain = rng.normal(0., 1.85, (721, 846)).astype(np.float32)
    pores = cv2.GaussianBlur(grain,(0,0),.91)
    pores *= grain.std()/pores.std()
    mask = np.ones_like(grain)
    score = portrait_scale._grain_pressure
    assert score(60.+pores,mask) < .12 and score(60.+grain,mask) > .7
    assert score(60.+grain,np.zeros_like(mask)) == 0.
    assert score(60.+grain*.1,mask) < .01

    def gain(field):
        chroma = np.full_like(field, 15.)
        source = cv2.cvtColor(np.stack([60.+field,chroma,chroma],axis=2),cv2.COLOR_Lab2RGB)
        output = portrait_scale.native_skin_texture(source,source,mask,None,75., lambda:None)
        return cv2.cvtColor(output,cv2.COLOR_RGB2Lab)[...,0].std()/field.std()
    assert 1.01 < gain(grain) < 1.17
    assert gain(pores) > 1.19
