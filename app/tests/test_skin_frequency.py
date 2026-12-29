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


def _neighbours(h, w):
    y, x = np.indices((h,w), np.float32)
    mask = ((x >= .31*w) & (x < .73*w) & (y >= .16*h) & (y < .79*h)).astype(np.float32)
    # Include an erased patch as well as a vertical outer edge.
    mask[(x-.44*w)**2+(y-.41*h)**2<(.057*w)**2] = 0.
    value = .025*np.sin(x*.35+y*.52) + .028*np.sin(x*.12)
    skin = np.stack((.58+value,.43+value*.54,.37+value*.38),axis=-1)
    samples = []
    for fill in ((.09,.04,.03),(.96,.78,.85)):
        rgb = np.where(mask[...,None] > 0., skin, np.float32(fill))
        samples.append(rgb)
    return mask, samples


@pytest.mark.parametrize("control", ["skin_even", "skin_sculpt", "skin_gloss",
    "skin_uniform", "skin_shine", "skin_wrinkles", "face_fill", "all"])
def test_unselected_colour_cannot_drive_a_skin_adjustment(control):
    from qingying import portrait_features, recipe
    keys = ("skin_even","skin_sculpt","skin_gloss","skin_uniform","skin_shine",
            "skin_wrinkles","face_fill","cheek_lines")
    values = dict.fromkeys(keys,82.) if control == "all" else {control: 82.}
    p = recipe.validate_params(dict(values,skin_algorithm_version=3,skin_guard=97.))
    mask, inputs = _neighbours(260,276)
    results = [portrait_features.apply_features(a,mask,_face(),p,detail_mask=mask,
                                                include_tone=True) for a in inputs]
    active = mask > 0.
    for a,b in zip(inputs,results):
        np.testing.assert_array_equal(a[~active], b[~active])
    np.testing.assert_allclose(results[0][active], results[1][active], atol=2.e-5)
    assert np.max(np.abs(results[0]-inputs[0])) > .0002


@pytest.mark.parametrize("size", [372, 1460])
def test_native_smoothing_skips_excluded_donors_even_when_reduced(size):
    mask, inputs = _neighbours(size, size+37)
    settings = dict(skin_smooth=74., skin_detail=87., skin_brighten=0.)
    results = [portrait_scale.skin_layers(a,mask,mask,_face(),settings,lambda:None)
               for a in inputs]
    active = mask > 0.
    for a,b in zip(inputs,results):
        np.testing.assert_array_equal(a[~active],b[~active])
    np.testing.assert_allclose(results[0][active], results[1][active], atol=2.e-5)
    assert np.max(np.abs(results[0]-inputs[0])) > .001


def test_pore_protection_can_only_attenuate_a_correction_on_visible_skin():
    y, x = np.indices((164, 302), np.float32)
    visible = ((x > 19) & (y > 35)).astype(np.float32)
    change = .012*np.sin(x*.65)*np.cos(y*.5)
    change[72, 123] = -.078
    change[77, 211] = .073
    change[75:93, 141:143] = 0.
    before = change.copy()
    corrected = portrait_scale._preserve_pores(change, visible, 610., 90.)
    np.testing.assert_array_equal(before, change)
    assert np.all(corrected * change >= 0.)
    assert np.all(np.abs(corrected) <= np.abs(change))
    assert corrected[72, 123] == change[72, 123]
    assert corrected[77, 211] == change[77, 211]
    assert np.mean(np.abs(corrected[45:, 30:])) < .4*np.mean(np.abs(change[45:, 30:]))
    for span, detail in ((95., 100.), (610., 40.)):
        np.testing.assert_array_equal(portrait_scale._preserve_pores(change, visible, span, detail), change)
    change[visible == 0] = .083
    other = portrait_scale._preserve_pores(change, visible, 610., 90.)
    np.testing.assert_array_equal(corrected[visible > 0], other[visible > 0])


def test_high_detail_spares_pore_clusters_while_still_evening_broad_tone():
    # Fourier components repeat whole cycles in the measurement window.
    y, x = np.indices((512, 640), np.float32)
    pores = np.cos(x*(2*np.pi/8.))*np.cos(y*(2*np.pi/12.))
    tone = np.cos(y*(2*np.pi/48.))
    source = (.52 + .013*pores + .025*tone).astype(np.float32)
    image = np.repeat(source[..., None], 3, axis=2)
    mask = np.ones_like(source)
    center = np.s_[64:448, 64:576]

    def render(amount, detail):
        settings = dict(skin_smooth=amount, skin_detail=detail, skin_brighten=0.)
        out = portrait_scale.skin_layers(image, mask, mask, None, settings, lambda:None)
        return out[center][..., 1]

    def amplitude(im, field):
        return np.sum(im*field[center]) / np.sum(source[center]*field[center])

    low, high = render(68., 25.), render(68., 92.)
    assert amplitude(high, pores) > amplitude(low, pores) + .20
    assert .72 < amplitude(high, pores) <= 1.001
    assert .45 < amplitude(high, tone) < .86
    assert amplitude(high, tone) < amplitude(render(28., 92.), tone) < 1.
    np.testing.assert_array_equal(render(0., 92.), source[center])
