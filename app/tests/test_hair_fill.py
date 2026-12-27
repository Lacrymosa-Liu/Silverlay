"""A filled part must contain sampled strands rather than a dark painted band."""
import copy

import cv2
import numpy as np
import pytest

from qingying.hair_fill import apply_hair_fill


def record(shape, points, donor, radius=5, strength=1):
    h, w = shape
    norm = lambda p: [p[0]/max(1, w-1), p[1]/max(1, h-1)]
    return {"points": [norm(p) for p in points], "source": norm(donor),
            "radius": radius/w, "strength": strength}


def hair_image(h=180, w=400):
    y, x = np.mgrid[:h, :w].astype(np.float32)
    hair = .13+.055*np.sin(y*.67+x*.055)+.025*np.cos(y*1.21-x*.08)
    return np.stack([hair*1.12, hair, hair*.85], -1).astype(np.float32)


def test_samples_real_strand_texture_and_changes_only_brush():
    source = hair_image()
    source[:, 195:206] = [.65, .48, .4]
    before = source.copy()
    state = {"hair_fill": [record(source.shape[:2], [(200, 30), (200, 150)], (120, 30))]}
    out = apply_hair_fill(source, state)
    # An aligned source has varying strands and highlights, not flat black.
    assert np.std(out[40:140, 200, 0]) > .03
    np.testing.assert_allclose(out[40:140, 200], source[40:140, 120], atol=.026)
    np.testing.assert_array_equal(out[:, :194], source[:, :194])
    np.testing.assert_array_equal(out[:, 207:], source[:, 207:])
    np.testing.assert_array_equal(before, source)
    assert out.dtype == np.float32


def test_light_hair_is_copied_without_darkening_or_scalp_colour_transfer():
    source = hair_image()+.5
    source[:, 195:206] = [.15, .12, .1]
    out = apply_hair_fill(source, {"hair_fill": [record(source.shape[:2], [(200, 30), (200, 150)], (120, 30))]})
    assert np.mean(out[40:140, 200]) > .55
    np.testing.assert_allclose(out[40:140, 200], source[40:140, 120], atol=.026)


def test_curved_stroke_keeps_constant_source_offset_between_mouse_points():
    source = hair_image()
    path = [(210, 30), (220, 70), (205, 110), (215, 145)]
    cv2.polylines(source, [np.array(path)], False, (.65, .5, .4), 4)
    out = apply_hair_fill(source, {"hair_fill": [record(source.shape[:2], path, (110, 30), radius=6)]})
    for x, y in [(215, 50), (220, 70), (205, 110), (215, 145)]:
        np.testing.assert_allclose(out[y, x], source[y, x-100], atol=.026)


def test_empty_zero_strength_same_source_and_partial_strength():
    source = hair_image()
    r = record(source.shape[:2], [(200, 30), (200, 150)], (120, 30))
    state = {"hair_fill": [r]}; saved = copy.deepcopy(state)
    full = apply_hair_fill(source, state)
    half = apply_hair_fill(source, {"hair_fill": [{**r, "strength": .5}]})
    np.testing.assert_allclose(half, source+(full-source)*.5, atol=6e-8)
    np.testing.assert_array_equal(apply_hair_fill(source, {}), source)
    np.testing.assert_array_equal(apply_hair_fill(source, {"hair_fill": [{**r, "strength": 0}]}), source)
    np.testing.assert_array_equal(apply_hair_fill(source, {"hair_fill": [{**r, "source": r["points"][0]}]}), source)
    assert state == saved


def test_repeated_strokes_read_original_donor_not_previous_paint():
    source = hair_image()
    source[:, 195:206] = [.65, .5, .4]
    first = record(source.shape[:2], [(200, 30), (200, 150)], (120, 30))
    second = record(source.shape[:2], [(300, 30), (300, 150)], (200, 30))
    only_second = apply_hair_fill(source, {"hair_fill": [second]})
    both = apply_hair_fill(source, {"hair_fill": [first, second]})
    np.testing.assert_array_equal(both[:, 295:306], only_second[:, 295:306])


def test_transparent_donors_and_targets_are_protected():
    source = hair_image()
    source[:, 195:206] = .7
    alpha = np.ones(source.shape[:2], np.float32)
    alpha[40:60, 115:126] = 0  # source
    alpha[80:100, 195:206] = .5  # destination
    saved = alpha.copy()
    state = {"hair_fill": [record(source.shape[:2], [(200, 30), (200, 150)], (120, 30))]}
    out = apply_hair_fill(source, state, alpha)
    np.testing.assert_array_equal(out[40:60, 200], source[40:60, 200])
    np.testing.assert_array_equal(out[80:100, 195:206], source[80:100, 195:206])
    np.testing.assert_array_equal(alpha, saved)
    assert out[120, 200].mean() < .3


def test_source_outside_image_is_not_reflected_or_repeated():
    source = hair_image()
    state = {"hair_fill": [record(source.shape[:2], [(200, 20), (200, 160)], (120, 130))]}
    out = apply_hair_fill(source, state)
    np.testing.assert_array_equal(out[71:], source[71:])
    assert np.max(np.abs(out[30:60]-source[30:60])) > .01


def test_perimeter_colour_matching_does_not_erase_texture():
    source = hair_image()
    # The same continuous texture with a small local warm illumination change.
    source[:, 170:230] = source[:, 90:150]+[.018, .008, 0]
    original_texture = source[:, 200].copy()
    source[:, 197:204] = .7
    out = apply_hair_fill(source, {"hair_fill": [record(source.shape[:2], [(200, 20), (200, 160)], (120, 20))]})
    np.testing.assert_allclose(out[30:150, 200], original_texture[30:150], atol=1e-5)


def test_proxy_matches_full_on_low_frequency_strands():
    y, x = np.mgrid[:480, :800].astype(np.float32)
    tone = .15+.07*np.sin(y/14+x/150)
    source = np.stack([tone, tone*.9, tone*.8], -1)
    source[:, 395:406] = .7
    state = {"hair_fill": [record(source.shape[:2], [(400, 60), (400, 420)], (240, 60), radius=10)]}
    full = apply_hair_fill(source, state)
    proxy = cv2.resize(source, (400, 240), interpolation=cv2.INTER_AREA)
    out = apply_hair_fill(proxy, state)
    reference = cv2.resize(full, (400, 240), interpolation=cv2.INTER_AREA)
    assert np.abs(out-reference).mean() < .0004
    assert np.abs(out-reference).max() < .12


@pytest.mark.parametrize("change", [{"source": [-.1, .5]}, {"source": [True, .5]},
                                    {"points": []}, {"radius": .03}, {"strength": float("nan")}])
def test_invalid_records_raise(change):
    r = record((180, 400), [(200, 30)], (120, 30))
    with pytest.raises(ValueError):
        apply_hair_fill(hair_image(), {"hair_fill": [{**r, **change}]})


def test_too_many_strokes_are_refused():
    r = record((180, 400), [(200, 30)], (120, 30))
    with pytest.raises(ValueError):
        apply_hair_fill(hair_image(), {"hair_fill": [r]*201})
