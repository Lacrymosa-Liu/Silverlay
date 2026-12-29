"""Interior hair grooming at preview and export scales, independent of a model."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from qingying import hair_colour as hair, hair_view
from tests.hair_groom_locks import measure_lock


GROOM = {"hair_silk": 100., "hair_strand": 100.}


def _flow(y, mask=None, scale=1., values=GROOM):
    lab = np.dstack((y, y * 0 + 5., y * 0 - 3.)).astype(np.float32)
    hair._flow(lab, np.ones_like(y) if mask is None else mask, scale, values)
    np.testing.assert_array_equal(lab[..., 1], 5.)
    np.testing.assert_array_equal(lab[..., 2], -3.)
    assert np.isfinite(lab).all() and 0. <= lab[..., 0].min() <= lab[..., 0].max() <= 100.
    return lab[..., 0]


@pytest.mark.parametrize("scale, angle", [(.68, .58), (1., -.45), (2.1, .8), (3.7, -.17)])
def test_bending_fibres_survive_while_uncorrelated_noise_falls(scale, angle):
    y, x = np.indices((220, 240), dtype=np.float32)
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    u += 6. * scale * np.sin(v / (10. * scale))
    # Include a sensor-scale fibre alongside two that grow with the portrait.
    fibre = 3.4 * np.sin(.95 * u / scale) + 2. * np.sin(1.87 * u / scale) + 2. * np.sin(2.18 * u)
    clean = 32. + 2. * np.sin(.07 * v / scale) + fibre
    noise = np.random.default_rng(42).normal(0., 1.7, clean.shape)
    result = _flow(np.float32(clean + noise), scale=scale)
    core = np.s_[20:-20, 20:-20]
    error = (result - clean)[core]

    def projection(signal):
        return np.mean(error * signal[core]) / np.mean(signal[core] ** 2)

    # Returning the input fails on noise. A low-pass can reduce noise but
    # loses the photographed structure and phase on the bends.
    assert abs(projection(fibre)) < .15
    assert abs(projection(noise)) < .50
    assert np.sqrt(np.mean(error ** 2)) < 1.25


def _interrupted_group(scale, angle, shape=(194, 225)):
    """Densely superposed light and dark wisps with a known curved substrate."""
    rng = np.random.default_rng(4032)
    y, x = np.indices(shape, np.float32)
    x -= shape[1] / 2.
    y -= shape[0] / 2.
    u = (x * np.cos(angle) - y * np.sin(angle)) / scale
    v = (y * np.cos(angle) + x * np.sin(angle)) / scale
    u += 5. * np.sin(v / 25.) + 1.6 * np.cos(v / 18.)
    body = 4. * np.sin(.38 * u) + 3.6 * np.cos(.72 * u + .23)
    light = 25. + 7. * np.exp(-.5 * ((v - .22 * u) / 26.) ** 2)
    fibres = 2.8 * np.sin(2.1 * u * scale + .15 * np.cos(.14 * v))
    fibres += 2.65 * np.sin(1.3 * u + .45 * np.sin(.025 * v))
    clean = np.float32(light + body + fibres)
    wisps = np.zeros_like(clean)
    for _ in range(22):
        a = rng.uniform(.28, 1.38) * rng.choice([-1, 1])
        p = u * np.cos(a) + v * np.sin(a)
        q = v * np.cos(a) - u * np.sin(a)
        bent = p + 1.9 * np.sin(.19 * q + rng.uniform(-3., 3.))
        layer = np.sin(rng.uniform(.52, 1.6) * bent + rng.uniform(-3., 3.))
        wisps += layer * abs(layer)
    return clean, np.clip(clean + 1.53 * wisps, 0., 91.), body, fibres


@pytest.mark.parametrize("scale, angle", [(.68, .37), (1., -.8), (2.5, -1.), (3.7, -.47)])
def test_silk_repairs_a_group_at_viewing_scale_without_losing_its_profile(scale, angle):
    clean, src, body, fibres = _interrupted_group(scale, angle)
    area = np.s_[34:-34, 34:-34]
    result = _flow(src, scale=scale, values={"hair_silk": 100.})
    half = _flow(src, scale=scale, values={"hair_silk": 50.})
    np.testing.assert_allclose(half, .5 * (src + result), atol=1.e-5)

    def visible_error(photo):
        error = cv2.GaussianBlur(photo - clean, (0, 0), 1.7 * scale)
        return np.sqrt(np.mean(np.square(error[area])))

    # The camera resolves many more individual strands at export scale.
    # A simple blur can also hide wisps, so check both underlying signals.
    limit = .93 if scale <= 1. else .65
    assert visible_error(result) < limit * visible_error(src)
    assert visible_error(result) < visible_error(half) < visible_error(src)
    error = (result - clean)[area]
    for signal, tolerance in ((body, .22), (fibres, .10)):
        original = signal[area]
        assert abs(np.mean(error * original)) < tolerance * np.mean(original ** 2)


@pytest.mark.parametrize("scale, angle", [(1.5, -.35), (2., 1.2), (2.75, -.86), (3.7, -.18)])
def test_silk_preserves_fine_grain_where_only_broad_fibres_are_in_focus(scale, angle):
    y, x = np.indices((246, 276), np.float32)
    x -= 138.
    y -= 123.
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    u += 8. * np.sin(v / 42.)
    light = 45. + 4. * np.sin(.036 * v)
    broad = 5.6 * np.sin(u / (3.4 * scale)) + 4.2 * np.sin(.82 * u / scale)
    strand = 1.9 * np.cos(1.44 * u / scale + .47 * np.sin(v / 29.))
    grain = np.random.default_rng(111).normal(0., 1.95, u.shape)
    grain = cv2.GaussianBlur(grain, (0, 0), .46)
    base = np.float32(light + broad + strand + grain)
    cross = v - .52 * u - 1.75 * np.sin(u / 19.)
    observed = base + np.float32(20. * np.exp(-.5 * np.square(cross / .98)))
    result = _flow(observed, scale=scale, values={"hair_silk": 100.})
    area = np.s_[30:-30, 30:-30]
    safe = abs(cross[area]) > 10.
    core = abs(cross[area]) < 1.3
    error = (result - base)[area]
    # The crossing should disappear without creating a smooth patch in
    # the defocused hair. Check the original grain at the same positions.
    assert abs(error[core]).mean() < .13 * abs((observed - base)[area][core]).mean()
    assert np.std(error[safe]) < .45
    for signal, tolerance in ((grain, .16), (strand, .04)):
        original = signal[area][safe]
        assert abs(np.mean(error[safe] * original)) < tolerance * np.mean(original ** 2)


@pytest.mark.parametrize("scale", [.68, 1., 2.35, 3.7])
def test_unresolved_shadow_grain_does_not_supply_fibre_directions(scale):
    y, x = np.indices((165, 238), dtype=np.float32)
    shade = 19. + .8 * np.cos(.11 * x / scale) + .65 * np.sin(.122 * y / scale)
    source = np.float32(shade + np.random.default_rng(102).normal(0., 3., y.shape))
    result = _flow(source, scale=scale, values={"hair_silk": 100.})
    change = abs(result - source)[34:-34, 34:-34]
    assert change.mean() < .025
    assert np.quantile(change, .98) < .25


def test_silk_keeps_light_and_shade_of_uninterrupted_locks():
    y, x = np.indices((160, 280), dtype=np.float32)
    x += 5. * np.sin(.04 * y)
    bundle = 6. * np.cos(.237 * x)
    source = 32. + bundle + 2. * np.cos(1.5 * x)
    full = _flow(source, values={"hair_silk": 100.})
    half = _flow(source, values={"hair_silk": 50.})
    interior = np.s_[15:-15, 23:-23]
    delta = (full - source)[interior]
    assert abs(delta[bundle[interior] > 4.]).mean() < .05
    assert abs(delta[bundle[interior] < -4.]).mean() < .05
    assert np.sqrt(np.mean(delta ** 2)) < .1
    np.testing.assert_allclose(half, (full + source) * .5, atol=1.e-5)


@pytest.mark.parametrize("scale, angle", [(.68, .6), (1., -.33), (2.25, .94), (3.7, -.17)])
def test_undisturbed_irregular_fibres_in_a_curved_sunlit_ribbon(scale, angle):
    y, x = np.indices((187, 232), np.float32)
    u = (x - 115.) * np.cos(angle) + (y - 93.) * np.sin(angle)
    v = (y - 93.) * np.cos(angle) - (x - 115.) * np.sin(angle)
    u += 9. * scale * np.sin(v / (47. * scale))
    # The width, position and texture of the reflection change independently.
    width = 23. + 10. * np.cos(u / 27.)
    light = np.exp(-.5 * np.square((v + 11. * np.sin(u / 43.)) / width))
    fibres = 1.6 * np.sin(2.26 * u + .65 * np.cos(.04 * v)) + 1.2 * np.sin(1.11 * u)
    fibres += 1.7 * np.sin(.67 * u / scale) + .7 * np.cos(.215 * u * np.cos(.005 * v))
    src = 11. + 19. * light + 3.1 * np.cos(.21 * u / scale) + fibres * (.97 + 1.8 * light)
    src = np.float32(src + np.random.default_rng(993).normal(0., .35, src.shape))
    for amount in (0., 50., 100.):
        out = _flow(src, scale=scale, values={"hair_silk": amount})
        if not amount:
            np.testing.assert_array_equal(src, out)
        metrics = measure_lock(src, out)
        assert .94 < metrics["fibre"] < 1.06
        assert metrics["fibre_corr"] > .98
        assert .94 < metrics["edge"] < 1.06
        assert metrics["bright_links"] > .975
        assert abs(metrics["dL"]) < .08


@pytest.mark.parametrize("scale, angle, sign", [
    (.68, .045, 1.), (1., -.77, -1.), (2.2, 1.33, 1.), (3.7, .57, 1.), (3.7, -.77, -1.),
])
def test_silk_reconnects_a_bent_lock_behind_a_crossing_fibre(scale, angle, sign):
    y, x = np.indices((220, 284), dtype=np.float32)
    x -= 142
    y -= 110
    u = x * np.cos(angle) + y * np.sin(angle)
    v = y * np.cos(angle) - x * np.sin(angle)
    u += 1.8 * scale * np.sin(.13 * v / scale)
    clean = 30. + 2. * np.cos(.88 * u / scale) + 1.2 * np.sin(1.67 * u / scale) + 1.8 * np.sin(.23 * u / scale)
    arc = v - 5. * np.sin(.025 * u) - .09 * u
    centre = (abs(x) < 107) & (abs(y) < 83)
    target = centre & (abs(arc) < .85)
    adjacent = centre & (abs(arc) > 4.) & (abs(arc) < 20.)

    def silk(light):
        return _flow(np.float32(light), scale=scale, values={"hair_silk": 100.})

    reference = silk(clean)
    hairline = sign * 22. * np.exp(-.5 * (arc / .78) ** 2)
    difference = silk(clean + hairline) - reference
    assert abs(difference[target]).mean() < .35 * abs(hairline[target]).mean()
    # A dark echo to either side of a removed bright line would also fail.
    assert np.percentile(abs(difference[adjacent]), 98) < 1.35
    # Broad illumination can run across the lock in exactly the same direction.
    light = 22. * np.exp(-.5 * (arc / 14.) ** 2)
    assert (silk(clean + light) - reference)[target].mean() > .85 * light[target].mean()

    aligned = sign * 22. * np.exp(-.5 * ((u - .09 * v) / .78) ** 2)
    intact = centre & (abs(u - .09 * v) < .85)
    assert sign * (silk(clean + aligned) - reference)[intact].mean() > .85 * abs(aligned[intact]).mean()


@pytest.mark.parametrize("scale, slope, bend, angle", [
    (1., .42, .001, .75), (1.65, -.38, -.002, -.31),
    (2.6, .62, .0035, .03), (3.7, -.62, -.003, .25),
])
def test_turning_reflection_survives_on_the_same_path_as_a_thin_crossing(scale, slope, bend, angle):
    y, x = np.indices((199, 237), np.float32)
    y -= 99.
    x -= 118.
    u = x * np.cos(angle) - y * np.sin(angle)
    v = y * np.cos(angle) + x * np.sin(angle)
    phase = u + 4. * np.cos(.046 * v)
    fine = 2.8 * np.sin(1.15 * phase) + 1.6 * np.cos(.8 * phase - .3)
    light = 26. + 3.8 * np.sin(.29 * phase) + 3.2 * np.cos(.043 * v)
    base = np.float32(light + fine + np.random.default_rng(214).normal(0., .28, y.shape))
    normal = (u - v * slope - bend * v * v) / np.sqrt(1. + (slope + 2. * bend * v) ** 2)
    core = (abs(normal) < 1.4) & (abs(v) < 64.) & (abs(y) < 79.) & (abs(x) < 88.)

    def silk(image):
        return _flow(np.float32(image), scale=scale, values={"hair_silk": 100.})

    ref = silk(base)

    def retained(width):
        signal = 47. * (.7 + .3 * np.cos(.041 * v)) * np.exp(-.5 * np.square(normal / width))
        delta = (silk(base + signal) - ref)[core]
        return abs(delta).mean() / signal[core].mean()

    # The peak and curvature are identical. Only the cross-section differs.
    assert retained(1.08) < .55
    assert retained(2.4) > .90
    assert retained(3.) > .90


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("angle", [33., 55.])
def test_partly_visible_fibres_keep_their_phase_under_a_crossing(angle, sign):
    from tests.hair_groom_recovery import _occlusion, _score

    y, x = np.indices((168, 202), np.float32)
    y -= 83.
    x -= 100.
    scale = .68
    u = x + 1.8 * scale * np.sin(.051 * y / scale) + .9 * np.sin(.078 * y)
    gain = 1. + .1 * np.cos(u * .079) + .17 * np.sin(.134 * y)
    fine = 5.8 * np.cos(1.42 * u) + 3.25 * np.sin(1.1 * u + .2 * np.sin(.22 * u)) + .92 * np.cos(1.88 * u)
    light = 5.2 * np.sin(.22 * u / scale) + 3.7 * np.exp(-.5 * (y / 21.)**2)
    src = np.float32(38. + light + gain * fine + np.random.default_rng(11).normal(size=x.shape) * .45)
    photo, core, side = _occlusion(src, angle, 1.04, sign)
    edited = _flow(photo, scale=scale, values={"hair_silk": 100.})
    result = _score(src, edited, core, side)
    # Averages of the two ends lose the texture under a translucent
    # streak. Leaving it untouched fails the error check.
    assert result["phase"] > .75
    assert result["core_L"] < .52 * _score(src, photo, core, side)["core_L"]
    assert result["side97_L"] < 1.5


@pytest.mark.parametrize("scale, turn, sign", [(.68, .15, 1.), (1., -.48, -1.), (1.65, .5, 1.), (3.1, -.7, -1.)])
def test_oblique_crest_is_repaired_to_both_shoulders_in_luminance_and_colour(scale, turn, sign):
    y, x = np.indices((170, 184), np.float32)
    y -= 85
    x -= 92
    u = x * np.cos(turn) + y * np.sin(turn)
    v = y * np.cos(turn) - x * np.sin(turn)
    # A thin fibre crossing by only 28 degrees. The short prediction
    # samples are still inside it. Add a displaced colour fringe.
    axis = u * np.cos(.49) - v * np.sin(.49)
    u += .95 * np.sin(v * .061)
    light = 28. + 2.6 * np.sin(u * 1.47 / scale) + 1.72 * np.cos(.77 * u / scale)
    light += 1.5 * np.cos(.24 * u / scale) + 1.6 * np.sin(v * .032)
    dye = 5. + .68 * np.sin(u * 1.4 / scale) + .75 * np.cos(.23 * u / scale)
    src = np.dstack((light, dye, 3.5 + .48 * dye))
    src += np.random.default_rng(178).normal(0., .25, src.shape)

    def crest(offset):
        return np.exp(-.5 * ((axis - offset) / .78)**2)

    strand = np.dstack((sign * 20. * crest(0.), 4. * crest(-.6), 4. * crest(-.5) - 1.5 * crest(1.3)))

    def silk(image, amount):
        lab = image.astype(np.float32)
        hair._flow(lab, np.ones_like(y), scale, {"hair_silk": amount})
        return lab

    edited = silk(src + strand, 100.)
    error = edited - silk(src, 100.)
    inside = (abs(y) < 52) & (abs(x) < 61)
    body = inside & (abs(axis) <= 3.2)
    side = inside & (abs(axis) > 3.9) & (abs(axis) <= 10.)
    assert abs(error[body, 0]).mean() < .6 * abs(strand[body, 0]).mean()
    assert np.linalg.norm(error[body, 1:], axis=1).mean() < .6 * np.linalg.norm(strand[body, 1:], axis=1).mean()
    assert np.percentile(abs(error[side, 0]), 98) < 2.
    np.testing.assert_allclose(silk(src + strand, 50.), (src + strand + edited) * .5, atol=1.e-5)


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("scale, slope, width, frequency, bend", [
    (.68, .64, 1.20, .62, 0.), (.68, .63, 1.24, .88, .003), (1.6, .37, .86, .82, 0.),
])
def test_crossing_a_curved_lock_does_not_leave_a_row_of_bright_or_dark_stubs(
        sign, scale, slope, width, frequency, bend):
    y, x = np.indices((198, 246), np.float32)
    y -= 100.
    x -= 122.
    u = x + 12. * np.sin(.016 * y) + 2. * np.cos((x + .25 * y) * .06)
    v = y - u * .12
    # The crossing changes angle relative to a bundle. Near the turn its
    # local contrast is strong enough to steer the measured tangent.
    body = 2.1 * np.sin(.23 * u) + 3. * np.cos(.37 * u + .3 * np.sin(u))
    hair_y = 3.6 * np.cos(frequency * u + .2 * np.cos(.41 * u)) + .9 * np.cos(1.26 * u - .2 * np.sin(v * .22))
    light = 7. * np.exp(-.5 * np.square((y - .22 * x) / 35.))
    base = 31. + body + hair_y + light * (.58 + .27 * np.cos(.41 * u))
    axis = x - y * slope - bend * y * y - 5.
    wire = sign * 24. * np.exp(-.5 * np.square(axis / width))
    settings = {"hair_silk": 100.}
    error = abs(_flow(base + wire, scale=scale, values=settings)
                - _flow(base, scale=scale, values=settings))
    body = (abs(y) < 68.) & (abs(axis) < 3.5)
    assert error[body].mean() < .24 * abs(wire[body]).mean()
    # A low average can conceal two untouched tips.
    for section in (y < -27., abs(y) <= 27., y > 27.):
        region = section & body
        assert error[region].mean() < .56 * abs(wire[region]).mean()
    assert np.percentile(error[(abs(y) < 68.) & (abs(axis) > 6.)], 99.) < .2


def test_crossing_cannot_sample_colour_through_a_gap_or_repaint_an_aligned_stripe():
    y, x = np.indices((165, 192), np.float32)
    u = x + .16 * y
    axis = x - .32 * y - 74.
    source = 27. + 2.2 * np.cos(.65 * u) + 20. * np.exp(-.5 * (axis / .92)**2)
    mask = np.float32((x > 8) & (x < 180) & (abs(y - 84) > 1))

    def apply(tint):
        lab = np.dstack((source, np.where(mask, 6., tint), np.where(mask, -2., -tint))).astype(np.float32)
        before = lab.copy()
        hair._flow(lab, mask, 1.3, {"hair_silk": 100.})
        np.testing.assert_array_equal(lab[mask == 0], before[mask == 0])
        np.testing.assert_array_equal(lab[mask > 0, 1:], before[mask > 0, 1:])
        return lab[mask > 0]

    np.testing.assert_allclose(apply(85.), apply(-65.), atol=1.e-5, rtol=0.)
    stripe = np.exp(-.5 * ((u - 112.) / .9)**2)
    lab = np.dstack((27. + 2.2 * np.cos(.65 * u) + 18. * stripe, 10. * stripe, -6. * stripe))
    original = lab.copy()
    hair._flow(lab, np.ones_like(y), 1.3, {"hair_silk": 100.})
    np.testing.assert_allclose(lab[20:-20, 20:-20, 1:], original[20:-20, 20:-20, 1:], atol=.02)


def test_groom_ignores_content_under_exclusions_and_has_no_spurious_colour_cast():
    y, x = np.indices((120, 140), dtype=np.float32)
    mask = np.float32((x > 13) & (x < 127) & (abs(y - 60.) > 3.))
    hair_y = 32. + 3. * np.sin(.8 * (x + .2 * y))
    bright = np.where(mask, hair_y, 98.)
    dark = np.where(mask, hair_y, 0.)
    a, b = _flow(bright, mask), _flow(dark, mask)
    np.testing.assert_array_equal(a[mask == 0], bright[mask == 0])
    np.testing.assert_array_equal(a[mask > 0], b[mask > 0])
    src = np.full((*x.shape, 3), [.051, .084, .102], np.float32)
    out = hair._tile(src, mask, None, None, GROOM, 1.)
    np.testing.assert_allclose(out, src, atol=1.e-6)


def test_adding_a_tiny_strand_setting_has_no_jump_at_zero():
    y, x = np.indices((125, 156), dtype=np.float32)
    source = 28. + 3. * np.cos(.75 * x) + 19. * np.exp(-.5 * ((y - 50. - .1 * x) / .8) ** 2)
    pure = _flow(source, values={"hair_silk": 100.})
    mixed = _flow(source, values={"hair_silk": 100., "hair_strand": .001})
    assert abs(pure - mixed).max() < .001


@pytest.mark.parametrize("scale, settings", [(.68, {"hair_silk": 100.}), (3.7, GROOM)])
def test_native_finish_tiles_match_whole_frame_and_protect_alpha(monkeypatch, scale, settings):
    # Cross both production seams, including the extended robust tensor support.
    h, w = 840, 1216
    y, x = np.indices((h, w), dtype=np.float32)
    light = .28 + .04 * np.cos(.4 * (x + 15. * np.cos(.04 * y)))
    light += .15 * np.exp(-.5 * ((y - 419. - .08 * (x - 608.)) / 1.6) ** 2)
    source = np.dstack((light, light * .84, light * .72))
    frame = hair_view.Frame(w, h, (0, 0, w, h), w, h, None, None, 485. * scale)
    support = SimpleNamespace(frame=frame, rect=(0, 0, w, h), ends=None,
                              matte=np.full((h, w), 255, np.uint8), progress=np.zeros((h, w), np.uint8))
    monkeypatch.setattr(hair, "_support", lambda *args: support)
    alpha = np.ones((h, w), np.float32)
    alpha[315:405, 574:584] = .5
    actual = hair.finish(SimpleNamespace(alpha=alpha), source, {}, settings)
    mask = np.float32(alpha == 1.)
    expected = hair._tile(source, mask, None, support, settings, scale)
    np.testing.assert_array_equal(actual[mask == 0], source[mask == 0])
    np.testing.assert_allclose(actual, expected, atol=1. / 1024.)


@pytest.mark.parametrize("scale", [1.8, 3.7])
def test_interrupted_locks_use_the_same_grid_on_both_sides_of_a_tile(monkeypatch, scale):
    h, w = 177, 571
    _, y, _, _ = _interrupted_group(scale, -.79, (h, w))
    rgb = np.repeat((y * .01)[..., None], 3, axis=-1)
    alpha = np.ones_like(y)
    alpha[31:125, 349] = .25
    matte = np.full((h, w), 255, np.uint8)
    frame = hair_view.Frame(w, h, (0, 0, w, h), w, h, None, None, 485. * scale)
    support = SimpleNamespace(frame=frame, rect=(0, 0, w, h), ends=None,
                              matte=matte, progress=np.zeros_like(matte))
    monkeypatch.setattr(hair, "_support", lambda *args: support)
    # Force one off-grid origin. Keep this small enough for routine CPU tests.
    monkeypatch.setattr(hair, "_tile_extent", lambda size, limit: 287 if size == w else size)
    settings = {"hair_silk": 100.}
    doc = SimpleNamespace(alpha=alpha)
    actual = hair.finish(doc, rgb, {}, settings)
    expected = hair._tile(rgb, np.float32(alpha == 1.), None, support, settings, scale)
    np.testing.assert_array_equal(actual[alpha < 1.], rgb[alpha < 1.])
    np.testing.assert_allclose(actual, expected, atol=1.e-5)
    # A no-op would hide a registration error on an inactive crop.
    monkeypatch.setattr(hair, "_profile_delta", lambda y, *args: np.zeros_like(y))
    control = hair._tile(rgb, np.float32(alpha == 1.), None, support, settings, scale)
    assert abs(control[:, 287:] - expected[:, 287:]).max() > .003


@pytest.mark.parametrize("method", [cv2.INTER_LINEAR, cv2.INTER_CUBIC])
def test_subpixel_donors_are_independent_of_tile_origin(method):
    y, x = np.indices((48, 1253), np.float32)
    src = np.sin(x * 1.38) + np.cos(y * 1.16)
    # Just above a half step on the interpolation grid. Adding a large
    # column index first would round the fraction onto the other side.
    dx = np.full_like(x, .01565)
    dy = np.full_like(y, -.21)
    start = 1163
    crop = np.s_[:, start:]
    reference = hair._shift(src, dx, dy, method)
    shifted = hair._shift(src[crop], dx[crop], dy[crop], method)
    np.testing.assert_allclose(reference[:, start + 4:], shifted[:, 4:], atol=1.e-6)


def test_crest_graph_keeps_polarity_and_direction_on_both_sides():
    shape = 25, 48
    cols = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19, 32, 34, 36], np.int32)
    indices = np.r_[np.int32(0), 12 * shape[1] + cols]
    values = np.float32([0, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1])
    n = len(cols)
    signs = np.ones_like(values)
    for flip in (False, True):
        if flip:
            signs[1::2] *= -1.
        link, gain = hair._ridge_links(shape, indices, (signs, np.zeros_like(signs)),
                                      values, abs(values), signs * .2)
        # Walk to the right despite sign changes. Both a polarity
        # reversal and a gap must terminate the path.
        for seq in ((1, 2, 3, 4, 5), (6, 7, 8, 9), (10, 11, 12)):
            for path in (seq, seq[::-1]):
                forward = path[1] > path[0]
                index = path[0] + n * int((signs[path[0]] > 0.) == forward)
                for expected in path[1:]:
                    assert gain[index] > .9
                    index = link[index]
                    assert (index - 1) % n + 1 == expected
                assert link[index] == 0 and gain[index] == 0.


def test_streamline_tracing_is_independent_of_eigenvector_sign():
    y, x = np.indices((160, 220), dtype=np.float32)
    source = 34. + 3. * np.cos(.9 * x + 8. * np.sin(y * .1)) + 2. * np.sin(y * .8)
    guide = hair._luma_guide(source, 1.)
    # A high-frequency pattern alone does not establish a broad lock.
    assert np.std(hair._lock_relief(source, np.ones_like(source), 1., guide)) < .1
    # Interrupt a visible lock. Its endpoints should reconnect from
    # both directions, regardless of the orientation convention.
    crest = 7. * np.cos(.21 * x + .61 * np.sin(.1 * y))
    gap = np.exp(-.5 * ((y - 85.) / 2.7)**2)
    source += crest * (1. - gap)
    tx, ty, coherence = hair._bundle_field(source, np.ones_like(source), 1.)
    sign = np.float32(np.where((x + y) % 2, 1., -1.))
    mask = np.ones_like(source)
    first = hair._lock_relief(source, mask, 1., (tx, ty, coherence))
    second = hair._lock_relief(source, mask, 1., (sign * tx, sign * ty, coherence))
    centre = (gap > .82) & (abs(crest) > 5.) & (x > 20) & (x < 200)
    assert np.mean((np.sign(crest) * first)[centre]) > .4
    np.testing.assert_allclose(first, second, atol=1.e-5)


@pytest.mark.parametrize("settings", [GROOM, dict(GROOM, hair_lustre=76.)])
def test_separated_locks_skip_the_empty_interior_and_keep_their_halos(monkeypatch, settings):
    h, w = 320, 916
    y, x = np.indices((h, w), dtype=np.float32)
    light = .26 + .05 * np.sin(.25 * x + .03 * y) + .025 * np.cos(.83 * x)
    source = np.dstack((light, light * .8, light * .7))
    matte = np.zeros((h, w), np.uint8)
    matte[53:235, 92:235] = 255
    matte[115:269, 695:827] = 235
    frame = hair_view.Frame(w, h, (0, 0, w, h), w, h, None, None, 485.)
    support = SimpleNamespace(frame=frame, rect=(0, 0, w, h), ends=None,
                              matte=matte, progress=np.zeros_like(matte))
    monkeypatch.setattr(hair, "_support", lambda *args: support)
    tile = hair._tile
    sizes = []

    def measured(image, *args):
        sizes.append(image.shape[0] * image.shape[1])
        return tile(image, *args)

    monkeypatch.setattr(hair, "_tile", measured)
    actual = hair.finish(SimpleNamespace(alpha=None), source, {}, settings)
    assert len(sizes) == 2 and sum(sizes) < h * w * .5
    np.testing.assert_array_equal(actual[matte == 0], source[matte == 0])
    expected = tile(source, np.float32(matte) / 255., None, support, settings, 1.)
    assert np.max(abs(actual - source)) > .002
    np.testing.assert_allclose(actual, expected, atol=1. / 1024.)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_groom_keeps_occluded_ends_but_skips_a_detached_second_head(monkeypatch, sign):
    h, w, unit = 300, 460, 100.
    frame = hair_view.Frame(w, h, (0, 0, w, h), w, h,
                            np.float32([230., 115.]), np.float32([1., 0.]), unit)
    x, y = frame.grid()
    x *= sign
    scalp = (abs(x) < .64) & (y > -.92) & (y < -.22)
    loose = (abs(x - .53) < .19) & (y > .51) & (y < 1.52)
    other = (abs(x - 1.68) < .42) & (abs(y + .16) < .83)
    matte = np.uint8(scalp | loose | other) * 255
    points = np.zeros((478, 2), np.float32)
    angle = np.linspace(0., 2. * np.pi, len(hair._OVAL), endpoint=False)
    points[hair._OVAL, 0] = (230. + 48. * np.cos(angle)) / (w - 1)
    points[hair._OVAL, 1] = (126. + 53. * np.sin(angle)) / (h - 1)
    support = SimpleNamespace(frame=frame, rect=(0, 0, w, h), ends=None,
                              matte=matte, progress=np.zeros_like(matte))
    monkeypatch.setattr(hair, "_support", lambda *args: support)
    light = .31 + .06 * np.sin(27. * x - 8. * y) + .025 * np.sin(112. * x)
    # Each component contains a transverse interruption. The selected
    # locks should respond even when the lower lock is disconnected.
    for location in (-.55, 1.03):
        light += .145 * np.exp(-.5 * np.square((y - location) * 135.))
    src = np.dstack((light, .9 * light, .7 * light))

    def finish(settings):
        return hair.finish(SimpleNamespace(alpha=None), src, {"landmarks": points}, settings)

    alone = finish(GROOM)
    gloss = finish({"hair_lustre": 80.})
    mixed = finish(dict(GROOM, hair_lustre=80.))
    for region in (scalp, loose):
        assert abs(alone[region] - src[region]).max() > .004
    np.testing.assert_array_equal(alone[other], src[other])
    # The unrelated controls retain their own masks in a combined recipe.
    assert abs(gloss[other] - src[other]).max() > .001
    np.testing.assert_allclose(mixed[other], gloss[other], atol=1.e-5)
    np.testing.assert_array_equal(support.matte, np.uint8(scalp | loose | other) * 255)
