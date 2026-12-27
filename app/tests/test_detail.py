"""Image-level checks of detail controls and the optional OpenCL fallback."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from qingying import detail, engine, gpu, recipe


@pytest.fixture
def noisy():
    image = np.full((256, 380, 3), .33, np.float32)
    image[:,190:] = (.60, .55, .49)
    image += np.random.default_rng(310).normal(0., .042, image.shape).astype(np.float32)
    return engine.Document("noise.png", engine.srgb_to_linear(image))


def test_luminance_and_chroma_are_independent_and_edge_aware(noisy):
    source = engine.render(noisy, {})
    smooth_l = engine.render(noisy, {"denoise_luma": 85})
    smooth_c = engine.render(noisy, {"denoise_chroma": 92})
    y0, yl, yc = [x @ detail._LUMA for x in (source, smooth_l, smooth_c)]
    np.testing.assert_allclose(yc, y0, atol=4e-7)
    np.testing.assert_allclose(smooth_l[..., 0]-yl, source[..., 0]-y0, atol=4e-7)
    assert yl[:, :150].std() < .48 * y0[:, :150].std()
    assert (smooth_c[..., 0]-yc)[:, :150].std() < .40 * (source[..., 0]-y0)[:, :150].std()
    assert yl[:, 190].mean() - yl[:, 189].mean() > .13


def test_denoising_tiles_match_whole_frame(noisy, monkeypatch):
    h, w = 603, 527
    source = np.random.default_rng(6).uniform(.29, .42, (h, w, 3)).astype(np.float32)
    source[200:545, 210:] += .17
    doc = engine.Document("source.png", source)
    p = {"denoise_chroma": 100, "denoise_luma": 90, "sharpness": 30, "sharp_mask": 24}
    reference = engine.render(doc, p)
    tiles = detail._tiles
    monkeypatch.setattr(detail, "_tiles", lambda shape, **kwargs: tiles(shape, budget=120_000, **kwargs))
    np.testing.assert_allclose(engine.render(doc, p), reference, atol=2.e-6)


def test_transparent_pixels_do_not_contaminate_denoise(noisy):
    alpha = np.ones(noisy.rgb.shape[:2], np.float32)
    alpha[..., :128] = 0
    noisy.alpha = alpha
    original = noisy.rgb.copy()
    result, returned = engine.render_with_alpha(noisy, dict(denoise_luma=90, denoise_chroma=90))
    np.testing.assert_array_equal(returned, alpha)
    np.testing.assert_array_equal(noisy.rgb, original)
    np.testing.assert_array_equal(result[:, :128], engine.render(noisy, {})[:, :128])


def test_shoulder_is_monotone_and_preserves_linear_ratios():
    levels = np.linspace(0., 1., 257, dtype=np.float32)
    pixels = levels[None, :, None] * np.array([1., .8, .65], np.float32)
    d = engine.Document("gradient.png", pixels)
    ordinary = engine.render(d, {"exposure": 1.5})
    protected = engine.render(d, {"exposure": 1.5, "highlight_rolloff": 80})
    assert (ordinary[..., 0] > .99999).sum() > 100
    assert np.all(np.diff(protected[0, :, 0]) > 0.)
    linear = engine.srgb_to_linear(protected)
    np.testing.assert_allclose(linear[..., 1], linear[..., 0] * .8, atol=5.e-7)
    np.testing.assert_allclose(protected[:, :42], ordinary[:, :42], atol=1.e-7)


def test_sharp_mask_reduces_flat_patch_noise_without_disabling_real_edges(noisy):
    reference = engine.render(noisy, {})
    normal = engine.render(noisy, dict(sharpness=80))
    guarded = engine.render(noisy, dict(sharpness=80, sharp_mask=100))
    quiet = np.abs(guarded[:, :160] - reference[:, :160]).mean()
    baseline = np.abs(normal[:, :160] - reference[:, :160]).mean()
    edge = np.abs(guarded[:, 188:192] - reference[:, 188:192]).mean()
    assert quiet < .15 * baseline and edge > 5 * quiet
    np.testing.assert_array_equal(engine.render(noisy, dict(sharp_mask=80)), reference)


@pytest.mark.parametrize("name,value", [
    ("denoise_luma", 52), ("denoise_chroma", 56), ("dehaze", 30), ("dehaze", -40),
    ("clarity", 40), ("clarity", -35), ("highlight_rolloff", 70),
])
def test_controls_affect_pixels_invalidate_cache_and_replay(name, value, noisy, tmp_path):
    initial = noisy.rgb.copy()
    cache = engine.RenderCache()
    before = engine.render_with_alpha(noisy, {"exposure": 1.5}, cache=cache)[0]
    p = {"exposure": 1.5, name: value}
    after = engine.render_with_alpha(noisy, p, cache=cache)[0]
    assert np.abs(after-before).max() > .001
    assert cache.hits == 0 and cache.misses == 2
    assert not np.shares_memory(after, noisy.rgb)
    np.testing.assert_array_equal(noisy.rgb, initial)
    noisy.source_hash = "0" * 64
    target = tmp_path / "detail.json"
    recipe.save_recipe(target, noisy, p)
    reopened = recipe.load_recipe(target)
    np.testing.assert_array_equal(engine.render(noisy, reopened["params"]), after)


@pytest.mark.parametrize("shape", [(1,1,3),(1,93,3),(72,1,3),(2,2,3),(9,7,3)])
def test_tiny_inputs_stay_finite(shape):
    doc = engine.Document("tiny.tif", np.full(shape, .3, dtype=np.float32))
    p = dict(denoise_luma=78, denoise_chroma=92, sharp_mask=80, sharpness=44, clarity=65, dehaze=80)
    result, _ = engine.render_with_alpha(doc, p)
    assert result.shape == shape and np.isfinite(result).all()


def test_denoise_cancellation_works_inside_operator(noisy):
    cancelled = []

    def stop():
        cancelled.append(True)
        raise engine.RenderCancelled()

    with pytest.raises(engine.RenderCancelled):
        detail.denoise_linear(noisy.rgb, noisy.alpha, 20, 50, stop)
    assert cancelled == [True]


def test_gpu_initialization_failure_disables_rediscovery_for_each_frame(noisy, monkeypatch):
    monkeypatch.setenv("QINGYING_GPU", "1")
    monkeypatch.setattr(gpu, "_CTX", None)
    monkeypatch.setattr(gpu, "STATUS", {"device": None, "calls": 0, "fallbacks": [], "unavailable": None})
    attempts = []
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    monkeypatch.setattr(gpu, "_devices", lambda _: attempts.append(True) or [])
    first = engine.render(noisy, dict(contrast=8))
    assert not gpu.enabled() and gpu.STATUS["unavailable"]
    second = engine.render(noisy, dict(contrast=8))
    np.testing.assert_array_equal(first, second)
    assert len(attempts) == 1
    gpu.retry()
    assert gpu.enabled()
    engine.render(noisy, dict(contrast=8))
    assert len(attempts) == 2


def test_high_iso_raw_needs_measured_noise_before_raising_auto_limits():
    from qingying import analysis
    noise = np.random.default_rng(70).uniform(-.085, .085, (294, 420)).astype(np.float32)
    rgb = np.dstack((.45 + noise, .46 + noise * 0., .49 - noise))

    def suggest(iso, raw, noisy=True):
        data = rgb if noisy else np.full_like(rgb, .5)
        doc = engine.Document("raw-probe", engine.srgb_to_linear(data),
                              metadata={"iso_speed": iso, "raw": raw})
        return analysis.analyze_document(doc, strength=92, intent="balance",
                                         include_face=False)["patch"]

    high = suggest(32000, True)
    normal = suggest(32000, False)
    assert high["denoise_luma"] == 66.0 and high["denoise_chroma"] == 84.4
    assert normal["denoise_luma"] == 46.5 and normal["denoise_chroma"] == 62.8
    assert suggest(32000, True, False)["denoise_chroma"] == normal["denoise_chroma"]
    assert suggest(6400, True) == suggest(6400, False)
    assert suggest(12800, True)["denoise_chroma"] < high["denoise_chroma"]


def test_coherent_midfrequency_texture_survives_strong_noise_reduction(monkeypatch):
    h, w = 600, 825
    _, x = np.mgrid[:h, :w]
    wave = np.sin(2 * np.pi * x / 18.).astype(np.float32)
    source = .5 + (x > w//2) * .065 * wave
    noise = np.random.default_rng(73).normal(0., .075, size=(h, w)).astype(np.float32)
    observed = source + noise
    sigma = detail._noise(observed, False)
    result = observed + detail._noise_delta(observed, sigma, .66, False, 1.)
    area = np.s_[60:-60, 500:-55]
    signal = np.mean((result[area] - .5) * wave[area])
    original = np.mean((source[area] - .5) * wave[area])
    assert .68 < signal / original < 1.02
    assert result[:, :310].std() < .33 * noise[:, :310].std()
    # Confirm the coarse confidence map does not introduce tile seams.
    rgb = engine.srgb_to_linear(np.repeat(observed[..., None], 3, axis=2))
    whole = detail.denoise_linear(rgb, None, 66, 84, lambda: None)
    tiles = detail._tiles
    monkeypatch.setattr(detail, "_tiles", lambda shape, **kw: tiles(shape, budget=120000, **kw))
    striped = detail.denoise_linear(rgb, None, 66, 84, lambda: None)
    np.testing.assert_allclose(striped, whole, atol=2e-6)


def test_excess_shadow_grain_preserves_diagonal_hairs_and_point_lights(monkeypatch):
    reference = np.full((382, 666), .165, np.float32)
    reference[:, 380:] = .5
    y = np.arange(43, 165)
    for k in range(4):
        reference[y, y + 55 * k] += .12 + .085 * k
    lights = np.arange(142, 371, 38)
    reference[235, lights] = 1.
    rng = np.random.default_rng(144)
    sigma = np.clip(.026 + .062 * (.46 - reference) / .32, .0415, .076)
    noisy = np.clip(reference + rng.normal(size=reference.shape).astype(np.float32) * sigma, 0., 1.)
    sigmas = detail._noise(noisy, False)
    weight = detail._shadow_weight(noisy, sigmas, .66)
    assert weight > .95
    old = noisy + detail._noise_delta(noisy, sigmas, .66, False, 1.)
    new = noisy + detail._noise_delta(noisy, sigmas, .66, False, 1., shadow_weight=weight)
    assert new[254:, :340].std() < old[254:, :340].std() * .68
    assert np.mean((new - reference) ** 2) < np.mean((old - reference) ** 2) * .65
    for k in range(4):
        x = y + 55 * k
        def contrast(frame):
            return float((frame[y, x] - frame[y, x + 6]).mean())
        assert contrast(new) > .85 * contrast(old) > .03
    np.testing.assert_allclose(new[235, lights], old[235, lights], atol=1.e-6)
    np.testing.assert_allclose(new[:, 415:], old[:, 415:], atol=1.e-6)
    # All tiles must use the same shadow estimate even when a strip has
    # only one type of signal. No sharp transitions at the strip boundary.
    rgb = engine.srgb_to_linear(np.repeat(noisy[..., None], 3, axis=2))
    whole = detail.denoise_linear(rgb, None, 66, 0, lambda: None)
    tiles = detail._tiles
    monkeypatch.setattr(detail, "_tiles", lambda shape, **kw: tiles(shape, budget=90000, **kw))
    striped = detail.denoise_linear(rgb, None, 66, 0, lambda: None)
    np.testing.assert_allclose(striped, whole, atol=2.e-6)


def test_shadow_noise_estimate_requires_two_tonal_ranges_and_measured_excess():
    rng = np.random.default_rng(552)
    noise = rng.normal(0., .06, size=(330, 610)).astype(np.float32)
    image = np.full(noise.shape, .165, np.float32)
    image[:, 265:] = .5
    for sample in (image, image + .06 * noise, image + noise, .18 + noise, .51 + noise):
        assert not detail._shadow_weight(sample, detail._noise(sample, False), 1.)
    image[:, :265] += noise[:, :265] * 1.5
    image[:, 265:] += noise[:, 265:] * .68
    estimate = detail._noise(image, False)
    assert not detail._shadow_weight(image, estimate, .4)
    assert detail._shadow_weight(image, estimate, .7) > .8
    assert not detail._shadow_weight(image[:3, :10], estimate, .7)
