"""Opt-in metering and spatial/printing invariants of the six real film recipes."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from qingying import film, film_cpu, film_presets, engine


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("QINGYING_FILM_BACKEND", "cpu")
    yield
    film.close_engine()


def light_background(level):
    frame = np.full((120, 160, 3), .013, "f4")
    frame[24:85, 80:105] = level
    return frame


def test_optional_meter_distinguishes_underexposure_flash_stage_and_high_key():
    dark = film_cpu.exposure_ev(light_background(.026))
    flash = film_cpu.exposure_ev(light_background(.74))
    red = film_cpu.exposure_ev(light_background([.994, .05, .025]))
    high = film_cpu.exposure_ev(np.full((120, 160, 3), .78, "f4"))
    assert 1. < dark < 1.6
    assert 0 < red < flash < .35
    assert -.56 < high < 0
    assert film_cpu.exposure_ev(np.full((60, 80, 3), .18, "f4")) == pytest.approx(0, abs=1e-6)


def test_optional_meter_is_continuous_around_a_diffuse_highlight():
    estimates = np.array([film_cpu.exposure_ev(light_background(v)) for v in np.linspace(.425, .475, 21)])
    assert np.max(np.abs(np.diff(estimates))) < .01
    assert np.all(np.diff(estimates) <= 0)


@pytest.mark.parametrize("area, light", [(.002, [.99, .04, .014]), (.03, .19), (.5, .19)])
def test_optional_meter_does_not_jump_when_a_light_crosses_a_rank(area, light):
    frame = np.full((200, 200, 3), .001, "f4")
    # A bright patch growing by one pixel on an otherwise dark stage.
    y, x = np.indices(frame.shape[:2])
    order = np.argsort(((x - 100) ** 2 + (y - 100) ** 2).ravel())
    count = round(len(order) * area)
    frame.reshape(-1, 3)[order[:count - 3]] = light
    readings = []
    for point in order[count - 3:count + 4]:
        frame.reshape(-1, 3)[point] = light
        readings.append(film_cpu.exposure_ev(frame))
    assert np.max(np.abs(np.diff(readings))) < .012


def test_dark_backdrop_and_a_small_specular_do_not_force_maximum_lift():
    original = np.full((300, 300, 3), .001, "f4")
    original[60:140, 100:165] = [.07, .04, .03]
    original[45:69, 108:132] = .93
    assert 0 < film_cpu.exposure_ev(original) < .4


@pytest.mark.parametrize("key", tuple(film_presets.PRESETS))
def test_canonical_preset_does_not_meter_and_opt_in_keeps_ev_trim_independent(monkeypatch, key):
    src = light_background([.98, .43, .05])
    before = src.copy()
    doc = engine.Document("", src)
    params = film_presets.patch(key)
    assert not params["film_auto_exposure"]
    calls = []
    meter = film_cpu.exposure_ev
    def record(frame):
        calls.append(meter(frame))
        return calls[-1]
    monkeypatch.setattr(film_cpu, "exposure_ev", record)
    baseline = engine.render(doc, params)
    assert not calls
    auto = engine.render(doc, {**params, "film_auto_exposure": True, "film_exposure": -.24})
    assert len(calls) == 1
    reference = engine.render(doc, {**params, "film_exposure": calls[0] - .24})
    np.testing.assert_array_equal(auto, reference)
    np.testing.assert_array_equal(src, before)
    assert np.mean(np.abs(baseline-auto)) > .002


@pytest.mark.parametrize("key", tuple(film_presets.PRESETS))
def test_grain_is_reproducible_and_concentrated_in_midtones(key):
    src = np.empty((240, 480, 3), "f4")
    src[:, :160], src[:, 160:320], src[:, 320:] = .001, .18, .995
    settings = {**film_presets.patch(key), "film_grain": 0., "film_halation": 0.}
    clean = film.apply_film(src, settings)
    grain = film.apply_film(src, {**settings, "film_grain": 50.})
    np.testing.assert_array_equal(grain, film.apply_film(src, {**settings, "film_grain": 50.}))
    delta = grain - clean
    mid = delta[:, 160:320]
    assert abs(mid.mean()) < .0003
    assert mid.std() > 1.8 * max(delta[:, :160].std(), delta[:, 320:].std())
    assert np.max(np.ptp(mid, axis=2)) < 5e-6


@pytest.mark.parametrize("key", tuple(film_presets.PRESETS))
def test_paper_and_glow_are_independent_of_manual_grading(key):
    src = np.full((126, 384, 3), .05, "f4")
    src[:, 192:] = .95
    settings = {**film_presets.patch(key), "film_grain": 0., "film_halation": 0.}
    clean = film.apply_film(src, settings)
    halo = film.apply_film(src, {**settings, "film_halation": 70.})
    delta = halo-clean
    assert np.max(np.abs(delta[:, :130])) < 1e-6
    assert delta[:, 191, 0].mean() > delta[:, 191, 2].mean() + .0005
    assert np.abs(delta[:, 186]).mean() < np.abs(delta[:, 191]).mean()
    print_film = film.apply_film(src, {**settings, "film_auto_paper": False, "film_paper": "kodak_2393"})
    if key == "chrome_100":
        np.testing.assert_array_equal(print_film, clean)
    else:
        assert np.mean(np.abs(print_film-clean)) > .001


@pytest.mark.parametrize("fmt", [3., 36., 300.])
@pytest.mark.parametrize("use, radius", [("photo", .065), ("cine", .050)])
def test_glow_scratch_reuse_preserves_two_scales_and_highlight_subtraction(fmt, use, radius):
    src = np.random.default_rng(21).random((174, 259, 3), dtype=np.float32)
    src.flags.writeable = False
    gain = np.float32(1.23)
    y = np.clip((src @ film_cpu._Y) * gain - .26, 0., 8.)
    sigma = max(.55, radius * max(y.shape) / fmt)
    scale = min(1., 2.8 / sigma)
    size = tuple(round(x * scale) for x in y.shape[::-1])
    small = cv2.resize(y, size, interpolation=cv2.INTER_AREA)
    inner = cv2.GaussianBlur(small, (0, 0), sigma * scale)
    outer = cv2.GaussianBlur(small, (0, 0), sigma * scale * 1.65)
    reference = cv2.addWeighted(inner, .72, outer, .28, 0)
    reference = np.maximum(0., cv2.resize(reference, y.shape[::-1]) - y)
    np.testing.assert_array_equal(film_cpu._glow_field(src, gain, fmt, {"use": use}), reference)
