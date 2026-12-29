"""Behaviour at colour layer, recipe, preview cache and batch boundaries."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from threading import get_ident
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from qingying import auto_grade, engine, film_presets, raw_balance, recipe, segmentation, styles, sync
from qingying.preview_cache import PreviewCache

DIRECTIONS = tuple(auto_grade.DIRECTIONS)


def chart(width=250, height=120):
    hue = np.linspace(0, 360, width, endpoint=False, dtype="f4")
    value = np.linspace(.001, 1, height, dtype="f4")[:, None]
    hsv = np.empty((height, width, 3), "f4")
    hsv[..., 0] = hue
    hsv[..., 1] = (np.arange(height) % 5)[:, None] * .25
    hsv[..., 2] = value
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def document(rgb, alpha=None):
    return engine.Document("", engine.srgb_to_linear(rgb), alpha=alpha)


def parameters(key, amount=80):
    return {"filter_style": key, "filter_amount": amount}


def test_new_directions_are_existing_recipe_choices_without_new_controls():
    assert len(DIRECTIONS) == 6
    catalog = styles.get_style_catalog()["filters"]
    new = [c for c in catalog if c["id"].startswith("auto_")]
    assert tuple(c["id"] for c in new) == DIRECTIONS
    assert all(c["category"] == "自适应调色" and c["default_amount"] == 80 for c in new)
    assert all(set(parameters(key)) <= set(sync.group_keys(["look"])) for key in DIRECTIONS)
    assert set(DIRECTIONS).issubset(recipe.parameter_schema()["properties"]["filter_style"]["enum"])
    for entry in film_presets.catalog():
        assert entry["parameters"]["filter_style"] == "none"
        assert not entry["parameters"]["filter_amount"]


@pytest.mark.parametrize("key", DIRECTIONS)
def test_curve_preserves_neutral_ramp_endpoints_and_tonal_order(key):
    pixels = np.linspace(0, 1, 4096, dtype="f4")
    rgb = np.broadcast_to(pixels[None, :, None], (4, len(pixels), 3)).copy()
    result = styles.apply_filter(rgb, key, 100)
    assert np.max(np.ptp(result, axis=2)) < 2e-6
    assert np.all(np.diff(result, axis=1) > 0)
    np.testing.assert_allclose(result[:, [0, -1]], rgb[:, [0, -1]], atol=1e-6)


@pytest.mark.parametrize("key", DIRECTIONS)
def test_full_gamut_chart_and_strength_do_not_damage_the_base(key):
    rgb = chart()[:, ::-1]
    base = rgb.copy()
    assert styles.apply_filter(rgb, key, 0) is rgb
    full = styles.apply_filter(rgb, key, 100)
    half = styles.apply_filter(rgb, key, 50)
    assert full.dtype == np.float32 and full.flags.c_contiguous
    assert np.isfinite(full).all() and 0 <= full.min() <= full.max() <= 1
    np.testing.assert_allclose(half, (base + full) * .5, atol=1e-7)
    np.testing.assert_array_equal(rgb, base)
    assert np.abs(base - full).mean() > .004


@pytest.mark.parametrize("key", DIRECTIONS)
def test_identical_swatches_are_protected_by_location_without_setting_a_target_complexion(monkeypatch, key):
    colours = [[.19, .12, .08], [.78, .49, .37], [.88, .75, .65], [.56, .39, .27], [.22, .35, .45]]
    rgb = np.broadcast_to(np.asarray(colours, "f4")[None], (96, len(colours), 3)).copy()
    guard = np.zeros(rgb.shape[:2], "f4")
    guard[:48] = 1
    monkeypatch.setattr(segmentation, "semantic_mask", lambda doc, kind: guard)
    doc = document(rgb)
    before = engine.render(doc, {})
    after = engine.render(doc, parameters(key, 100))
    def lab(image):
        return cv2.cvtColor(image, cv2.COLOR_RGB2Lab)
    diff = lab(after) - lab(before)
    change = np.linalg.norm(diff[..., 1:], axis=2)
    assert change[:48].mean() < .65 * change[48:].mean()
    light = lab(after)[0, :, 0]
    assert light[0] < light[3] < light[1] < light[2]
    assert np.all(guard[:48] == 1) and not guard[48:].any()


def test_guard_unavailable_falls_back_locally_but_does_not_hide_cancellation(monkeypatch):
    doc = document(chart())
    def missing(*args):
        raise FileNotFoundError("offline")
    monkeypatch.setattr(segmentation, "semantic_mask", missing)
    expected = styles.apply_filter(engine.render(doc, {}), "auto_air", 80)
    np.testing.assert_allclose(engine.render(doc, parameters("auto_air")), expected, atol=2e-6)
    def cancel(*args):
        raise engine.RenderCancelled("superseded")
    monkeypatch.setattr(segmentation, "semantic_mask", cancel)
    with pytest.raises(engine.RenderCancelled):
        engine.render(doc, parameters("auto_air"))
    assert np.isfinite(engine.render(doc, parameters("fresh_mint"))).all()


def test_sync_remeasures_the_target_and_keeps_manual_settings():
    dark = np.full((150, 170, 3), .11, "f4")
    bright = np.full_like(dark, .84)
    for target in dark, bright:
        target[60:85, 50:120] = [.56, .42, .28]
    edits = recipe.validate_params({"exposure": .1, "temperature": 3., "tint": -4., "film_amount": 32.,
                                    "hair_lustre": 11., "skin_smooth": 7., "portrait_style": "mens_texture"})
    saved = deepcopy(edits)
    preset = sync.make_preset("Air", {**parameters("auto_air"), "exposure": 1.2}, ["look"])
    assert set(preset["values"]) == set(sync.group_keys(["look"]))
    outputs = []
    for target in dark, bright:
        doc = document(target)
        values, state, notes = sync.apply_preset(edits, {}, preset, doc=doc)
        assert not notes and values == {**edits, **parameters("auto_air")}
        assert sync.apply_preset(values, state, preset, doc=doc)[0] == values
        outputs.append(styles.apply_filter(target, values["filter_style"], values["filter_amount"])[70, 70])
    assert np.mean(np.abs(outputs[0] - outputs[1])) > .012
    assert edits == saved


def test_active_direction_uses_original_for_semantics_during_raw_batch():
    params = recipe.validate_params({"raw_kelvin": 5900, **parameters("auto_studio")})
    item = SimpleNamespace(path="x.nef", params=params, state={})
    assert raw_balance.delivery_kelvin(item) == 0
    params["filter_amount"] = 0
    assert raw_balance.delivery_kelvin(item) == 5900
    params.update(parameters("fresh_mint"))
    assert raw_balance.delivery_kelvin(item) == 5900


def test_preview_reuse_never_stales_a_direction_or_strength(monkeypatch):
    doc = document(chart())
    monkeypatch.setattr(segmentation, "semantic_mask", lambda d, k: np.zeros(d.rgb.shape[:2], "f4"))
    cache = PreviewCache()
    for key, amount in (("auto_cinema", 100), ("auto_air", 70), ("auto_air", 0),
                        ("auto_silver", 82), ("auto_silver", 82)):
        params = parameters(key, amount)
        rgb, _ = engine.render_with_alpha(doc, params, cache=cache)
        np.testing.assert_array_equal(rgb, engine.render(doc, params))
    assert cache.stage_hits["portrait"] and cache.stage_hits["finished"]


@pytest.mark.parametrize("key", DIRECTIONS)
def test_large_exports_are_seamless_when_tiled_and_can_be_interrupted(monkeypatch, key):
    rgb = chart(width=961, height=189)
    doc = document(rgb)
    def gradient(d, kind):
        return np.broadcast_to(np.linspace(0, 1, d.height, dtype="f4")[:, None], d.rgb.shape[:2]).copy()
    monkeypatch.setattr(segmentation, "semantic_mask", gradient)
    monkeypatch.setattr(auto_grade, "_TILE_PIXELS", 1_000_000)
    expected = engine.render(doc, parameters(key))
    monkeypatch.setattr(auto_grade, "_TILE_PIXELS", 9580)
    monkeypatch.setattr(auto_grade, "_PARALLEL_PIXELS", 0)
    monkeypatch.setattr(auto_grade, "_PARALLELISM", 3)
    actual = engine.render(doc, parameters(key))
    np.testing.assert_array_equal(actual, expected)
    calls = []
    caller = get_ident()
    def check():
        assert get_ident() == caller
        calls.append(True)
        if len(calls) == 4:
            raise engine.RenderCancelled()
    with pytest.raises(engine.RenderCancelled):
        styles.apply_filter(rgb, key, 60, source=doc, checkpoint=check)


@pytest.mark.parametrize("shape", [(1, 1), (1, 36000), (40000, 1), (17, 17)])
def test_extreme_aspect_ratios_do_not_require_a_model(shape):
    rgb = np.full((*shape, 3), .3, "f4")
    assert np.isfinite(styles.apply_filter(rgb, "auto_air", 100)).all()


def test_transparent_rgb_does_not_bias_partial_coverage_or_the_confidence_map(monkeypatch):
    rgb = chart(width=407, height=219)
    alpha = np.full(rgb.shape[:2], .55, "f4")
    alpha[:, 111:] = 0.
    seen = []
    def capture(d, kind):
        seen.append(d.rgb.copy())
        return np.zeros(d.rgb.shape[:2], "f4")
    monkeypatch.setattr(segmentation, "semantic_mask", capture)
    doc = document(rgb, alpha)
    result, out_alpha = engine.render_with_alpha(doc, parameters("auto_cinema"))
    np.testing.assert_array_equal(out_alpha, alpha)
    assert np.abs(result[:, :111] - rgb[:, :111]).mean() > .005
    rgb[:, 111:] = [1., .25, .23]
    other = engine.render(document(rgb, alpha), parameters("auto_cinema"))
    np.testing.assert_array_equal(seen[0], seen[1])
    np.testing.assert_array_equal(result[:, :111], other[:, :111])


def test_explicit_grading_scope_and_skin_protection_override_the_direction(monkeypatch):
    from qingying import regions
    doc = document(chart())
    person = np.zeros(doc.rgb.shape[:2], "f4")
    person[:, :100] = 1.
    monkeypatch.setattr(regions, "document_regions", lambda d, **kw: (person, person))
    monkeypatch.setattr(segmentation, "semantic_mask", lambda d, k: person)
    params = parameters("auto_air")
    base = engine.render(doc, {})
    full = engine.render(doc, params)
    for mode in ({"grade_scope": "background"}, {"skin_protect": 100.}):
        scoped = engine.render(doc, {**params, **mode})
        np.testing.assert_allclose(scoped[:, :100], base[:, :100], atol=2e-6)
        np.testing.assert_allclose(scoped[:, 100:], full[:, 100:], atol=2e-6)


def test_full_render_keeps_near_black_and_single_channel_highlight_steps(monkeypatch):
    rgb = chart()
    rgb[:10] = [1/255, 1/255, 1/255]
    rgb[10:20] = [254/255, .84, .69]
    rgb[20:30] = [.65, 254/255, .8]
    rgb[30:40] = [.84, .72, 254/255]
    monkeypatch.setattr(segmentation, "semantic_mask", lambda d, k: np.zeros(d.rgb.shape[:2], "f4"))
    doc = document(rgb)
    for key in DIRECTIONS:
        codes = np.rint(255 * engine.render(doc, parameters(key, 100)))
        assert codes[:10].min() == 1
        assert codes[10:40].max() <= 254


@pytest.mark.parametrize("key", DIRECTIONS)
def test_project_and_preset_round_trip_keep_manual_edits(tmp_path, key):
    from PIL import Image
    source = tmp_path / "source.png"
    Image.fromarray(np.rint(255 * chart()).astype(np.uint8)).save(source)
    doc = engine.load_document(source)
    edits = recipe.validate_params({"temperature": 8., "exposure": .25, **parameters(key, 61)})
    project = tmp_path / "result.qy"
    recipe.save_recipe(project, doc, edits)
    assert recipe.load_recipe(project)["params"] == edits
    path = sync.save_preset(tmp_path, sync.make_preset("colour", edits, ["look"]))
    p, _, warnings = sync.apply_preset({"exposure": -.3}, {}, sync.load_preset(path), doc=doc)
    assert not warnings and p["exposure"] == -.3 and p["temperature"] == 0.
    assert p["filter_style"] == key and p["filter_amount"] == 61
    assert engine.hash_file(source) == doc.source_hash


def test_documentary_separates_midtone_light_without_sharpening_fine_noise(monkeypatch):
    key = "auto_documentary"
    direction = auto_grade.DIRECTIONS[key]

    def contrast(period, settings):
        monkeypatch.setitem(auto_grade.DIRECTIONS, key, settings)
        line = .43 + .022 * np.cos(2 * np.pi * np.arange(320) / period)
        rgb = np.broadcast_to(line[None, :, None], (120, len(line), 3)).astype("f4")
        return styles.apply_filter(rgb, key, 100)[:, 30:-30].std()

    def gain(period):
        return contrast(period, direction) / contrast(period, replace(direction, structure=0.))

    assert 1.12 < gain(16) < 1.45
    assert abs(gain(2) - 1.) < .02
    assert abs(gain(320) - 1.) < .02


@pytest.mark.parametrize("key", ["auto_documentary", "auto_studio"])
def test_strong_edges_and_alpha_cutouts_do_not_get_bright_rims(key):
    rgb = np.full((160, 320, 3), .1, "f4")
    rgb[:, 160:] = .94
    result = styles.apply_filter(rgb, key, 100)
    for side in (result[:, :160], result[:, 160:]):
        assert np.ptp(side[..., 0]) < 1. / 255.
    alpha = np.zeros(rgb.shape[:2], "f4")
    alpha[:, :160] = .72
    guide = auto_grade._structure(rgb[..., 0], alpha, auto_grade.DIRECTIONS[key].structure)
    assert np.abs(guide[:, :160]).max() < 1e-5


def test_small_coloured_subject_does_not_switch_palette_across_adjacent_frames():
    # A coloured strip against grey grows through the old 95th percentile.
    # Track the same neutral wall as the subject enters the picture.
    rgb = np.full((80, 240, 3), .29, "f4")
    samples = []
    for width in range(22):
        rgb[:, :width] = [.85, .43, .11]
        samples.append(styles.apply_filter(rgb, "auto_cinema", 100)[40, 180])
    assert np.ptp(samples[0]) < 1e-6
    assert np.ptp(samples[-1]) > .03
    assert np.max(np.abs(np.diff(samples, axis=0))) < .015


@pytest.mark.parametrize("maximum", [255, 65535])
def test_prequantised_highlights_cannot_cross_the_last_rounding_threshold(maximum):
    # Linear-light resizing produces fractional codes between source levels.
    threshold = np.nextafter(np.float32((maximum - .5) / maximum), np.float32(0))
    ramp = np.linspace(.99, threshold, 256, dtype="f4")
    rgb = np.empty((72, ramp.size, 3), "f4")
    for index in range(3):
        strip = rgb[index*24:(index+1)*24]
        strip[..., index] = ramp
        strip[..., (index+1) % 3] = np.linspace(.4, .98, 24)[:, None]
        strip[..., (index+2) % 3] = .87
    for key in DIRECTIONS:
        graded = styles.apply_filter(rgb, key, 100)
        assert np.all(graded.max(axis=2) <= ramp)
        assert np.rint(graded * maximum).max() < maximum


def test_raw_noise_reduces_extra_chroma_only_with_measured_residuals(monkeypatch):
    monkeypatch.setattr(segmentation, "semantic_mask", lambda doc, kind: np.zeros(doc.rgb.shape[:2], "f4"))
    noise = np.random.default_rng(432).standard_normal((160, 256)).astype("f4")
    colour = noise[..., None] * np.array([1., -.18, -1.], "f4")

    def output(rgb, iso, raw=True):
        doc = document(rgb)
        doc.metadata.update(iso_speed=iso, raw=raw)
        return engine.render(doc, parameters("auto_studio", 100))

    noisy = .45 + .042 * colour
    clean = .45 + .002 * colour
    low = output(noisy, 100)
    high = output(noisy, 6400)
    np.testing.assert_array_equal(output(clean, 100), output(clean, 6400))
    np.testing.assert_array_equal(output(noisy, 6400, False), low)
    np.testing.assert_array_equal(output(noisy, 800), high)
    np.testing.assert_array_equal(output(noisy, None), high)
    np.testing.assert_array_equal(output(noisy, 0), high)
    np.testing.assert_array_equal(output(clean, None), output(clean, 100))

    def chroma(image):
        return np.std(image[..., 0] - image[..., 2])

    assert .94 < chroma(high) / chroma(noisy) < 1.04
    assert chroma(high) < .92 * chroma(low)
    # The colour layer still changes tone without erasing source variation.
    assert np.abs(high - noisy).mean() > .008


def test_lightness_texture_and_tiny_samples_do_not_imply_colour_noise():
    guide = np.random.default_rng(4).standard_normal((120, 155, 3)).astype("f4")
    guide *= np.array([.055, .004, .004], "f4")
    guide[..., 0] += .6
    valid = np.ones(guide.shape[:2], bool)
    metadata = {"raw": True, "iso_speed": 32000}
    assert auto_grade._chroma_noise(guide, valid, metadata) == 0.
    guide[..., 0] = .6
    guide[..., 1:] *= 8.
    assert auto_grade._chroma_noise(guide, valid, metadata) > .9
    valid[1:] = False
    assert auto_grade._chroma_noise(guide, valid, metadata) == 0.


@pytest.mark.parametrize("key", DIRECTIONS)
def test_shade_protects_the_background_and_follows_the_current_exposure(monkeypatch, key):
    rgb = np.empty((166, 250, 3), "f4")
    rgb[:] = [.83, .87, .91]
    rgb[30:136, 45:125] = [.31, .22, .17]
    guard = np.zeros(rgb.shape[:2], "f4")
    guard[45:120, 57:109] = 1.
    doc = document(rgb)
    monkeypatch.setattr(segmentation, "semantic_mask", lambda d, k: guard)
    direction = auto_grade.DIRECTIONS[key]
    scene = auto_grade._measure(rgb, None, guard, direction, {})
    assert scene.fill > .9
    expected = engine.render(doc, parameters(key, 100))
    with monkeypatch.context() as temporary:
        temporary.setattr(auto_grade, "_shade", lambda *args: 0.)
        off = engine.render(doc, parameters(key, 100))
    delta = expected - off
    assert .025 < delta[80, 80].mean() < .135
    assert np.max(np.abs(delta[5])) < .01
    # Increasing manual exposure can itself reveal the shaded subject.
    bright = engine.render(doc, {"exposure": 3.})
    assert auto_grade._measure(bright, None, guard, direction, {}).fill == 0.


def test_missing_sensitivity_needs_colour_noise_evidence_beyond_fine_texture():
    rng = np.random.default_rng(18)
    signal = rng.standard_normal((145, 231, 3)).astype("f4")
    signal[..., 0] *= .012
    signal[..., 1:] *= .007
    signal[..., 0] += .55
    valid = np.ones(signal.shape[:2], bool)
    # A mixed fine pattern has appreciable chroma, and just as much
    # lightness structure. Without ISO this is ambiguous.
    assert auto_grade._chroma_noise(signal, valid, {"raw": True}) == 0.
    signal[..., 0] = .55
    assert auto_grade._chroma_noise(signal, valid, {"raw": True}) > .9
    assert auto_grade._chroma_noise(signal, valid, {"raw": False}) == 0.


def test_previous_shadow_lift_reduces_fill_without_removing_the_selected_grade(monkeypatch):
    rgb = np.full((170, 240, 3), [.77, .81, .86], "f4")
    rgb[30:144, 40:155] = [.32, .20, .17]
    guard = np.zeros(rgb.shape[:2], "f4")
    guard[44:135, 56:139] = 1.
    doc = document(rgb)
    monkeypatch.setattr(segmentation, "semantic_mask", lambda d, k: guard)
    key = "auto_studio"
    direction = auto_grade.DIRECTIONS[key]
    fill = []
    for lift in (0., .03, .06, .09, .13):
        layer = rgb + lift
        scene = auto_grade._measure(layer, None, guard, direction, {}, doc)
        fill.append(scene.fill)
    assert fill[0] > .95 and fill[-1] == 0.
    assert np.all(np.diff(fill) <= 0.) and .2 < fill[2] < .75
    # A brighter background alone should not consume the subject's fill.
    changed = rgb.copy()
    changed[guard == 0] += .04
    assert auto_grade._measure(changed, None, guard, direction, {}, doc).fill > .95
    light = {"shadows": 100., "exposure": .30}
    corrected = engine.render(doc, light)
    result = engine.render(doc, {**light, **parameters(key)})
    with monkeypatch.context() as temporary:
        temporary.setattr(auto_grade, "_shade", lambda *args: 0.)
        no_fill = engine.render(doc, {**light, **parameters(key)})
    np.testing.assert_array_equal(result, no_fill)
    # The cool Studio highlights are still visible after the lift.
    change = (result - corrected)[0, 0]
    assert change[2] - change[0] > 1. / 255.
    with monkeypatch.context() as temporary:
        shade = auto_grade._shade
        temporary.setattr(auto_grade, "_shade", lambda *args: shade(*args[:3]))
        stacked = engine.render(doc, {**light, **parameters(key)})
    assert (stacked - result)[guard > 0].mean() > .02


@pytest.mark.parametrize("key", DIRECTIONS)
def test_lifting_exposure_or_shadows_keeps_brightening_a_shaded_subject(monkeypatch, key):
    rgb = np.full((58, 87, 3), [.77, .81, .86], "f4")
    guard = np.zeros(rgb.shape[:2], "f4")
    guard[12:46, 31:60] = 1.
    monkeypatch.setattr(segmentation, "semantic_mask", lambda d, k: guard)
    for level in (.15, .24, .36):
        rgb[guard > 0] = np.array([1.4, 1., .82]) * level
        doc = document(rgb)
        for name, limit in (("exposure", 1.5), ("shadows", 100.)):
            measured = []
            for value in np.linspace(0., limit, 13):
                p = {**parameters(key, 100), name: float(value)}
                center = engine.render(doc, p)[29, 45]
                measured.append(center @ np.array([.2126, .7152, .0722]))
            assert np.all(np.diff(measured) > 0.), (key, level, name, measured)


@pytest.mark.parametrize("key", DIRECTIONS)
def test_dark_raw_grade_separates_neutral_steps_without_changing_black_or_a_lamp(monkeypatch, key):
    ramp = np.linspace(0., .48, 220, dtype="f4")
    image = np.broadcast_to(ramp[None, :, None], (96, 220, 3)).copy()
    image[:9, 30:63] = .998
    doc = document(image)
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    p = parameters(key, 100)
    developed = engine.render(doc, p)
    doc.metadata["raw"] = True
    corrected = engine.render(doc, p)
    assert .018 < (corrected[45] - developed[45]).mean() < .105
    assert np.max(np.ptp(corrected, axis=2)) < 2e-6
    assert np.min(np.diff(corrected[45, :, 0])) > 0.
    assert corrected[:, 0].max() == 0.
    assert .99 < corrected[3, 35].min() and corrected.max() < .999
    np.testing.assert_allclose(engine.render(doc, parameters(key, 50)),
                               .5 * (engine.render(doc, {}) + corrected), atol=2e-6)


@pytest.mark.parametrize("bounds", [(.60, .96), (.16, .17), (.0, .02)])
def test_raw_grade_leaves_bright_frames_flat_fields_and_empty_shadows_alone(bounds):
    rgb = np.broadcast_to(np.linspace(*bounds, 185, dtype="f4")[None, :, None], (112, 185, 3))
    doc = document(rgb)
    for direction in auto_grade.DIRECTIONS.values():
        assert auto_grade._measure(rgb, None, None, direction, {"raw": True}, doc).lift == 0.


@pytest.mark.parametrize("key", ("auto_studio", "auto_documentary"))
def test_raw_shadow_density_separates_raised_blacks_but_keeps_low_steps_ordered(monkeypatch, key):
    ramp = np.linspace(.09, .55, 301, dtype="f4")
    image = np.broadcast_to(ramp[None, :, None], (100, 301, 3)).copy()
    doc = document(image)
    doc.metadata.update(raw=True, iso_speed=100)
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    direction = auto_grade.DIRECTIONS[key]
    settings = parameters(key, 100)
    before = engine.render(doc, {})
    scene = auto_grade._measure(before, None, None, direction, doc.metadata, doc)
    assert scene.density is not None
    corrected = engine.render(doc, settings)[50]
    monkeypatch.setitem(auto_grade.DIRECTIONS, key, replace(direction, density=0.))
    lifted = engine.render(doc, settings)[50]
    assert corrected[0, 1] < lifted[0, 1] - .003
    assert corrected[150, 1] > lifted[150, 1] + .003
    assert np.diff(corrected[:, 1]).min() > 0
    assert np.ptp(corrected, axis=1).max() < 2e-6


def test_shadow_density_is_raw_only_and_keeps_the_capture_anchor_across_edits(monkeypatch):
    ramp = np.linspace(.09, .55, 301, dtype="f4")
    image = np.broadcast_to(ramp[None, :, None], (100, 301, 3)).copy()
    doc = document(image)
    for key, d in auto_grade.DIRECTIONS.items():
        assert auto_grade._measure(image, None, None, d, {}, doc).density is None
        measured = auto_grade._measure(image, None, None, d, {"raw": True}, doc)
        assert bool(measured.density) == (key in ("auto_studio", "auto_documentary"))
    d = auto_grade.DIRECTIONS["auto_studio"]
    doc.metadata["raw"] = True
    anchors = [auto_grade._measure(engine.render(doc, {"exposure": ev}), None, None,
                                  d, doc.metadata, doc).density for ev in (-1., 0., 1.)]
    assert anchors[0] == anchors[1] == anchors[2]
    monkeypatch.setattr(auto_grade, "_chroma_noise", lambda *args: 1.)
    assert auto_grade._measure(image, None, None, d, doc.metadata, doc).density is None


def test_a_narrow_black_strip_does_not_flip_raw_shadow_density(monkeypatch):
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    ramp = np.linspace(.09, .55, 301, dtype="f4")
    image = np.broadcast_to(ramp[None, :, None], (100, 301, 3)).copy()
    lines = []
    # The 4th percentile falls from the beginning of the ramp to black.
    # Compare successive frames with one extra black row at a time.
    for rows in range(2, 7):
        image[:rows] = 0.
        doc = document(image)
        doc.metadata["raw"] = True
        rendered = engine.render(doc, parameters("auto_studio", 100))
        assert rendered[0].max() == 0.
        lines.append(rendered[50])
    assert np.max(np.abs(np.diff(lines, axis=0))) < .015


def test_raw_curve_meters_noise_at_the_reference_exposure_and_obeys_user_controls(monkeypatch):
    # A dark capture can cross the noise threshold while the photographer
    # moves the exposure slider. This must not disable the tonal allowance.
    pixels = np.broadcast_to(np.linspace(.04, .45, 164, dtype="f4")[None, :, None], (112, 164, 3))
    doc = document(pixels)
    doc.metadata.update(raw=True, iso_speed=3200.)
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    threshold = float(auto_grade._lab(doc.rgb)[..., 0].mean()) * 2.**(.75 / 3.)
    monkeypatch.setattr(auto_grade, "_chroma_noise", lambda lab, *args: float(lab[..., 0].mean() > threshold))
    d = auto_grade.DIRECTIONS["auto_air"]
    readings, allowance, noise = [], [], []
    for ev in np.arange(0, 1.51, .1):
        layer = engine.render(doc, {"exposure": float(ev)})
        stats = auto_grade._measure(layer, None, None, d, doc.metadata, doc)
        allowance.append(stats.lift)
        noise.append(stats.noise)
        result = engine.render(doc, {"exposure": float(ev), **parameters("auto_air", 100)})
        readings.append(result[52, 88].mean())
    assert set(noise) == {0., 1.}
    assert min(allowance) > .15 and np.ptp(allowance) == 0.
    assert min(np.diff(readings)) > 0.
    monkeypatch.setattr(auto_grade, "_chroma_noise", lambda *args: 1.)
    noisy = auto_grade._measure(pixels, None, None, d, doc.metadata, doc)
    assert 0 < noisy.lift < .5 * min(allowance)


@pytest.mark.parametrize("key", ["auto_studio", "auto_air"])
def test_raw_lift_adds_colour_to_the_material_without_amplifying_every_speckle(monkeypatch, key):
    # A noisy warm patch in a low-key scene. Hold the tone curve, grade
    # and noise sample constant. Vary only the source of *extra* chroma.
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    rgb = np.broadcast_to(np.linspace(.03, .49, 421, dtype="f4")[None, :, None], (143, 421, 3)).copy()
    patch = rgb[15:130, 55:185]
    noise = np.random.default_rng(39).normal(0., .010, patch.shape).astype("f4")
    patch[:] = [.25, .132, .074] + noise - (noise @ engine._LUMA)[..., None]
    doc = document(rgb)
    doc.metadata.update(raw=True, iso_speed=100)
    p = parameters(key, 100)
    after = engine.render(doc, p)
    monkeypatch.setattr(auto_grade, "_local_colour", lambda lab, alpha: (np.zeros_like(lab[..., 0]),) * 2)
    per_pixel = engine.render(doc, p)

    def measure(frame):
        lab = cv2.cvtColor(frame[23:122, 63:177], cv2.COLOR_RGB2Lab)
        ab = lab[..., 1:]
        residual = ab - cv2.GaussianBlur(ab, (0, 0), 1.1)
        return lab.mean((0, 1)), np.median(np.linalg.norm(residual, axis=2))

    origin, original_detail = measure(rgb)
    colour, detail = measure(after)
    reference, amplified = measure(per_pixel)
    assert colour[0] > origin[0] + 6.
    np.testing.assert_allclose(colour, reference, atol=.1)
    assert .85 * original_detail < detail < .90 * amplified


@pytest.mark.parametrize("key", ["auto_air", "auto_studio"])
def test_lift_rejects_opposing_chroma_across_single_pixel_lines(monkeypatch, key):
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    rgb = np.broadcast_to(np.linspace(.04, .5, 421, dtype="f4")[None, :, None], (143, 421, 3)).copy()
    rgb[:, 110:200] = [.32, .08, .19]
    rgb[:, 120:190:7] = [.16, .14, .21]
    rgb[20:85, 120:190:7] = .16
    doc = document(rgb)
    doc.metadata.update(raw=True)
    p = parameters(key, 100)
    after = engine.render(doc, p)
    monkeypatch.setattr(auto_grade, "_local_colour", lambda lab, alpha: (np.zeros_like(lab[..., 0]),) * 2)
    pointwise = engine.render(doc, p)
    np.testing.assert_allclose(after[:, 120:190:7], pointwise[:, 120:190:7], atol=1e-6)


@pytest.mark.parametrize("shape", [(143, 463), (9, 32771), (32771, 3)])
def test_raw_lift_reads_across_strips_without_seams(monkeypatch, shape):
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    height, width = shape
    axis = (height, 1) if height > width else (1, width)
    ramp = np.linspace(.04, .46, max(shape), dtype="f4").reshape(*axis, 1)
    rgb = ramp + np.random.default_rng(41).uniform(-.024, .024, (*shape, 3)).astype("f4")
    doc = document(rgb)
    doc.metadata.update(raw=True)
    d = auto_grade.DIRECTIONS["auto_studio"]
    assert auto_grade._measure(rgb, None, None, d, doc.metadata, doc).lift > .1
    monkeypatch.setattr(auto_grade, "_TILE_PIXELS", 1_000_000)
    expected = engine.render(doc, parameters("auto_studio"))
    monkeypatch.setattr(auto_grade, "_TILE_PIXELS", 4500)
    monkeypatch.setattr(auto_grade, "_PARALLEL_PIXELS", 0)
    monkeypatch.setattr(auto_grade, "_PARALLELISM", 3)
    actual = engine.render(doc, parameters("auto_studio"))
    np.testing.assert_array_equal(actual, expected)


def test_raw_lift_does_not_borrow_hidden_colours(monkeypatch):
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    rgb = np.broadcast_to(np.linspace(.04, .45, 431, dtype="f4")[None, :, None], (176, 431, 3)).copy()
    rgb[:, 110:180] = [.20, .17, .14]
    alpha = np.ones(rgb.shape[:2], "f4")
    alpha[30:110, 118:150] = 0.
    alpha[:, 150:160] = .45

    def develop():
        doc = document(rgb, alpha)
        doc.metadata.update(raw=True)
        return engine.render(doc, parameters("auto_air"))[alpha > 0.]

    before = develop()
    rgb[alpha == 0.] = [.18, .17, .18]
    np.testing.assert_array_equal(develop(), before)


@pytest.mark.parametrize("key", DIRECTIONS)
def test_coloured_lights_keep_their_order_under_a_strong_raw_lift(monkeypatch, key):
    # Small coloured lights above an otherwise low-key scene. A knee
    # controlled only by the source maximum can darken the brighter blue.
    monkeypatch.setattr(auto_grade, "_protection", lambda source: None)
    w, h = 641, 610
    rgb = np.broadcast_to(np.linspace(.001, .36, w, dtype="f4")[None, :, None], (h, w, 3)).copy()
    ramp = np.linspace(.27, 1., w, dtype="f4")[:, None]
    colours = [[.12, .18, 1.], [1., .1, .25], [.65, .75, 1.], [.46, 1., .84], [1., .59, .23]]
    for i, colour in enumerate(colours):
        rgb[12 + i * 7:19 + i * 7] = ramp * colour
    doc = document(rgb)
    doc.metadata.update(raw=True, iso_speed=100)
    before = engine.render(doc, {}).max(axis=2)
    after = engine.render(doc, parameters(key, 100))
    centres = after[15:50:7]
    assert np.min(np.diff(centres.max(axis=2), axis=1)) > 0.
    light = auto_grade._lab(engine.srgb_to_linear(centres))[..., 0]
    assert np.min(np.diff(light, axis=1)) > 0.
    for maximum in (255, 65535):
        original = np.rint(before * maximum)
        graded = np.rint(after.max(axis=2) * maximum)
        assert not np.any((original < maximum) & (graded == maximum))
        assert not np.any((original > 0) & (graded == 0))


def shade_chart(shade=.27, lit=0., subject=.27, extent=1.):
    """Two differently illuminated checkers and a protected swatch between them."""
    y, x = np.indices((180, 260))
    dim = x >= 102
    checks = (x // 11 + y // 8) % 2 == 0
    light = np.where(dim, np.where(checks, .077, .015), np.where(checks, .47, .54))
    mask = (x > 150) & (x < 192) & (y > 58) & (y < 132)
    light[mask] = .054
    ratio = np.where(dim, shade, lit) * (x < 102 + 158 * extent)
    ratio[mask] = subject
    rgb = light[..., None] * np.exp(ratio[..., None] * np.array([-1., 0., 1.]))
    return engine.Document("", rgb.astype("f4"), metadata={"raw": True}), mask.astype("f4")


@pytest.mark.parametrize("key", DIRECTIONS)
def test_shade_colour_corrects_dim_surfaces_without_tinting_the_lit_field(monkeypatch, key):
    doc, guard = shade_chart()
    monkeypatch.setattr(auto_grade, "_protection", lambda source: guard)
    rendered = engine.render(doc, parameters(key))
    # Isolate only the extra correction, retaining the same grade and fill.
    monkeypatch.setattr(auto_grade, "_shade_cast", lambda *args: None)
    control = engine.render(doc, parameters(key))
    np.testing.assert_array_equal(rendered[:, :96], control[:, :96])
    diff = cv2.cvtColor(rendered, cv2.COLOR_RGB2Lab) - cv2.cvtColor(control, cv2.COLOR_RGB2Lab)
    subject = guard > .78
    assert .20 < diff[subject, 2].mean() < 3.
    assert np.abs(diff[subject, 0]).mean() < .15
    assert diff[:, 205:, 2].mean() > .15


@pytest.mark.parametrize("options", [dict(lit=.27), dict(shade=0.), dict(shade=-.18),
                                     dict(extent=.25), dict(subject=0.), dict(subject=-.30)])
def test_shade_colour_needs_independent_evidence_and_respects_a_warm_subject(options):
    doc, guard = shade_chart(**options)
    assert auto_grade._shade_cast(doc.rgb, auto_grade._lab(doc.rgb), guard >= 0, guard) is None


def test_shadow_meter_requires_visible_support_and_a_raw_reference():
    doc, guard = shade_chart()
    lab = auto_grade._lab(doc.rgb)
    for support in (None, guard * 0., np.ones_like(guard)):
        assert auto_grade._shade_cast(doc.rgb, lab, guard >= 0., support) is None
    visible = guard >= 0.
    visible[:, :110] = False
    assert auto_grade._shade_cast(doc.rgb, lab, visible, guard) is None
    grade = auto_grade.DIRECTIONS["auto_studio"]
    for meta, source in (({}, doc), (doc.metadata, None)):
        scene = auto_grade._measure(engine.linear_to_srgb(doc.rgb), None, guard, grade, meta, source)
        assert scene.shade is None


def test_shade_measurement_has_no_cut_at_the_high_confidence_boundary():
    doc, guard = shade_chart()
    lab = auto_grade._lab(doc.rgb)
    guard[:, 170:] *= .785
    before = auto_grade._shade_cast(doc.rgb, lab, guard >= 0., guard)
    guard[:, 170:] *= .98
    after = auto_grade._shade_cast(doc.rgb, lab, guard >= 0., guard)
    assert before and after
    np.testing.assert_allclose(before, after, atol=.001)


def test_raw_shade_colour_keeps_manual_warmth_and_rejects_transparent_light(monkeypatch):
    doc, guard = shade_chart()
    monkeypatch.setattr(auto_grade, "_protection", lambda source: guard)
    edits = parameters("auto_studio", 100)
    warm = []
    for temperature in range(-30, 31, 5):
        pixels = engine.render(doc, {**edits, "temperature": temperature})
        warm.append(cv2.cvtColor(pixels, cv2.COLOR_RGB2Lab)[guard > .78, 2].mean())
    assert np.min(np.diff(warm)) > 0.
    alpha = np.ones_like(guard)
    alpha[:, :110] = 0.
    first = engine.render(replace(doc, alpha=alpha), edits)
    rgb = doc.rgb.copy()
    rgb[alpha == 0.] = [0., 1., 0.]
    second = engine.render(replace(doc, rgb=rgb, alpha=alpha), edits)
    np.testing.assert_array_equal(first[alpha > 0.], second[alpha > 0.])
