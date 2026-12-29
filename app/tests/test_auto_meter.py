"""Regressions for editable standalone exposure and WB, independent of retouching."""
from copy import deepcopy

import numpy as np
import pytest

from qingying import analysis, auto_meter, engine, raw_balance, recipe, sync


def frame(rgb, *, alpha=None, **meta):
    return engine.Document("", engine.srgb_to_linear(rgb), alpha=alpha, metadata=meta)


def ramp(start, stop, shape=(160, 256)):
    return np.broadcast_to(np.linspace(start, stop, shape[1], dtype="f4")[None, :, None],
                           (*shape, 3)).copy()


def balance(doc, strength=85, **kwargs):
    return analysis.analyze_document(doc, intent="balance", strength=strength,
                                     include_detail=False, **kwargs)


@pytest.mark.parametrize("strength", [40, 85, 100])
def test_low_key_preserves_black_differences_and_near_white_clothing(strength):
    rgb = ramp(.005, .18)
    rgb[19:31, 108:158] = [.96, .945, .90]
    doc = frame(rgb)
    report = balance(doc, strength)
    result = engine.render(doc, report["patch"])
    assert np.min(result) > 0
    assert np.max(result) < .999
    assert np.all(np.diff(result[60, :, 0]) > 0)
    assert .005 < result[60, 10].mean() < .07
    assert np.median(result) > np.median(rgb)
    assert report["patch"]["exposure"] > 0


def test_hot_red_light_is_detected_even_when_luma_is_in_midtones():
    rgb = ramp(.025, .52)
    rgb[30:130, 40:150] = [.995, .31, .02]
    doc = frame(rgb)
    patch = balance(doc)["patch"]
    assert patch["highlight_rolloff"] >= 15
    out = engine.render(doc, patch)
    assert np.max(out[..., 0]) < .999
    assert out[70, 60, 0] > .91
    assert np.min(out[70, 60]) > 0


def test_scene_key_preserves_high_key_and_avoids_lifting_a_flash_subject_twice():
    bright = frame(ramp(.68, .965))
    corrected = engine.render(bright, balance(bright)["patch"])
    assert .73 < np.median(corrected) < .84
    dark = ramp(.035, .36)
    flash = dark.copy()
    flash[30:90, 40:180] = [.89, .73, .63]
    assert balance(frame(flash))["patch"]["exposure"] < balance(frame(dark))["patch"]["exposure"]


@pytest.mark.parametrize("cast", [(.92, 1., 1.08), (1.08, 1., .94), (1., 1.08, 1.), (1., .93, 1.)])
def test_shared_wb_residual_is_smaller_on_cast_grey_and_independent_of_camera(cast):
    gray = engine.srgb_to_linear(ramp(.24, .88))
    linear = gray * np.array(cast, dtype=np.float32)
    before = engine.linear_to_srgb(linear)
    doc = engine.Document("", linear, metadata={"raw": True, "camera_wb_gains": [2., 1., 1.5]})
    patch, confidence = raw_balance.automatic(doc)
    assert confidence > .8 and patch["raw_kelvin"] == 0
    assert not {"camera_wb_gains", "raw_wb_matrix"}.intersection(patch)
    report = balance(doc, 100)
    for key in ("temperature", "tint"):
        assert report["patch"][key] == patch[key]
    after = engine.render(doc, patch)
    assert np.ptp(after, axis=2).mean() < .65 * np.ptp(before, axis=2).mean()


@pytest.mark.parametrize("mode", ["two_lights", "mixed_tiles", "coloured", "corner", "transparent"])
def test_unreliable_neutral_does_not_reset_existing_wb(mode):
    rgb = np.empty_like(ramp(.1, .8))
    rgb[:] = [.74, .35, .15]
    alpha = None
    if mode in ("two_lights", "mixed_tiles"):
        rgb[:] = ramp(.4, .85)
        rows = np.arange(len(rgb))
        left = rows < 80 if mode == "two_lights" else rows % 2 == 0
        rgb[left] *= [.91, 1., 1.02]
        rgb[~left] *= [1.02, 1., .91]
    elif mode == "corner":
        rgb[:18, :30] = ramp(.46, .79, (18, 30))
    elif mode == "transparent":
        alpha = np.ones(rgb.shape[:2], "f4")
        rgb[:100] = ramp(.48, .79, (100, 256))
        alpha[:100] = 0.
    doc = frame(rgb, alpha=alpha)
    before = {"temperature": 8., "tint": -2.}
    with pytest.raises(ValueError, match="可靠"):
        raw_balance.automatic(doc)
    report = balance(doc)
    assert report["measurements"]["wb_confidence"] == 0
    assert not set(before).intersection(report["patch"])
    result = analysis.apply_suggestion(before, report)
    assert all(result[key] == value for key, value in before.items())


def test_balance_is_non_destructive_repeatable_and_does_not_add_person_or_film_edits():
    doc = frame(ramp(.025, .33))
    initial = recipe.validate_params({"skin_smooth": 20., "hair_lustre": 33., "film_enabled": True,
                                      "film_amount": 76., "filter_style": "fresh_mint", "filter_amount": 42.})
    saved = deepcopy(initial)
    pixels = doc.rgb.copy()
    report = balance(doc)
    assert set(report["patch"]) <= set(sync.group_keys(["light", "color"]))
    p = analysis.apply_suggestion(initial, report)
    assert p == analysis.apply_suggestion(p, balance(doc))
    assert all(p[k] == v for k, v in saved.items() if k not in report["patch"])
    assert not balance(doc, 0)["patch"] and not balance(doc, include_light=False)["patch"]
    assert initial == saved
    np.testing.assert_array_equal(doc.rgb, pixels)


def test_balance_preserves_featureless_frames_and_does_not_meter_hidden_rgb():
    for code in (0., .11, .8, 1.):
        doc = frame(ramp(code, code))
        np.testing.assert_array_equal(engine.render(doc, balance(doc)["patch"]), engine.render(doc, {}))
    alpha = np.zeros((160, 256), "f4")
    alpha[:80] = 1.
    rgb = ramp(.24, .79)
    first = auto_meter.balance(frame(rgb, alpha=alpha), 85)
    rgb[80:] = [1., .14, 0.]
    assert auto_meter.balance(frame(rgb, alpha=alpha), 85) == first


def test_pale_backdrop_cannot_outvote_a_conflicting_grey_object_in_lower_tones():
    # The warm surface covers the entire grid. Spatial support alone gives
    # a misleadingly high confidence. The small object sees different light.
    linear = ramp(.36, .74) * np.array([1.09, 1., .91], np.float32)
    assert auto_meter.white_balance(engine.Document("", linear))[2] > .9
    linear[48:100, 58:112] = [.135, .15, .165]
    assert auto_meter.white_balance(engine.Document("", linear)) == (0., 0., 0.)


def test_consistent_chromaticity_in_subdued_light_is_useful():
    linear = ramp(.10, .26) * np.array([.94, 1., 1.06], np.float32)
    doc = engine.Document("", linear)
    temp, tint, confidence = auto_meter.white_balance(doc)
    assert confidence > .8 and temp > 10 and abs(tint) < 1


@pytest.mark.parametrize("cast", [[1.06, 1., .94], [.94, 1., 1.06], [1., 1.05, 1.],
                                  [1., .95, 1.], [1.06, 1.04, .94]])
def test_repeated_raw_neutrals_survive_colour_clutter_and_exposure_shifts(cast):
    # Only a fifth of the frame has a consistent, locally neutral material.
    # The remaining objects include many pale colours in the same tones.
    rgb = np.random.default_rng(455).uniform(.15, .65, (194, 278, 3)).astype("f4")
    y, x = np.indices(rgb.shape[:2])
    neutral = (y // 15 + x // 21) % 5 == 0
    rgb[neutral] = ((.10 + .47 * x[neutral] / rgb.shape[1])[:, None] * cast)
    reference = None
    for gain in (.72, 1., 1.25):
        doc = engine.Document("", rgb * gain, metadata={"raw": True})
        patch, confidence = raw_balance.automatic(doc)
        assert confidence > .6 and patch["raw_kelvin"] == 0
        if reference is not None:
            assert patch == pytest.approx(reference, abs=.2)
        reference = patch
        before = engine.render(doc, {})[neutral]
        after = engine.render(doc, patch)[neutral]
        assert np.ptp(after, axis=1).mean() < .6 * np.ptp(before, axis=1).mean()
        controls = balance(doc, 100)["patch"]
        for key in ("temperature", "tint"):
            assert controls[key] == patch[key]


def textured_still_life():
    """Vary intensity on both unpainted surfaces and coloured objects."""
    y, x = np.indices((174, 244))
    light = .22 + .17 * x / 244 + .065 * np.sin(x * .23) + .04 * np.cos(y * .35)
    material = (x // 23 + y // 21) % 8
    reflectance = np.ones((*light.shape, 3))
    for i, colour in enumerate(([1., .33, .19], [.17, .74, .32], [.24, .28, 1.])):
        reflectance[material == i] = colour
    return (light[..., None] * reflectance).astype("f4"), material >= 3


@pytest.mark.parametrize("direction", [-1, 1])
def test_broad_raw_cast_uses_texture_and_is_stable_across_a_one_stop_bracket(direction):
    rgb, grey = textured_still_life()
    rgb *= np.array([.63, .86, 1.26])[::direction]
    assert auto_meter._cast(rgb, np.ones(grey.shape, bool))[2] == 0.
    settings = []
    for gain in (2.**-.5, 1., 2.**.5):
        doc = engine.Document("", rgb * gain, metadata={"raw": True})
        patch, confidence = raw_balance.automatic(doc)
        assert .07 <= confidence <= .5
        assert 0. < direction * patch["temperature"] <= 24.
        assert abs(patch["tint"]) <= 10.
        assert patch["raw_kelvin"] == 0
        settings.append([patch["temperature"], patch["tint"]])
        controls = balance(doc, 100)["patch"]
        assert all(controls[key] == patch[key] for key in ("temperature", "tint"))
        original = engine.render(doc, {})[grey]
        corrected = engine.render(doc, patch)[grey]
        residual = np.ptp(corrected, axis=1).mean() / np.ptp(original, axis=1).mean()
        assert .5 < residual < .88  # retain part of the original light
    assert np.ptp(settings, axis=0).max() < 1.


@pytest.mark.parametrize("case", ["flat", "logo", "dark", "two_lights", "minority",
                                  "tint", "alpha", "manual", "rgb", "small"])
def test_broad_raw_cast_requires_clean_evidence_across_materials(case):
    rgb, grey = textured_still_life()
    cast = np.array([.63, .86, 1.26])
    metadata = {"raw": True}
    alpha = None
    if case in ("flat", "logo"):
        rgb[:] = ramp(.07, .46, grey.shape)
        if case == "logo":
            rgb[:38, :42] *= [1., .25, .65]
    elif case == "dark":
        rgb *= .0025
    elif case in ("two_lights", "minority"):
        width = 122 if case == "two_lights" else 52
        rgb[:, :width] *= cast[::-1] / cast
    elif case == "tint":
        cast = np.array([.8, 1.30, .7])
    elif case == "alpha":
        alpha = np.ones(grey.shape, "f4")
        alpha[10:14] = 0.
    elif case == "manual":
        metadata["raw_decoded_kelvin"] = 5200
    elif case == "rgb":
        metadata.clear()
    elif case == "small":
        rgb = rgb[:12].copy()
    rgb *= cast
    doc = engine.Document("", rgb, alpha=alpha, metadata=metadata)
    assert auto_meter.white_balance(doc) == (0., 0., 0.)
    with pytest.raises(ValueError, match="可靠"):
        raw_balance.automatic(doc)


@pytest.mark.parametrize("portion", [.08, .2, .35, .5])
def test_second_coherent_light_vetoes_majority_cast_in_raw(portion):
    # Each light illuminates a complete ramp. A spatial median alone can
    # confidently choose the majority even if a second light is evident.
    linear = ramp(.07, .68, (300, 425))
    split = round(portion * len(linear))
    linear[:split] *= [.91, 1., 1.09]
    linear[split:] *= [1.09, 1., .91]
    doc = engine.Document("", linear, metadata={"raw": True})
    with pytest.raises(ValueError, match="可靠"):
        raw_balance.automatic(doc)
    assert not {"temperature", "tint"}.intersection(balance(doc)["patch"])


def test_raw_evidence_does_not_remeter_manual_kelvin_or_a_rendered_rgb_layer():
    linear = ramp(.08, .7) * np.array([1.08, .98, .92], np.float32)
    spatial = auto_meter._cast(linear, np.ones(linear.shape[:2], bool))
    for meta in ({}, {"raw": True, "raw_decoded_kelvin": 5500}):
        assert auto_meter.white_balance(engine.Document("", linear, metadata=meta)) == spatial


@pytest.mark.parametrize("channel", [0, 1, 2])
def test_raw_neutral_bins_ignore_invisible_values_and_never_overrun_at_extreme_ratios(channel):
    linear = ramp(.005, .98)
    linear[..., channel] *= .65001
    alpha = np.ones(linear.shape[:2], np.float32)
    alpha[:35] = 0.
    doc = engine.Document("", linear, alpha=alpha, metadata={"raw": True})
    first = auto_meter.white_balance(doc)
    linear[:35] = [.96, .91, .85]
    assert first == auto_meter.white_balance(doc) == (0., 0., 0.)
    alpha[:] = 0.
    assert auto_meter.white_balance(doc) == (0., 0., 0.)


@pytest.mark.parametrize("strength", [10, 35, 85, 100])
@pytest.mark.parametrize("light", [[.997, .72, .68], [.69, .997, .72], [.71, .67, .997], [.01, .19, .995]])
def test_final_editable_stack_reserves_single_channel_speculars(strength, light):
    rgb = ramp(.13, .27)
    rgb[20:28, 120:151] = light
    doc = frame(rgb)
    patch = balance(doc, strength)["patch"]
    out = engine.render(doc, patch)
    assert patch["exposure"] > 0 and patch["contrast"] > 0 and patch["vibrance"] > 0
    assert .96 < out[21, 130].max() < .998
    assert out[21, 130].argmax() == np.argmax(light)
    assert out[120].mean() > rgb[120].mean()


def test_midtone_only_balance_does_not_invoke_the_highlight_check(monkeypatch):
    def unexpected(*args):
        pytest.fail("midtones have ample headroom")

    monkeypatch.setattr(auto_meter, "_reserve_highlights", unexpected)
    assert balance(frame(ramp(.12, .34)))["patch"]["exposure"] > 0


@pytest.mark.parametrize("strength", [20, 50, 85, 100])
def test_scarce_near_black_detail_survives_on_a_light_background(strength):
    rgb = ramp(.48, .80)
    # Black and the first four steps occupy far less than one percent.
    rgb[73:76, 107:112] = np.arange(5, dtype="f4")[None, :, None] / 255.
    doc = frame(rgb)
    patch = balance(doc, strength)["patch"]
    assert patch["contrast"] > 0.
    output = engine.render(doc, patch)
    strip = output[74, 107:112, 0]
    assert strip[0] == 0.
    assert np.rint(strip[1] * 255.) >= 1.
    assert (np.diff(strip) > 0).all()


@pytest.mark.parametrize("point", [[.976, .971, .948], [.99, .20, .11], [.76, .04, .994]])
def test_tiny_reflections_affect_only_the_shoulder(point):
    rgb = ramp(.19, .49, (532, 1640))
    before = balance(frame(rgb))["patch"]
    rgb[305, 1108] = point
    doc = frame(rgb)
    after = balance(doc)["patch"]
    assert after["highlight_rolloff"] > before["highlight_rolloff"]
    assert {k: v for k, v in after.items() if k != "highlight_rolloff"} == {
        k: v for k, v in before.items() if k != "highlight_rolloff"}
    assert .93 < engine.render(doc, after)[305, 1108].max() < .998


def test_hidden_reflections_do_not_influence_the_shoulder():
    rgb = ramp(.17, .46, (572, 1630))
    alpha = np.ones(rgb.shape[:2], "f4")
    alpha[201:231, 580:630] = 0.
    before = balance(frame(rgb, alpha=alpha))["patch"]
    rgb[210, 610] = [1., 1., 1.]
    after = balance(frame(rgb, alpha=alpha))["patch"]
    assert before == after


def test_shaded_subject_adds_global_editable_fill_with_bright_detail_intact(monkeypatch):
    image = ramp(.68, .99)
    image[25:145, 42:119] = [.29, .21, .17]
    mask = np.zeros(image.shape[:2], "f4")
    mask[40:130, 53:100] = 1.
    doc = frame(image)
    monkeypatch.setattr(auto_meter, "_protection", lambda doc: None)
    plain = balance(doc)["patch"]
    monkeypatch.setattr(auto_meter, "_protection", lambda doc: mask)
    lifted = balance(doc)["patch"]
    a, b = engine.render(doc, plain), engine.render(doc, lifted)
    assert lifted["shadows"] - plain["shadows"] > 30
    assert set(lifted) <= set(sync.group_keys(["light", "color"]))
    assert .035 < (b[60, 70] - a[60, 70]).mean() < .095
    # Match the same tone inside and outside the confidence map.
    np.testing.assert_array_equal(b[60, 70], b[60, 108])
    assert np.all(np.diff(b[0, :, 0]) > 0)
    assert np.ptp(b[0, :, 0]) > .77 * np.ptp(a[0, :, 0])
    assert np.max(b) < 1.


@pytest.mark.parametrize("mode", ["silhouette", "lit", "night", "speck", "hidden", "no_room"])
def test_unreliable_backlight_does_not_add_fill(mode):
    image = ramp(.67, .97)
    mask = np.zeros(image.shape[:2], "f4")
    mask[40:120, 60:128] = 1.
    valid = np.ones(mask.shape, bool)
    image[mask > 0] = .25
    if mode == "silhouette":
        image[mask > 0] = .03
    elif mode == "lit":
        image[40:60, 60:128] = .77
    elif mode == "night":
        image[mask == 0] = .08
        image[:3, :20] = 1.
    elif mode == "speck":
        mask[:] = 0.
        mask[62:65, 83:87] = 1.
    elif mode == "hidden":
        valid[mask == 0] = False
    else:
        mask[:] = 1.
    assert auto_meter._shade(image, valid, mask) == 0.


@pytest.mark.parametrize("edge", [320, 520])
def test_shadow_fill_recovers_large_scale_detail_across_input_exposures(edge):
    y, x = np.mgrid[:edge * 3 // 4, :edge]
    fg = ((x - edge * .32)**2 + (y - edge * .36)**2) < (.105 * edge)**2
    mask = fg.astype("f4")
    level = .085 + .019 * np.cos(x * 56. / edge) + .006 * np.sin(y * 73. / edge)
    rgb = np.repeat(np.where(fg, level, .67)[..., None], 3, axis=2).astype("f4")
    valid = np.ones_like(fg)
    values = []
    for ev in (-.5, -.25, 0., .25, .5):
        shifted = engine.linear_to_srgb(engine.srgb_to_linear(rgb) * 2.**ev)
        values.append(auto_meter._shade(shifted, valid, mask))
    assert min(values) > .65 and np.ptp(values) < .10


@pytest.mark.parametrize("level", [.166, .18, .19, .21])
def test_detail_based_fill_does_not_collapse_at_the_midtone_transition(level):
    y, x = np.indices((210, 320))
    subject = (x - 109)**2 + (y - 117)**2 < 41**2
    texture = level + .037 * np.sin(.18 * x) + .004 * np.cos(.34 * y)
    display = np.repeat(np.where(subject, texture, .57)[..., None], 3, axis=2).astype("f4")
    linear = engine.srgb_to_linear(display)
    valid = np.ones_like(subject)
    fill = []
    for ev in (-.5, -.25, -.1, 0., .1, .25, .5):
        shifted = engine.linear_to_srgb(linear * 2.**ev)
        fill.append(auto_meter._shade(shifted, valid, subject.astype("f4")))
    assert min(fill) > .35
    assert np.min(np.diff(fill)) > -.015


@pytest.mark.parametrize("pattern", ["flat", "silhouette", "thin", "noise", "confetti", "transparent"])
def test_sky_and_noise_cannot_supply_detail_for_a_dark_subject(pattern):
    rgb = ramp(.57, .87, (240, 320))
    y, x = np.indices(rgb.shape[:2])
    fg = (x - 90)**2 + (y - 143)**2 < 41**2
    valid = np.ones_like(fg)
    level = np.full(fg.shape, .074, dtype="f4")
    if pattern == "silhouette":
        level[:] = .012 + .009 * np.sin(y * .17)
    elif pattern == "thin":
        fg = (x == 125) & (y > 10)
    elif pattern == "noise":
        level += np.random.default_rng(9).normal(0, .017, level.shape)
    elif pattern == "confetti":
        level += .019 * (((x + y) % 2) * 2 - 1.)
    elif pattern == "transparent":
        level += .025 * np.sin(y * .22)
        valid[fg] = False
    rgb[fg] = level[fg, None]
    assert auto_meter._shade(rgb, valid, fg.astype("f4")) < .10


def test_balance_measures_light_without_requiring_semantics_or_face_geometry(monkeypatch):
    from qingying import segmentation
    image = ramp(.12, .96)
    doc = frame(image)
    def offline(*args):
        raise FileNotFoundError("local model unavailable")
    monkeypatch.setattr(segmentation, "semantic_mask", offline)
    light = balance(doc)["patch"]
    assert "shadows" in light and "subject_exposure" not in light
    assert not set(light).difference(sync.group_keys(["light", "color"]))


@pytest.mark.parametrize("light", [[.98, .38, .15], [.12, .974, .14], [.17, .37, .985], [.98, .6, .9]])
def test_fill_protects_coloured_specular_next_to_a_brighter_white(monkeypatch, light):
    image = ramp(.56, .82, (384, 1433))
    image[:, -32:] = 1.
    image[22, 24] = light
    mask = np.zeros(image.shape[:2], "f4")
    mask[42:316, 154:594] = 1.
    image[mask > 0] = [.29, .19, .14]
    monkeypatch.setattr(auto_meter, "_protection", lambda doc: mask)
    doc = frame(image)
    patch = balance(doc)["patch"]
    result = engine.render(doc, patch)
    assert patch["shadows"] > 38
    assert .90 < result[22, 24].max() < .998
    assert result[22, 24].argmax() == np.argmax(light)
    assert np.max(result[0, -1]) < .999


@pytest.mark.parametrize("light", [[.30, .20, .995], [.999, .08, .02], [.99, .91, .96]])
@pytest.mark.parametrize("strength", [45, 85])
@pytest.mark.parametrize("fraction", [.60, .69, .80, .86])
def test_reduced_raw_reserves_unresolved_colour_and_white_reflections(light, strength, fraction):
    # A subpixel reflection loses energy in the editor preview. The same
    # RGB sample in a full-resolution source needs no extra reserve.
    doc = frame(ramp(.06, .41), raw=True)
    doc.rgb[1, 0] = np.asarray(light) * fraction
    native = engine.Document("", doc.rgb.copy())
    native.rgb[1, 0] = light
    measured = balance(doc, strength)["patch"]
    doc.metadata.update(original_width=4096, original_height=3072, preview_only=True)
    reduced = balance(doc, strength)["patch"]
    assert reduced["highlight_rolloff"] > measured["highlight_rolloff"]
    assert {**measured, "highlight_rolloff": reduced["highlight_rolloff"]} == reduced
    before, after = (engine.render(native, patch) for patch in (measured, reduced))
    np.testing.assert_array_equal(after[2:], before[2:])
    assert .95 < after[1, 0].max() < .995
    assert after[1, 0].argmax() == np.argmax(light)
    doc.metadata["raw"] = False
    assert balance(doc, strength)["patch"] == measured


def test_reduced_raw_with_strong_fill_can_protect_a_coloured_peak_beside_white():
    peaks = np.array([[1., 1., 1.], [.83, .034, .85]], "f4")
    patch = dict(exposure=.22, shadows=60., highlights=-8., vibrance=9., highlight_rolloff=22.)
    auto_meter._reserve_highlights(np.full((150, 3), .25, "f4"), patch, .85, peaks, reduced_raw=True)
    doc = engine.Document("", np.array([[[1., 1., 1.], [.96, .04, .99]]], "f4"))
    out = engine.render(doc, patch)
    assert .88 < out[0, 0].min() and .95 < out[0, 1].max() < .998
    assert out[0, 1].argmax() == 2
    assert 56. < patch["highlight_rolloff"] < 85.


def test_large_raw_balance_reuses_the_desktop_decode_only_on_reduced_inputs(monkeypatch):
    source = frame(ramp(.13, .45, (32, 3650)), raw=True, original_width=3650, original_height=32)
    source.path = "image.dng"
    source.source_hash = "d" * 64
    small = engine.prepare_preview(source, 1800)
    camera = frame(ramp(.30, .53, (16, 1800)), raw=True, preview_only=True,
                   original_width=3650, original_height=32)
    camera.path, camera.source_hash = source.path, source.source_hash
    calls = []

    def decode(path, edge):
        calls.append((path, edge))
        return camera

    monkeypatch.setattr(engine, "load_proxy", decode)
    assert auto_meter.editor_reference(source) is source
    assert auto_meter.editor_reference(camera) is camera
    assert not balance(small, 0)["patch"]
    assert not balance(small, include_light=False)["patch"]
    analysis.analyze_document(small, intent="portrait", include_face=False)
    assert not calls
    for detail in (False, True):
        def command(doc):
            return analysis.analyze_document(doc, intent="balance", include_detail=detail,
                                             include_face=False)
        assert command(small)["patch"] == command(camera)["patch"]
    assert calls == [(source.path, 1800)]
    assert small.source_hash == camera.source_hash
    assert not small.metadata.get("preview_only")


def test_balance_refuses_a_changed_raw_instead_of_using_another_photos_meter(monkeypatch):
    preview = frame(ramp(.08, .28), raw=True, original_width=6000, original_height=4000)
    preview.path, preview.source_hash = "camera.nef", "a" * 64
    other = frame(ramp(.45, .75), raw=True, preview_only=True)
    other.source_hash = "b" * 64
    monkeypatch.setattr(engine, "load_proxy", lambda path, edge: other)
    with pytest.raises(ValueError, match="原片内容已变更"):
        balance(preview)
    assert not hasattr(preview, "_balance_reference")


@pytest.mark.parametrize("case", ["jpeg", "small_raw", "manual_kelvin", "memory"])
def test_meter_reference_never_reopens_an_unrelated_document(monkeypatch, case):
    doc = frame(ramp(.10, .38), raw=case != "jpeg", original_height=3200,
                original_width=3400 if case == "small_raw" else 4800,
                raw_decoded_kelvin=5200 if case == "manual_kelvin" else 0)
    if case != "memory":
        doc.path, doc.source_hash = "camera.dng", "a" * 64
    monkeypatch.setattr(engine, "load_proxy", lambda *args: pytest.fail("unexpected decode"))
    assert auto_meter.editor_reference(doc) is doc
