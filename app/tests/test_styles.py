import copy
import json
import numpy as np
from PIL import Image
import pytest

from qingying.engine import Document, load_document, render, srgb_to_linear
from qingying.recipe import GEOMETRY_PARAMS, default_params, parameter_schema, save_recipe, load_recipe, validate_params
from qingying.styles import (PORTRAIT_STYLES, FILTER_STYLES, apply_filter,
                             get_style_catalog, get_style_schema, resolve_style_params, portrait_style_effects,
                             materialize_portrait_style)
from test_geometry import sample_face, grid


def document():
    rgb = grid(160, 192) * .65 + .15
    return Document("test.png", srgb_to_linear(rgb))


def test_catalog_has_separate_complete_groups_and_serializes():
    catalog = get_style_catalog()
    assert len(catalog["portrait"]) == 11
    assert len(catalog["filters"]) == 17
    assert len({card["id"] for card in catalog["portrait"]}) == 11
    assert len({card["id"] for card in catalog["filters"]}) == 17
    for group in catalog.values():
        for card in group:
            assert all(key in card for key in ("id", "name", "description", "category", "color", "default_amount"))
    json.dumps(catalog, ensure_ascii=False, allow_nan=False)
    assert set(parameter_schema()["properties"]) == set(default_params())
    assert set(get_style_schema()["properties"]) <= set(default_params())


def test_zero_amount_is_exact_identity_without_face():
    doc = document()
    hand = {"exposure": .2, "saturation": 13}
    before = render(doc, hand)
    actual = render(doc, {**hand, "portrait_style": "sweet_energy", "portrait_style_amount": 0,
                           "filter_style": "retro_amber", "filter_amount": 0})
    np.testing.assert_array_equal(actual, before)


def test_portrait_style_requires_face_even_if_no_manual_face_controls():
    with pytest.raises(ValueError, match="一键美颜需要"):
        render(document(), {"portrait_style": "natural_clear", "portrait_style_amount": 85})


@pytest.mark.parametrize("identifier", [key for key in FILTER_STYLES if key != "none"])
def test_every_filter_changes_actual_pixels(identifier):
    doc = document()
    before = render(doc, {})
    after = render(doc, {"filter_style": identifier, "filter_amount": 100})
    assert np.isfinite(after).all()
    assert float(np.abs(after - before).mean()) > .003, identifier


def test_filters_are_visibly_distinct():
    doc = document()
    outputs = [render(doc, {"filter_style": key, "filter_amount": 100}) for key in FILTER_STYLES if key != "none"]
    for i, first in enumerate(outputs):
        for second in outputs[i+1:]:
            assert float(np.abs(first-second).mean()) > .001


def test_monochrome_layer_removes_later_makeup_color():
    doc = document()
    result = render(doc, {"portrait_style": "sweet_energy", "portrait_style_amount": 85,
                          "portrait_mode": "female", "filter_style": "bw_classic", "filter_amount": 100},
                    portrait_state={"face": sample_face()})
    np.testing.assert_allclose(result[..., 0], result[..., 1], atol=1e-6)
    np.testing.assert_allclose(result[..., 1], result[..., 2], atol=1e-6)


def test_mode_only_suppresses_style_contribution_and_preserves_manual_controls():
    # "auto" binds the lip colour to the style; it is no longer the default
    # (custom shades are), but stays supported for released recipes.
    params = {"portrait_style": "sweet_energy", "portrait_style_amount": 100, "lip_color": "auto",
              "lip_tint": 17, "lip_saturation": 21, "blush": 13, "eye_size": 9}
    male = resolve_style_params({**params, "portrait_mode": "male"})
    for key in ("lip_tint", "lip_saturation", "blush"):
        assert male[key] == params[key]
    assert params["eye_size"] + 10 < male["eye_size"]
    neutral = resolve_style_params({**params, "portrait_mode": "neutral"})
    for key in ("lip_tint", "lip_saturation", "blush"):
        assert neutral[key] == params[key]
    assert neutral["eye_size"] > params["eye_size"]
    female = resolve_style_params({**params, "portrait_mode": "female"})
    assert female["lip_tint"] > male["lip_tint"]
    assert female["blush"] > male["blush"]
    assert female["eye_size"] > male["eye_size"]
    assert male["skin_smooth"] == female["skin_smooth"]
    assert female["lip_color"] == "peach"
    assert male["lip_color"] == "nude"


@pytest.mark.parametrize("mode", ["neutral", "male", "female"])
def test_new_styles_have_distinct_geometry_except_documentary_proportions(mode):
    signatures = set()
    for identifier in PORTRAIT_STYLES:
        report = portrait_style_effects({"portrait_style": identifier, "portrait_style_amount": 68,
                                         "portrait_mode": mode})
        p = report["effective_params"]
        if identifier in ("none", "id_clean"):
            assert not any(p[key] for key in GEOMETRY_PARAMS)
            assert not report["geometry_changed"]
        else:
            assert p["eye_size"] > 10 and p["face_slim"] > 10 and p["nose_width"] < -10
            assert report["geometry_changed"]
            signatures.add(tuple(p[key] for key in GEOMETRY_PARAMS))
        if mode == "neutral":
            assert p["lip_tint"] == p["lip_saturation"] == p["blush"] == p["lip_size"] == 0
    assert len(signatures) == 9
    assert "保留原有五官比例" in PORTRAIT_STYLES["id_clean"]["description"]
    assert PORTRAIT_STYLES["mens_texture"]["params"]["jaw_width"] > 0
    assert sum(look["params"].get("chin_length", 0) < 0 for look in PORTRAIT_STYLES.values()) == 1


def test_effect_report_is_actual_clamped_contribution_and_preserves_input():
    params = validate_params({"portrait_style": "natural_clear", "portrait_style_amount": 68,
                              "eye_size": 95, "face_slim": 100, "nose_width": -99,
                              "lip_tint": 24, "blush": 15})
    original = copy.deepcopy(params)
    report = portrait_style_effects(params)
    effects = {item["key"]: item for item in report["effects"]}
    assert params == original
    assert effects["eye_size"]["delta"] == 5
    assert effects["eye_size"]["manual"] == effects["eye_size"]["base"] == 95
    assert effects["eye_size"]["effective"] == 100
    assert effects["nose_width"]["delta"] == -1
    assert "face_slim" not in effects and "portrait_style_amount" not in effects
    assert not {"lip_tint", "lip_saturation", "blush"} & effects.keys()
    for effect in report["effects"]:
        if effect["kind"] == "number":
            assert effect["base"] + effect["delta"] == pytest.approx(effect["effective"])
        assert effect["label"] != effect["key"] and effect["location"]
    assert report["effective_params"] == resolve_style_params(params)
    json.dumps(report, ensure_ascii=False, allow_nan=False)


def test_effect_report_original_lips_curve_and_hsl_use_effective_values():
    params = {"portrait_style": "hongkong_retro", "portrait_style_amount": 68,
              "portrait_mode": "female", "lip_color": "original", "lip_tint": 88,
              "lip_saturation": 22, "hsl": {"red": {"s": 99}}}
    effects = {x["key"]: x for x in portrait_style_effects(params)["effects"]}
    assert not {"lip_tint", "lip_saturation", "lip_color"} & effects.keys()
    assert effects["hsl.red.s"]["delta"] == 1
    curve_report = portrait_style_effects({"portrait_style": "cream_soft", "portrait_style_amount": 68,
                                          "curve": [[0, .98], [.4, .99], [1, 1]]})
    curve = next(x for x in curve_report["effects"] if x["key"] == "curve")
    assert curve["kind"] == "curve"
    for point in curve["delta"]:
        assert 0 <= point["effective"] <= 1
        assert point["base"] + point["delta"] == pytest.approx(point["effective"])
    assert curve["effective"] == curve_report["effective_params"]["curve"]


def test_zero_strength_preserves_manual_tinted_lips_and_has_no_reported_effects():
    params = {"portrait_mode": "female", "lip_tint": 42, "lip_color": "auto"}
    before = resolve_style_params(params)
    after = resolve_style_params({**params, "portrait_style": "hongkong_retro", "portrait_style_amount": 0})
    assert before["lip_color"] == after["lip_color"] == "nude"
    assert before["lip_tint"] == after["lip_tint"] == 42
    assert portrait_style_effects({**params, "portrait_style": "hongkong_retro", "portrait_style_amount": 0})["effects"] == []


def test_legacy_style_replay_retains_old_neutral_male_and_auto_lip_rules():
    from qingying.legacy_styles import PORTRAIT_STYLES as old
    params = {"portrait_style": "sweet_energy", "portrait_style_amount": 100, "lip_color": "auto",
              "portrait_style_version": 1, "eye_size": 9}
    neutral = resolve_style_params(params)
    assert neutral["eye_size"] == 9 and neutral["lip_saturation"] == 6
    assert neutral["face_slim"] == old["sweet_energy"]["params"]["face_slim"]
    male = resolve_style_params({**params, "portrait_mode": "male"})
    assert male["eye_size"] == 9 + min(10, old["sweet_energy"]["params"]["eye_size"] * .65)
    assert male["jaw_width"] == 0 and male["chin_length"] == 0
    assert male["face_slim"] == old["sweet_energy"]["params"]["face_slim"] * .8
    zero = resolve_style_params({**params, "portrait_mode": "female", "portrait_style_amount": 0})
    assert zero["lip_color"] == "peach"  # Preserve this released behavior only in v1.
    report = portrait_style_effects(params)
    assert report["version"] == 1
    assert "0.3" in report["notes"][0]
    assert "eye_size" not in {x["key"] for x in report["effects"]}


@pytest.mark.parametrize("version", [1, 2])
def test_all_style_reports_are_serializable_and_do_not_mutate_presets(version):
    from qingying.legacy_styles import PORTRAIT_STYLES as old
    original = copy.deepcopy((PORTRAIT_STYLES, old))
    for identifier in PORTRAIT_STYLES:
        for mode in ("neutral", "male", "female"):
            report = portrait_style_effects({"portrait_style": identifier, "portrait_style_amount": 68,
                                             "portrait_mode": mode, "portrait_style_version": version})
            json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert (PORTRAIT_STYLES, old) == original


@pytest.mark.parametrize("version,identifier,mode,lip", [
    (2, "sweet_energy", "neutral", "auto"),
    (2, "hongkong_retro", "female", "auto"),
    (2, "hongkong_retro", "female", "original"),
    (2, "cream_soft", "male", "auto"),
    (1, "sweet_energy", "neutral", "auto"),
    (1, "hongkong_retro", "female", "auto"),
])
def test_materializing_style_preserves_exact_pixels_and_is_idempotent(version, identifier, mode, lip):
    params = validate_params({"portrait_style": identifier, "portrait_style_amount": 68,
                              "portrait_style_version": version, "portrait_mode": mode,
                              "lip_color": lip, "eye_size": 86, "lip_tint": 18,
                              "hsl": {"orange": {"s": 99}}, "contrast": 95,
                              "curve": [[0, .02], [.37, .4], [1, 1]],
                              "filter_style": "japanese_cream", "filter_amount": 22,
                              "film_enabled": False, "film_grain": 44})
    original = copy.deepcopy(params)
    manual = materialize_portrait_style(params)
    assert params == original
    assert manual["portrait_style"] == "none" and manual["portrait_style_amount"] == 0
    assert materialize_portrait_style(manual) == manual
    for key in ("filter_style", "filter_amount", "film_grain", "portrait_mode", "portrait_style_version"):
        assert manual[key] == params[key]
    doc = document()
    state = {"face": sample_face()}
    np.testing.assert_array_equal(render(doc, params, portrait_state=state),
                                  render(doc, manual, portrait_state=state))
    # A later effective slider edit is truly manual and can reach zero.
    manual["eye_size"] = 0
    assert resolve_style_params(manual)["eye_size"] == 0


def test_original_lip_color_overrides_tint_but_preserves_manual_saturation():
    params = {"lip_color": "original", "lip_tint": 80, "lip_saturation": 23,
              "portrait_mode": "female", "portrait_style": "hongkong_retro", "portrait_style_amount": 100}
    resolved = resolve_style_params(params)
    assert resolved["lip_tint"] == 0
    assert resolved["lip_saturation"] == 23
    assert params["lip_tint"] == 80
    assert resolve_style_params({**params, "lip_saturation": 0})["lip_saturation"] == 0


def test_style_resolution_is_bounded_and_never_accumulates_or_mutates():
    params = validate_params({"portrait_style": "hongkong_retro", "portrait_style_amount": 100,
                              "portrait_mode": "female", "contrast": 95, "lip_tint": 80,
                              "filter_style": "fresh_mint", "filter_amount": 75})
    snapshot = copy.deepcopy(params)
    first = resolve_style_params(params)
    params["portrait_style"] = "cream_soft"
    resolve_style_params(params)
    params["portrait_style"] = "hongkong_retro"
    again = resolve_style_params(params)
    assert first == again
    assert params == snapshot
    assert first["contrast"] == 100
    assert first["lip_tint"] == 100
    assert first["filter_style"] == "fresh_mint"
    assert first["filter_amount"] == 75


def test_portrait_and_filter_recipe_roundtrip(tmp_path):
    path = tmp_path / "portrait.png"
    pixels = np.rint((grid(160, 192) * .65 + .15)*255).astype(np.uint8)
    Image.fromarray(pixels).save(path)
    doc = load_document(path)
    params = {"portrait_style": "wedding_glow", "portrait_style_amount": 85,
              "portrait_mode": "female", "lip_color": "rose",
              "filter_style": "japanese_cream", "filter_amount": 32, "exposure": .15}
    state = {"face": sample_face()}
    before = render(doc, params, portrait_state=state)
    target = tmp_path / "style.json"
    save_recipe(target, doc, params, state)
    loaded = load_recipe(target)
    np.testing.assert_array_equal(before, render(doc, loaded["params"], portrait_state=loaded["portrait_state"]))
    assert loaded["params"]["portrait_style_amount"] == 85
    assert loaded["params"]["filter_amount"] == 32
    assert loaded["params"]["exposure"] == .15


@pytest.mark.parametrize("invalid", [{"portrait_style": "missing"}, {"filter_style": "bad"},
                                     {"portrait_mode": "automatic"}, {"lip_color": "unknown"},
                                     {"portrait_style_amount": 101}, {"filter_amount": float("nan")},
                                     {"film_enabled": 1}, {"film_format_mm": 0}, {"mouth_close": 100}])
def test_invalid_style_and_film_fields_are_rejected(invalid):
    with pytest.raises(ValueError):
        validate_params(invalid)


def test_disabled_or_zero_strength_film_does_not_change_pixels_or_load_native_backend():
    doc = document()
    before = render(doc, {})
    np.testing.assert_array_equal(before, render(doc, {"film_enabled": False, "film_stock": "not_a_profile"}))
    np.testing.assert_array_equal(before, render(doc, {"film_enabled": True, "film_amount": 0}))
