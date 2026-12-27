from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
import pytest

from qingying.engine import Document, export_document, hash_file, load_document, prepare_preview, render, render_with_alpha, srgb_to_linear
from qingying.recipe import default_params, load_recipe, save_recipe, validate_params, validate_portrait_state


def test_exposure_is_linear_and_does_not_modify_source():
    pixels = np.full((8, 9, 3), .18, dtype=np.float32)
    original = pixels.copy()
    doc = Document("gray.png", pixels)
    result = srgb_to_linear(render(doc, {"exposure": 1}))
    np.testing.assert_allclose(result, .36, atol=1e-6)
    np.testing.assert_array_equal(doc.rgb, original)


def test_png_export_preserves_pixels_alpha_and_source(tmp_path):
    rng = np.random.default_rng(71)
    rgba = rng.integers(0, 256, (21, 31, 4), dtype=np.uint8)
    source = tmp_path / "测试.png"
    Image.fromarray(rgba).save(source)
    digest = hash_file(source)
    doc = load_document(source)
    target = tmp_path / "导出.png"
    export_document(doc, default_params(), target)
    with Image.open(target) as result:
        assert result.info["icc_profile"]
        np.testing.assert_array_equal(np.asarray(result), rgba)
    assert hash_file(source) == digest
    with pytest.raises(ValueError, match="原始照片"):
        export_document(doc, {}, source)


def test_export_rejects_preview_proxy(tmp_path):
    source = tmp_path / "large.png"
    Image.new("RGB", (90, 65), (30, 40, 50)).save(source)
    doc = load_document(source)
    preview = prepare_preview(doc, 32)
    assert max(preview.width, preview.height) == 32
    with pytest.raises(ValueError, match="原始尺寸"):
        export_document(preview, {}, tmp_path / "proxy.png")


def test_raw_uses_sensor_development_settings(tmp_path, monkeypatch):
    import rawpy
    called = {}

    class FakeRaw:
        other = SimpleNamespace(iso_speed=100, shutter_speed=.01, aperture=2, focal_length=35)
        sizes = SimpleNamespace(raw_width=7, raw_height=5, width=7, height=5, iwidth=7, iheight=5)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def postprocess(self, **kwargs):
            called.update(kwargs)
            return np.full((5, 7, 3), 32768, dtype=np.uint16)

    source = tmp_path / "test.CR2"
    source.write_bytes(b"fixture for mocked decoder")
    monkeypatch.setattr(rawpy, "imread", lambda path: FakeRaw())
    doc = load_document(source)
    assert called["gamma"] == (1, 1)
    assert called["output_bps"] == 16
    assert called["no_auto_bright"] and called["use_camera_wb"]
    assert called["output_color"] == rawpy.ColorSpace.sRGB
    assert doc.metadata["raw"] and doc.metadata["source_format"] == "CR2"
    np.testing.assert_allclose(doc.rgb, 32768 / 65535, atol=1e-7)


@pytest.mark.parametrize("extension,format_name", [("jpg", "JPEG"), ("png", "PNG")])
def test_raster_size_limit_rejects_before_pixel_decode(tmp_path, monkeypatch, extension, format_name):
    from qingying import engine
    class HeaderOnly:
        format = format_name
        size = (10001, 6000)
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def load(self): pytest.fail("Oversized raster must not decode pixels")
    source = tmp_path / ("oversized." + extension)
    source.write_bytes(b"header-only fixture")
    monkeypatch.setattr(engine.Image, "open", lambda path: HeaderOnly())
    with pytest.raises(ValueError, match="60,000,000 像素上限"):
        load_document(source)


@pytest.mark.parametrize("oversized_pair", ["sensor", "active", "output"])
def test_raw_size_limit_rejects_before_unpack_or_postprocess(tmp_path, monkeypatch, oversized_pair):
    import rawpy
    dimensions = dict(raw_width=20, raw_height=15, width=20, height=15, iwidth=20, iheight=15)
    width_key, height_key = {"sensor": ("raw_width", "raw_height"), "active": ("width", "height"), "output": ("iwidth", "iheight")}[oversized_pair]
    dimensions.update({width_key: 10001, height_key: 6000})
    closed = []
    class HeaderOnly:
        sizes = SimpleNamespace(**dimensions)
        def __enter__(self): return self
        def __exit__(self, *args): closed.append(True)
        def postprocess(self, **kwargs): pytest.fail("Oversized RAW must not unpack or demosaic")
    source = tmp_path / "oversized.NEF"
    source.write_bytes(b"header-only fixture")
    monkeypatch.setattr(rawpy, "imread", lambda path: HeaderOnly())
    with pytest.raises(ValueError, match="60,000,000 像素上限"):
        load_document(source)
    assert closed


def test_size_limit_accepts_exact_boundary_and_rejects_next_pixel(tmp_path, monkeypatch):
    from qingying import engine
    monkeypatch.setattr(engine, "MAX_IMAGE_PIXELS", 63)
    exact = tmp_path / "exact.png"
    Image.new("RGB", (9, 7)).save(exact)
    assert load_document(exact).width == 9
    above = tmp_path / "above.jpg"
    Image.new("RGB", (8, 8)).save(above)
    with pytest.raises(ValueError, match="63 像素上限"):
        load_document(above)


@pytest.mark.parametrize("invalid", [
    {"bogus": 1}, {"exposure": float("nan")}, {"saturation": True},
    {"exposure": 4}, {"hsl": {"cyan": {"h": 1}}},
    {"curve": [[0, 0], [.5, .7], [.5, .6], [1, 1]]},
])
def test_parameters_reject_invalid_states(invalid):
    with pytest.raises(ValueError):
        validate_params(invalid)


def test_recipe_roundtrip_reproduces_render_and_has_no_pixels(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (12, 9), (150, 70, 40)).save(source)
    doc = load_document(source)
    params = {"exposure": .4, "hsl": {"orange": {"s": -15, "l": 10}}, "curve": [[0, 0], [.4, .5], [1, 1]]}
    target = tmp_path / "edit.qingying.json"
    save_recipe(target, doc, params)
    recipe = load_recipe(target)
    assert recipe["source"]["sha256"] == doc.source_hash
    assert "rgb" not in target.read_text("utf-8")
    np.testing.assert_array_equal(render(doc, params), render(doc, recipe["params"]))
    old_bytes = target.read_bytes()
    with pytest.raises(ValueError):
        save_recipe(target, doc, {"exposure": float("nan")})
    assert target.read_bytes() == old_bytes


def test_recipe_rejects_duplicate_fields_and_unknown_fields(tmp_path):
    target = tmp_path / "invalid.json"
    target.write_text('{"format":"qingying-recipe","format":"other"}', encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_recipe(target)
    target.write_text('{"version":1,"unexpected":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="不支持的字段"):
        load_recipe(target)


@pytest.mark.parametrize("version", [1, 2])
def test_old_recipe_migrates_preserving_supported_parameters(tmp_path, version):
    target = tmp_path / "legacy.json"
    target.write_text(json.dumps({"format": "qingying-recipe", "version": version,
                                  "source": {"path": "original.jpg", "sha256": "a" * 64},
                                  "params": {"exposure": .7, "skin_smooth": 30, "head_size": -40},
                                  "portrait_state": {"face": None, "strokes": [], "spots": []}}), encoding="utf-8")
    loaded = load_recipe(target)
    assert loaded["version"] == 4
    assert loaded["params"]["portrait_style_version"] == 1
    assert loaded["params"]["skin_algorithm_version"] == 1
    assert loaded["params"]["exposure"] == .7
    assert loaded["params"]["skin_smooth"] == 30
    assert loaded["params"]["head_size"] == 0
    assert loaded["params"]["face_slim"] == 0
    assert loaded["params"]["under_eye"] == 0
    assert loaded["portrait_state"]["local_strokes"] == []
    assert loaded["portrait_state"]["liquify"] == []


def test_retouch_operations_roundtrip_in_recipe(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (12, 9), (150, 70, 40)).save(source)
    doc = load_document(source)
    state = {"face": None, "strokes": [],
             "local_strokes": [{"mode": "dodge", "points": [[.2, .3], [.5, .6]], "radius": .05, "strength": .3}],
             "liquify": [{"mode": "push", "start": [.3, .4], "end": [.4, .4], "radius": .08, "strength": .5}],
             "spots": [{"mode": "heal", "source": [.2, .2], "target": [.3, .3], "radius": .03, "strength": .8}]}
    path = tmp_path / "retouch.json"
    save_recipe(path, doc, {}, state)
    assert load_recipe(path)["portrait_state"] == {**validate_portrait_state(None),**state}


def test_v3_recipe_keeps_legacy_skin_style_and_can_resave(tmp_path):
    source = tmp_path / "legacy-source.png"
    Image.new("RGB", (48, 40), (150, 100, 90)).save(source)
    doc = load_document(source)
    path = tmp_path / "v3.json"
    path.write_text(json.dumps({"format":"qingying-recipe", "version":3,
        "source":{"path":str(source),"sha256":doc.source_hash},
        "params":{"skin_smooth":80,"skin_shine":60,"skin_blemish":90},
        "portrait_state":{"strokes":[{"mode":"add","points":[[.5,.5]],"radius":.2}]}}),encoding="utf-8")
    loaded=load_recipe(path)
    assert loaded["params"]["skin_algorithm_version"]==1
    assert loaded["params"]["portrait_style_version"]==1
    old=render(doc,loaded["params"],portrait_state=loaded["portrait_state"])
    saved=tmp_path/"resaved.json"
    save_recipe(saved,doc,loaded["params"],loaded["portrait_state"])
    reopened=load_recipe(saved)
    assert reopened["version"]==4
    np.testing.assert_array_equal(old,render(doc,reopened["params"],portrait_state=reopened["portrait_state"]))


@pytest.mark.parametrize("state", [
    {"liquify": [{"mode": "push", "start": [2, .1], "end": [.2, .2], "radius": .1, "strength": .5}]},
    {"liquify": [{"mode": "push", "start": [.1, .1], "end": [.2, .2], "radius": float("nan"), "strength": .5}]},
    {"spots": [{"mode": "clone", "source": [.1, .1], "target": [.2, .2], "radius": .1, "strength": 2}]},
    {"local_strokes": [{"mode": "unsupported", "points": [[.1, .1]], "radius": .1, "strength": .5}]},
])
def test_invalid_retouch_operations_are_rejected(state):
    with pytest.raises(ValueError):
        validate_portrait_state(state)


@pytest.mark.parametrize("params", [{"eye_size": 10}, {"under_eye": 20}, {"face_slim": 15}])
def test_face_controls_without_selected_face_report_error(params):
    doc = Document("source.png", np.full((8, 9, 3), .18, dtype=np.float32))
    with pytest.raises(ValueError, match="识别并选择人脸"):
        render(doc, params)


def test_export_uses_deformed_alpha_and_preserves_original(tmp_path):
    rgba = np.zeros((80, 96, 4), dtype=np.uint8)
    rgba[..., :3] = [180, 60, 30]
    rgba[..., 3] = np.linspace(0, 255, 96, dtype=np.uint8)[None, :]
    source = tmp_path / "transparent.png"
    Image.fromarray(rgba).save(source)
    doc = load_document(source)
    state = {"liquify": [{"mode": "push", "start": [.5, .5], "end": [.6, .5], "radius": .2, "strength": .7}]}
    rgb, alpha = render_with_alpha(doc, {}, portrait_state=state)
    assert float(np.abs(alpha - doc.alpha).max()) > .01
    target = tmp_path / "liquified.png"
    export_document(doc, {}, target, portrait_state=state)
    with Image.open(target) as output:
        pixels = np.asarray(output)
        np.testing.assert_array_equal(pixels[..., 3], np.rint(alpha * 255).astype(np.uint8))
        np.testing.assert_array_equal(pixels[..., :3], np.rint(rgb * 255).astype(np.uint8))
    assert hash_file(source) == doc.source_hash
