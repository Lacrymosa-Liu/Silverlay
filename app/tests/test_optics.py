"""Offline calibration matching, sync, geometry and native reference values."""
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest

from qingying import engine, optics


FUJI = dict(raw=True, source_format="RAF", camera_make="FUJIFILM",
            camera_model="X-T30", lens_model="XF35mmF2 R WR",
            focal_length=35., aperture=6.400000095367432)
CANON = dict(raw=True, source_format="CR3", camera_make="Canon",
             camera_model="EOS R50", lens_model="EF-S18-55mm f/3.5-5.6 IS",
             focal_length=18., aperture=22.)
KIT = dict(CANON, lens_model="RF-S18-45mm F4.5-6.3 IS STM", aperture=5.6)
ZOOM = dict(FUJI, lens_model="XF18-55mmF2.8-4 R LM OIS", focal_length=28., aperture=4.)
ALL = dict(lens_distortion=100., lens_vignette=100., lens_tca=100.)


def test_licence_and_distribution():
    notice = optics._DATA.parent / "COPYING.CC_BY-SA_3.0"
    assert "Attribution-ShareAlike 3.0 Unported" in notice.read_text("utf-8")
    with zipfile.ZipFile(optics._DATA) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == 93
    assert optics._member("catalog.json")["license"] == "CC-BY-SA-3.0"
    for fmt, ncameras, nlenses in (("RAF", 14, 36), ("CR3", 5, 56)):
        cameras, lenses = optics._catalog()[fmt]
        assert (len(cameras), len(lenses)) == (ncameras, nlenses)
        # Check every map for fold-over and every gain for non-finite data.
        r = np.linspace(0., 1., 101)
        for _, member in lenses.values():
            table = optics._member(member)
            d = np.array(table["distortion"])[:, 1:]
            target = r * (1 + np.polynomial.polynomial.polyval(r, d.T))
            assert np.all(np.diff(target, axis=1) > 0)
            for _, aps in table["vignette"]:
                g = 1 + r**2 * np.polynomial.polynomial.polyval(r**2, np.array(aps)[:, 1:].T)
                assert np.all(np.isfinite(g)) and np.min(g) > 0


@pytest.mark.parametrize("meta", [FUJI, CANON, ZOOM,
    dict(FUJI, camera_model="FUJIFILM X-T30 II", lens_model="Fujifilm XF 35mm f/2.0 R WR"),
    dict(CANON, camera_model="Canon EOS R10", lens_model="Canon EF-S 18-55mm F3.5-5.6 IS")])
def test_normalised_match(meta):
    info = optics.profile_info(meta)
    assert info["reason"] == ""
    assert info["distortion"] and info["tca"] and info["vignette"]
    patch, warnings = optics.available_params(meta, ALL)
    assert patch == ALL and patch is not ALL and not warnings


@pytest.mark.parametrize("patch", [
    {"raw": False}, {"source_format": "JPG"}, {"camera_model": "X-T1"},
    {"camera_make": ""}, {"camera_make": "Canon"}, {"lens_model": ""},
    {"lens_model": "XF35mmF2 R WR II"}, {"lens_model": "XF33mmF2 R WR"},
    {"focal_length": 50}, {"focal_length": None}, {"focal_length": float("nan")},
    {"original_width": 4000, "original_height": 4000}])
def test_reject_unmatched_or_ambiguous_metadata(patch):
    meta = dict(FUJI, **patch)
    info = optics.profile_info(meta)
    assert info["reason"] and not any(info[k] for k in ("distortion", "tca", "vignette"))
    clean, warning = optics.available_params(meta, dict(ALL, exposure=1.25))
    assert warning and clean["exposure"] == 1.25 and not any(clean[k] for k in ALL)
    assert ALL["lens_tca"] == 100.
    rgb = np.zeros((5, 7, 3), np.float32)
    assert optics.correct_linear(meta, rgb, clean) is rgb
    with pytest.raises(ValueError, match="无法应用镜头"):
        optics.correct_linear(meta, rgb, ALL)
    with pytest.raises(ValueError, match="无法应用镜头"):
        optics.warp(meta, rgb, None, ALL)


@pytest.mark.parametrize("meta,key", [
    (dict(FUJI, aperture=None), "lens_vignette"),
    (dict(CANON, aperture=1000), "lens_vignette"),
    (KIT, "lens_tca")])
def test_partial_support_skips_only_unavailable_controls(meta, key):
    cleaned, notes = optics.available_params(meta, ALL)
    expected = dict(ALL)
    expected[key] = 0
    assert cleaned == expected and notes
    assert optics.available_params(meta, expected)[1] == []


@pytest.mark.parametrize("meta,corner,edge,red,blue", [
    # Independent Lensfun 1.18.0 maps at 301 x 201, flags 40, 1 or 2.
    (FUJI, (291.9563, 194.63754), 1.0661205, 245.00734, 244.99738),
    (CANON, (296.1344, 197.42302), 1.1813895, 245.04472, 244.99341),
    (KIT, (289.5861, 193.05742), 1.1477323, None, None),
    (ZOOM, (299.8405, 199.89337), 1.2112849, 245.00696, 245.01015),
])
def test_native_map_reference(meta, corner, edge, red, blue):
    shape = (201, 301, 3)
    _, curves = optics._lookup(meta)
    _, mx, my = next(optics._remap_grid(shape, None, 1, curves["distortion"]))
    assert np.allclose([mx[-1, -1], my[-1, -1]], corner, rtol=0, atol=.002)
    assert (mx[100, 150], my[100, 150]) == (150., 100.)
    gain = optics.correct_linear(meta, np.ones(shape, np.float32), {"lens_vignette": 100})
    assert gain[185, 245, 0] == pytest.approx(edge, abs=.0001)
    assert gain[100, 150, 1] == 1 and np.max(gain) <= 4
    if red is None:
        assert curves["tca"] is None and gain[-1, -1, 2] == 4.
    else:
        for start, ref in ((0, red), (3, blue)):
            _, x, _ = next(optics._remap_grid(shape, None, 1., curves["tca"][start:start+3]))
            assert x[185, 245] == pytest.approx(ref, abs=.0002)


def test_missing_database_is_recoverable(monkeypatch, tmp_path):
    optics._catalog.cache_clear()
    monkeypatch.setattr(optics, "_DATA", tmp_path / "absent.zip")
    assert "缺失" in optics.profile_info(CANON)["reason"]
    assert optics.available_params(CANON, {}) == ({}, [])


def test_linear_headroom_inverse_geometry_and_alpha():
    shape = (601, 901)
    yy, xx = np.indices(shape, dtype=np.float32)
    src = np.dstack([xx / 900, yy / 600, np.ones_like(yy)])
    src.setflags(write=False)
    alpha = np.ones(shape, np.float32)
    alpha[:, :150] = 0
    assert optics.correct_linear(None, src, {}) is src
    none_rgb, none_alpha = optics.warp(None, src, alpha, {})
    assert none_rgb is src and none_alpha is alpha
    result = optics.correct_linear(CANON, src, ALL)
    assert result[-1, -1, 2] > 1 and not np.shares_memory(result, src)
    aligned = optics.correct_linear(CANON, src, {"lens_tca": 100})
    assert np.array_equal(aligned[..., 1], src[..., 1])
    assert not np.array_equal(aligned[..., 0], src[..., 0])
    out, mask = optics.warp(CANON, src, alpha, ALL)
    assert np.all(out[mask == 0] == 0) and np.allclose(out[..., 2][mask > .1], 1)
    coords, _ = optics.warp(CANON, src, None, ALL, linear=True)
    assert coords[300, 450, 0] == .5
    assert coords[-1, -1, 0] == pytest.approx(296.1344 / 300., abs=.00008)
    portrait = np.rot90(src)
    rotated, _ = optics.warp(CANON, portrait, None, ALL, linear=True)
    assert np.max(np.abs(np.rot90(coords) - rotated)) < .0001


def test_noninteger_zoom_interpolation_and_cancellation():
    meta = dict(ZOOM, focal_length=30.123, aperture=6.62)
    assert optics.profile_info(meta)["reason"] == ""
    rgb = np.ones((1220, 1830, 3), np.float32)
    def cancel():
        raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        optics.correct_linear(meta, rgb, ALL, cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        optics.warp(meta, rgb, None, ALL, cancel)


def test_thumbnail_metadata_and_damaged_raw(tmp_path):
    image = tmp_path / "example.jpg"
    Image.new("RGB", (40, 30)).save(image)
    meta = CANON.copy()
    thumb = engine.load_thumbnail(image, 20, metadata=meta)
    assert thumb.width == 20 and not meta["raw"] and "lens_model" not in meta
    assert not optics.read_metadata(image)["raw"]
    damaged = tmp_path / "损坏.CR3"
    damaged.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="RAW"):
        optics.read_metadata(damaged)


def _chart(meta=CANON, source="chart.CR3"):
    """A sampled chart only. Real RAW regression lives in tools/verify_optics.py."""
    x = np.random.default_rng(24).random((440, 660, 3), dtype=np.float32) * .47
    x.flags.writeable = False
    return engine.Document(str(source), x, metadata=meta.copy(), source_hash="b" * 64)


def test_recipe_optics_controls_and_legacy_defaults(tmp_path):
    from qingying import recipe

    doc = _chart(source=tmp_path / "chart.CR3")
    current = tmp_path / "calibrated.qingying.json"
    recipe.save_recipe(current, doc, ALL)
    restored = recipe.load_recipe(current)
    assert restored["version"] == 5
    assert all(restored["params"][key] == ALL[key] for key in ALL)
    schema = recipe.parameter_schema()["properties"]
    for key in ALL:
        assert schema[key]["minimum"] == 0 and schema[key]["maximum"] == 100
        assert schema[key]["default"] == 0 and "source.optics" in schema[key]["description"]
        for value in (-.1, 100.01, True, float("inf")):
            with pytest.raises(ValueError):
                recipe.validate_params({key: value})
    old = tmp_path / "neutral.qingying.json"
    recipe.save_recipe(old, doc, {})
    assert all(key not in old.read_text("utf-8") for key in ALL)
    assert all(recipe.load_recipe(old)["params"][key] == 0 for key in ALL)


def test_cached_lens_stages_match_direct_and_precede_crop(monkeypatch):
    from qingying import framing
    from qingying.preview_cache import PreviewCache

    monkeypatch.setenv("QINGYING_GPU", "0")
    doc = _chart()
    cache = PreviewCache()
    original, _ = engine.render_with_alpha(doc, {}, cache=cache)
    assert np.array_equal(original, engine.linear_to_srgb(doc.rgb))
    last = original
    for p in ({"lens_tca": 100}, {"lens_vignette": 80, "lens_tca": 100},
              ALL, dict(ALL, lens_distortion=32), {}):
        result, _ = engine.render_with_alpha(doc, p, cache=cache)
        assert np.array_equal(engine.render(doc, p), result)
        assert not np.array_equal(result, last)
        last = result
    assert np.array_equal(last, original)
    assert cache.stage_hits["local"] >= 1
    frame = framing.validate_frame(dict(turns=1, bounds=[.2, .1, .8, .95]))
    expected = framing.transform(engine.render(doc, ALL), frame)
    cropped = engine.render(doc, ALL, portrait_state={"frame": frame})
    assert np.array_equal(expected, cropped)


def test_restricting_grading_to_subject_preserves_lens_corrections(monkeypatch):
    from qingying import regions

    monkeypatch.setenv("QINGYING_GPU", "0")
    doc = _chart()
    mask = np.zeros(doc.rgb.shape[:2], np.float32)
    monkeypatch.setattr(regions, "document_regions", lambda doc, need_skin: (mask, None))
    baseline = engine.render(doc, ALL)
    # No subject in the synthetic mask. Exposure must disappear, optics remain.
    scoped = engine.render(doc, dict(ALL, grade_scope="subject", exposure=1.5))
    assert np.array_equal(scoped, baseline)


def test_sync_reuses_only_strengths_and_checks_target_lens(monkeypatch):
    from qingying import batch, sync

    source = dict(ALL, contrast=10)
    preset = sync.make_preset("镜头和光线", source, ["optics", "light"])
    assert set(preset["values"]).isdisjoint(CANON)
    assert "optics" not in sync.DEFAULT_GROUPS and sync.groups_for(ALL) == ["optics"]
    for meta, supported in ((CANON, set(ALL)), (FUJI, set(ALL)),
                            (KIT, {"lens_distortion", "lens_vignette"}), ({}, set())):
        doc = _chart(meta=meta)
        monkeypatch.setattr(batch, "_open", lambda item, full: doc)
        item = batch.Item.from_pair(doc.path, pair=({"saturation": 17}, None))
        result = batch.adjusted(item, preset=preset)
        assert result.status == ("done" if len(supported) == 3 else "warning")
        if result.status == "warning":
            assert "跳过镜头" in result.message
        assert result.updated.params["contrast"] == 10
        assert result.updated.params["saturation"] == 17
        assert {k for k in ALL if result.updated.params[k]} == supported
        assert not any(item.params[k] for k in ALL)
    assert all(preset["values"][k] == 100 for k in ALL)
    # A caller without the target metadata must not silently apply a profile.
    clean, _, notes = sync.apply_preset({}, None, preset)
    assert not any(clean[k] for k in ALL) and notes


def test_headless_session_provides_profile_and_rejects_unsafe_direct_edits():
    from qingying.mcp_server import EditorSession

    session = EditorSession()
    state = session.replace_document(_chart(FUJI), {}, None)
    assert state["source"]["optics"] == optics.profile_info(FUJI)
    assert session.commit(ALL, {})["revision"] == 2
    session.replace_document(_chart({}), {}, None)
    state = session.state()
    with pytest.raises(ValueError, match="无法应用镜头"):
        session.commit(ALL, {})
    assert state == session.state()


def test_actual_raster_batch_skip_and_non_lens_control(tmp_path):
    from qingying import batch, sync

    sample = tmp_path / "棚拍.jpg"
    Image.new("RGB", (320, 240), "#123456").save(sample)
    item = batch.Item.from_pair(sample)
    preset = sync.make_preset("光色加镜头", dict(ALL, exposure=.25), ["light", "optics"])
    row = batch.adjusted(item, preset=preset)
    assert row.status == "warning" and "跳过镜头" in row.message
    assert row.updated.params["exposure"] == .25
    assert not any(row.updated.params[k] for k in ALL)
    exported = batch.export_item(row.updated, batch.Output(str(tmp_path / "output")))
    assert exported.status == "done" and Path(exported.output).is_file()


def test_high_iso_alignment_preserves_correlated_grain_before_denoising(monkeypatch):
    from qingying import detail
    monkeypatch.setenv("QINGYING_GPU", "0")
    mono = np.random.default_rng(104).uniform(.1, .3, (700, 1050)).astype(np.float32)
    noisy = np.repeat(mono[..., None], 3, axis=-1)
    doc = engine.Document("noisy.CR3", noisy, metadata=dict(CANON, iso_speed=32000))
    amount = {"lens_tca": 100}
    flat = optics.correct_linear(CANON, noisy, amount)
    protected = optics.correct_linear(doc, noisy, amount)
    # A grey chart has no true colour fringes. The high-ISO path must limit
    # colour noise from moving the shared residual independently.
    assert np.std(protected[..., 0] - mono) < .4 * np.std(flat[..., 0] - mono)
    assert np.array_equal(protected[..., 1], mono)
    captured = []
    def denoise(rgb, *_):
        captured.append(rgb.copy())
        return rgb.copy()
    monkeypatch.setattr(detail, "denoise_linear", denoise)
    engine.render(doc, dict(amount, denoise_chroma=85))
    assert len(captured) == 1 and np.array_equal(captured[0], protected)


def test_real_bayer_chart_checks_full_and_half_demosaicing(tmp_path):
    from tools.verify_windows_runtime import check_raw_chart

    result = {}
    check_raw_chart(engine, tmp_path, result, verbose=False)
    assert result["cfa_readback"]["full"]["nonzero_rows"] == 384
    assert result["cfa_readback"]["proxy"]["nonzero_rows"] == 192


def test_sparse_guided_loop_failure_rejected_without_rejecting_dark_photos():
    pixels = np.zeros((2000, 480, 3), np.uint16)
    engine._check_raw_scanlines(pixels)  # real black frame
    pixels[500:620, 50:285, :] = 1000
    engine._check_raw_scanlines(pixels)  # isolated strip of illuminated film
    pixels.fill(0)
    for start in (0, 400, 720, 976, 1181, 1345, 1476, 1581, 1665, 1732, 1786):
        pixels[start] = 12400
    for damaged in (pixels, pixels.swapaxes(0, 1)):
        with pytest.raises(ValueError, match="异常空行"):
            engine._check_raw_scanlines(damaged)


def test_non_wine_does_not_replace_the_installed_backend(monkeypatch):
    from qingying import windows_compat
    windows_compat.ensure_native_openmp.cache_clear()
    monkeypatch.setattr(windows_compat, "using_wine", lambda: False)
    assert not windows_compat.ensure_native_openmp()
    windows_compat.ensure_native_openmp.cache_clear()


def test_packaged_sidecar_uses_its_own_relative_image_path(tmp_path, monkeypatch):
    import json
    from qingying import recipe
    folder = tmp_path / "照片项目"
    (folder / "RAW").mkdir(parents=True)
    original = folder / "RAW" / "test.CR3"
    record = {
        "format": "qingying-recipe", "version": 5,
        "source": {"path": "RAW/test.CR3", "sha256": "a" * 64},
        "params": {"lens_tca": 35},
    }
    sidecar = folder / "portable.json"
    sidecar.write_text(json.dumps(record), "utf-8")
    monkeypatch.chdir(tmp_path)
    opened = recipe.load_recipe(sidecar)
    assert opened["source"]["path"] == str(original)
    assert opened["source"]["sha256"] == "a" * 64
    assert opened["params"]["lens_tca"] == 35
