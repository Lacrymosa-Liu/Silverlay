"""Regression tests for RAW, catalog proxies, colour and high-bit-depth export."""
from __future__ import annotations

from types import SimpleNamespace
import io

import imagecodecs
import numpy as np
from PIL import Image, JpegImagePlugin
import pytest
import rawpy
import tifffile

from qingying import engine, photo_io, recipe


@pytest.mark.parametrize("suffix", [".RAF", ".CR3"])
def test_raw_thumbnail_half_proxy_and_full_are_distinct(monkeypatch, tmp_path, suffix):
    # An intentionally different embedded preview catches accidental JPEG export.
    data = io.BytesIO()
    exif = Image.Exif()
    exif[271], exif[272], exif[274], exif[306] = "Sample", "Demo", 6, "2020:03:01 01:02:03"
    Image.new("RGB", (120, 80), (222, 9, 6)).save(data, format="JPEG", exif=exif)
    called = []

    class Camera:
        sizes = SimpleNamespace(raw_width=150, raw_height=100, width=120, height=80,
                                iwidth=120, iheight=80, flip=6)
        lens = SimpleNamespace(model="Fixture lens")
        other = SimpleNamespace(iso_speed=12800, shutter_speed=1/100, aperture=2.8, focal_length=35)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_thumb(self):
            return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=data.getvalue())

        def postprocess(self, **kwargs):
            called.append(kwargs)
            pixels = np.zeros((120, 80, 3), dtype=np.uint16)
            pixels[..., 1] = 65535
            return pixels[::2, ::2] if kwargs["half_size"] else pixels

    source = tmp_path / ("拍摄" + suffix)
    source.write_bytes(b"stubbed sensor")
    monkeypatch.setattr(rawpy, "imread", lambda _: Camera())
    thumb = engine.load_thumbnail(source, 60)
    assert thumb.size == (40, 60) and thumb.getpixel((3, 3))[0] > 200
    assert called == []
    proxy = engine.load_proxy(source, 48)
    assert proxy.rgb.shape == (48, 32, 3) and proxy.metadata["preview_only"]
    assert proxy.metadata["original_width"] == 80 and proxy.metadata["original_height"] == 120
    with pytest.raises(ValueError, match="预览代理"):
        engine.export_document(proxy, {}, tmp_path / "preview.tif")
    source_doc = engine.load_document(source)
    assert [c["half_size"] for c in called] == [True, False]
    assert all(c["output_bps"] == 16 and c["use_camera_wb"] and c["gamma"] == (1, 1)
               and c["no_auto_bright"] for c in called)
    assert source_doc.metadata["date_stamp"] == "'20 3 1"
    assert source_doc.metadata["camera_model"] == "Demo" and source_doc.metadata["lens_model"] == "Fixture lens"
    assert proxy.source_hash == source_doc.source_hash == engine.hash_file(source)
    assert not source_doc.rgb.flags.writeable
    saved = tmp_path / "真实传感器.tiff"
    engine.export_document(source_doc, {}, saved)
    decoded = tifffile.imread(saved)
    assert decoded.shape == (120, 80, 3)
    assert np.all(decoded[..., 1] == 65535) and not decoded[..., 0].any()


def test_proxy_cannot_export_even_when_already_small(tmp_path):
    path = tmp_path / "小图.png"
    Image.new("RGB", (19, 21)).save(path)
    proxy = engine.load_proxy(path)
    with pytest.raises(ValueError, match="原始尺寸"):
        engine.export_document(proxy, {}, tmp_path / "small.png")


@pytest.fixture
def gradient(tmp_path):
    y, x = np.mgrid[:65, :513].astype(np.float32)
    encoded = np.stack((x/512, y/64, (x/512+y/64)/2), axis=-1)
    return engine.Document(str(tmp_path / "source.tif"), engine.srgb_to_linear(encoded),
                           np.broadcast_to(y/64, y.shape))


@pytest.mark.parametrize("extension,depth,actual", [
    ("png", None, 8), ("png", 16, 16), ("tiff", 8, 8), ("tif", None, 16),
])
@pytest.mark.parametrize("profile", engine.PROFILES)
def test_tagged_color_and_alpha_roundtrip(gradient, tmp_path, extension, depth, actual, profile):
    out = tmp_path / f"导出.{extension}"
    engine.export_document(gradient, {}, out, depth=depth, profile=profile, overwrite=False)
    with Image.open(out) as image:
        assert image.info["icc_profile"] == photo_io.output_icc(profile)
    reopened = engine.load_document(out)
    assert reopened.metadata["bit_depth"] == actual
    assert reopened.metadata["embedded_icc"]
    assert not reopened.alpha.flags.writeable
    np.testing.assert_allclose(reopened.alpha, gradient.alpha, atol=.51 / (2**actual - 1))
    np.testing.assert_allclose(reopened.rgb, gradient.rgb, atol=.009 if actual == 8 else .00012)
    if actual == 16:
        assert len(np.unique(reopened.rgb[20, :, 0])) > 500


@pytest.mark.parametrize("quality", [90, 95, 100])
@pytest.mark.parametrize("profile", engine.PROFILES)
def test_high_entropy_jpeg_does_not_overrun_encoder(tmp_path, quality, profile):
    # Optimized Huffman encoding in Pillow 13 underestimated the output buffer.
    rng = np.random.default_rng(14)
    pixels = rng.integers(0, 256, (150, 220, 4), np.uint8)
    pixels[..., 3] = 255
    pixels[:, :12, 3] = 0
    src = tmp_path / "随机.png"
    Image.fromarray(pixels).save(src)
    doc = engine.load_document(src)
    target = tmp_path / "高频.jpg"
    engine.export_document(doc, {}, target, quality=quality, profile=profile)
    with Image.open(target) as image:
        assert JpegImagePlugin.get_sampling(image) == 0
        assert image.size == (220, 150)
        assert image.info["icc_profile"] == photo_io.output_icc(profile)
        image.load()
        assert min(image.getpixel((1, 3))) >= 245


def test_tiff_orientation_and_associated_alpha(tmp_path):
    rgba = np.zeros((4, 7, 4), np.uint16)
    rgba[1, 2] = (8192, 16384, 32768, 32768)
    out = tmp_path / "premultiplied.tif"
    tifffile.imwrite(out, rgba, photometric="rgb", extrasamples=["assocalpha"],
                     extratags=[(274, "H", 1, 6, False)])
    doc = engine.load_document(out)
    assert doc.rgb.shape == (7, 4, 3)
    np.testing.assert_allclose(engine.render(doc, {})[2, 2], [.25, .5, 1.], atol=2e-6)
    assert doc.alpha[2, 2] == pytest.approx(32768/65535)
    assert doc.rgb[0, 0].sum() == 0.


def test_gray_miniswhite_and_planar_rgb(tmp_path):
    values = np.array([[0, 16383, 32768, 65535]], dtype=np.uint16)
    name = tmp_path / "scan.tif"
    tifffile.imwrite(name, values, photometric="miniswhite")
    doc = engine.load_document(name)
    np.testing.assert_allclose(engine.render(doc, {})[..., 1], (65535-values) / 65535., atol=2e-6)
    planar = np.stack((values, values, values))
    tifffile.imwrite(name, planar, photometric="rgb", planarconfig="separate")
    doc = engine.load_document(name)
    np.testing.assert_allclose(engine.render(doc, {})[..., 1], values / 65535., atol=2e-6)


def test_linear_icc_16bit_is_not_treated_as_srgb(tmp_path):
    levels = np.arange(0, 65535, 25, dtype=np.uint16).reshape(19, 138)
    rgb = np.repeat(levels[..., None], 3, axis=2)
    name = tmp_path / "linear.tif"
    tifffile.imwrite(name, rgb, photometric="rgb", iccprofile=imagecodecs.cms_profile("linearrgb"))
    doc = engine.load_document(name)
    np.testing.assert_allclose(doc.rgb[..., 1], levels / 65535., atol=1.3e-4)
    tifffile.imwrite(name, rgb, photometric="rgb", iccprofile=b"malformed")
    with pytest.raises(ValueError, match="ICC"):
        engine.load_document(name)


def test_tiff_input_size_guard_runs_before_pixel_decode(tmp_path, monkeypatch):
    name = tmp_path / "big.tif"
    tifffile.imwrite(name, np.zeros((20, 40, 3), np.uint16), photometric="rgb")
    monkeypatch.setattr(engine, "MAX_IMAGE_PIXELS", 799)
    monkeypatch.setattr(tifffile.TiffPage, "asarray", lambda *a, **k: pytest.fail("eager decode"))
    with pytest.raises(engine.ImageSizeError):
        engine.load_document(name)


def test_resize_is_linear_premultiplied_and_never_upscales(tmp_path):
    rgb = np.array([[[1., 0., 0.], [0., 0., 1.]]], np.float32)
    alpha = np.array([[1., 0.]], np.float32)
    doc = engine.Document("source.png", rgb, alpha)
    path = tmp_path / "target.png"
    engine.export_document(doc, {}, path, max_edge=1, depth=16)
    loaded = engine.load_document(path)
    np.testing.assert_allclose(loaded.rgb[0, 0], [1, 0, 0], atol=1e-5)
    assert loaded.alpha[0, 0] == pytest.approx(.5, abs=1e-5)
    doc.alpha = None
    engine.export_document(doc, {}, path, max_edge=1, depth=16)
    np.testing.assert_allclose(engine.load_document(path).rgb[0, 0], [.5, 0, .5], atol=2e-5)
    engine.export_document(doc, {}, path, max_edge=4000)
    assert engine.load_document(path).width == 2


@pytest.mark.parametrize("kwargs", [
    {"profile": "invalid"}, {"depth": 10}, {"depth": True}, {"depth": 16},
    {"max_edge": 0}, {"max_edge": 1600.1}, {"overwrite": 1},
])
def test_invalid_output_plan_is_rejected_before_render(tmp_path, gradient, monkeypatch, kwargs):
    monkeypatch.setattr(engine, "render_with_alpha", lambda *a, **k: pytest.fail("render called"))
    with pytest.raises(ValueError):
        engine.export_document(gradient, {}, tmp_path / "invalid.jpg", **kwargs)


def test_no_clobber_is_atomic_against_competing_writer(tmp_path, gradient, monkeypatch):
    target = tmp_path / "export.tif"
    encode = photo_io.encode

    def write_elsewhere(*args):
        encode(*args)
        target.write_bytes(b"already published")

    monkeypatch.setattr(photo_io, "encode", write_elsewhere)
    with pytest.raises(FileExistsError):
        engine.export_document(gradient, {}, target, overwrite=False)
    assert target.read_bytes() == b"already published"
    assert not list(tmp_path.glob(".qingying-*.tmp"))


def test_cancel_after_encoding_preserves_previous_output(tmp_path, gradient, monkeypatch):
    path = tmp_path / "export.png"
    path.write_bytes(b"existing")
    done = []
    encode = photo_io.encode

    def late_cancel(*args):
        encode(*args)
        done.append(True)

    monkeypatch.setattr(photo_io, "encode", late_cancel)
    with pytest.raises(engine.RenderCancelled):
        engine.export_document(gradient, {}, path, cancel_check=lambda: bool(done))
    assert path.read_bytes() == b"existing"
    assert not list(tmp_path.glob(".qingying-*.tmp"))
