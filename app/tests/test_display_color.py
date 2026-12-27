"""Monitor transforms and clipping must never change saved sRGB data."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import imagecodecs
import numpy as np
from PySide6.QtGui import QImage
import pytest

from qingying import display_color as dc, engine
from qingying.canvas import rgb_image


def read(image):
    channels = 4 if image.hasAlphaChannel() else 3
    assert image.format() == (QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888)
    return (np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
            [:, :image.width()*channels].reshape(image.height(), image.width(), channels).copy())


def write(tmp_path, profile):
    path = tmp_path / f"屏幕 {profile}.ICM"
    path.write_bytes(imagecodecs.cms_profile(profile))
    return path


def test_monitor_auto_reads_one_file_and_falls_back_if_unavailable(tmp_path, monkeypatch):
    path = write(tmp_path, "displayp3")
    calls = []
    monkeypatch.setattr(dc, "_windows_profile", lambda hwnd: calls.append(hwnd) or path)
    result = dc.resolve(hwnd=13456)
    assert calls == [13456] and result.mode == "auto" and result.active and not result.warning
    assert result.name == "Display P3"
    assert dc.resolve("manual", path).key == result.key
    path.write_bytes(b"incomplete")
    fallback = dc.resolve()
    assert not fallback.active and fallback.warning and fallback.name == "sRGB"
    assert not dc.resolve("srgb").warning
    with pytest.raises(ValueError):
        dc.resolve("manual", path)
    # A worker holding the old profile is unaffected by later on-disk changes.
    assert result.active and len(result.data) > 128


@pytest.mark.parametrize("kind", ["sgray", "lab2", "xyz"])
def test_reject_non_display_color_spaces(tmp_path, kind):
    with pytest.raises(ValueError):
        dc.resolve("manual", write(tmp_path, kind))


def test_manual_invalid_file_and_type(tmp_path):
    with pytest.raises(ValueError):
        dc.resolve("manual", tmp_path / "missing.icc")
    with pytest.raises(ValueError):
        dc.resolve("manual", tmp_path / "notes.txt")
    with pytest.raises(ValueError):
        dc.resolve("other")
    path = write(tmp_path, "srgb")
    path.write_bytes(b"x" * 1024)
    with pytest.raises(ValueError, match="ICC"):
        dc.resolve("manual", path)


@pytest.mark.parametrize("alpha", [True, False])
def test_manual_rgb_transform_preserves_source_alpha_and_stride(tmp_path, alpha):
    rng = np.random.default_rng(32)
    source = rng.random((55, 113, 3), dtype=np.float32)
    transparency = rng.random(source.shape[:2], dtype=np.float32) if alpha else None
    image = rgb_image(source, transparency)
    image.setDevicePixelRatio(2.)
    original = read(image)
    assert dc.preview_image(image, dc.resolve("srgb")) is image
    profile = dc.resolve("manual", write(tmp_path, "displayp3"))
    converted = dc.preview_image(image, profile)
    assert converted.devicePixelRatio() == 2.
    actual = read(converted)
    reference = imagecodecs.cms_transform(
        np.ascontiguousarray(original[..., :3]), engine.SRGB_ICC, profile.data,
        colorspace="rgb", planar=False, outplanar=False, outcolorspace="rgb", outdtype=np.uint8,
        intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC,
        flags=imagecodecs.CMS.FLAGS.BLACKPOINTCOMPENSATION,
    )
    np.testing.assert_array_equal(actual[..., :3], reference)
    assert np.abs(actual[..., :3].astype(int) - original[..., :3]).mean() > 1.
    if alpha:
        np.testing.assert_array_equal(actual[..., 3], original[..., 3])
    np.testing.assert_array_equal(read(image), original)


def test_warning_color_pairs_and_sampling():
    pixels = np.array([[[0, 0, 0], [255, 130, 120], [255, 0, 70], [120, 70, 55], [255, 255, 255]]], np.uint8)
    alpha = np.array([[255, 255, 255, 100, 0]], np.uint8)
    stats = dc.clip_stats(pixels, alpha)
    assert stats["low"] == [25., 50., 25.]
    assert stats["high"] == [50., 0., 0.]
    assert stats["pixels"] == 4 and stats["low_any"] == 50. and stats["high_any"] == 50.
    assert dc.clip_stats(np.float32(pixels) / 255., np.float32(alpha) / 255.) == stats
    assert dc.clip_stats(pixels, 0 * alpha)["high_any"] == 0.
    image = rgb_image(np.float32(pixels)/255., np.float32(alpha)/255.)
    before = read(image)
    both = read(dc.preview_image(image, dc.Profile(), "both"))
    blue, red, mixed = both[0, :3, :3]
    assert blue[2] > blue[0] and red[0] > red[2] and min(mixed[0], mixed[2]) > mixed[1]
    np.testing.assert_array_equal(before[..., 3], both[..., 3])
    np.testing.assert_array_equal(before[:, 3:], both[:, 3:])
    np.testing.assert_array_equal(read(image), before)
    np.testing.assert_array_equal(read(dc.preview_image(image, dc.Profile(), "highlights"))[0, 0], before[0, 0])
    np.testing.assert_array_equal(read(dc.preview_image(image, dc.Profile(), "shadows"))[0, 1], before[0, 1])
    with pytest.raises(ValueError):
        dc.preview_image(image, dc.Profile(), "oops")


def test_export_unaffected_by_concurrent_monitor_views(tmp_path):
    rng = np.random.default_rng(123)
    pixels = rng.random((130, 211, 3), dtype=np.float32)
    doc = engine.Document("source.png", pixels)
    params = {"exposure": .7, "contrast": 12}
    source = engine.render(doc, params)
    img = rgb_image(source)
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    engine.export_document(doc, params, before, depth=16)
    profiles = [dc.resolve("manual", write(tmp_path, name)) for name in ("srgb", "displayp3")]
    with ThreadPoolExecutor(2) as pool:
        values = list(pool.map(lambda p: read(dc.preview_image(img, p, "both")), profiles * 2))
    np.testing.assert_array_equal(values[0], values[2])
    np.testing.assert_array_equal(values[1], values[3])
    assert not np.array_equal(values[0], values[1])
    engine.export_document(doc, params, after, depth=16)
    assert before.read_bytes() == after.read_bytes()
    np.testing.assert_array_equal(engine.render(doc, params), source)
