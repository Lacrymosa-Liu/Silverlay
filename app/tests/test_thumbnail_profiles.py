"""The unedited contact sheet and the editor must agree on color and alpha."""
from __future__ import annotations

import struct
import zlib

import imagecodecs
import numpy as np
from PIL import Image
import pytest
import tifffile

from qingying import engine


def _reference(path, edge):
    doc = engine.load_proxy(path, max(edge, 32))
    encoded = np.clip(engine.linear_to_srgb(doc.rgb), 0., 1.)
    if doc.alpha is not None:
        encoded = np.dstack((encoded, doc.alpha))
    return np.rint(encoded * 255.).astype(np.uint8)


def _fixture(mode, orientation, folder):
    y, x = np.mgrid[:73, :129]
    indexes = ((x + 2*y) % 4).astype("u1")
    indexes[:7, :44] = 0
    indexes[-12:, -30:] = 3
    colors = np.array([[255, 0, 241], [4, 255, 0], [152, 18, 240], [21, 65, 107]], "u1")
    opacity = np.array([0, 64, 129, 255], "u1")
    settings = {}
    exif = Image.Exif()
    exif[274] = orientation
    if mode == "P":
        image = Image.fromarray(indexes).convert("P")
        image.putpalette(colors.ravel().tolist())
        settings["transparency"] = opacity.tobytes()
    elif mode == "L":
        image = Image.fromarray(indexes * 70)
        settings["transparency"] = 0
    elif mode == "LA":
        image = Image.fromarray(np.dstack((indexes * 70, opacity[indexes])))
    elif mode == "RGBA":
        image = Image.fromarray(np.dstack((colors[indexes], opacity[indexes])))
    elif mode == "CMYK":
        image = Image.fromarray(colors[indexes]).convert("CMYK")
    else:
        image = Image.fromarray(colors[indexes])
        settings["transparency"] = tuple(colors[0].tolist())
    if mode != "CMYK":
        settings["icc_profile"] = imagecodecs.cms_profile("sgray" if mode in {"L", "LA"} else "displayp3")
    path = folder / ("行业印刷.jpg" if mode == "CMYK" else "透明轮廓.png")
    image.save(path, exif=exif, **settings)
    return path


@pytest.mark.parametrize("mode", ["LA", "L", "P", "RGB", "RGBA", "CMYK"])
@pytest.mark.parametrize("orientation", [1, 2, 4, 6, 7])
def test_special_modes_match_editor_at_native_and_contact_sheet_size(tmp_path, mode, orientation):
    path = _fixture(mode, orientation, tmp_path)
    for edge in (400, 48):
        meta = {}
        actual = engine.load_thumbnail(path, edge, metadata=meta)
        reference = _reference(path, edge)
        assert np.array_equal(np.asarray(actual), reference)
        assert (meta["original_width"], meta["original_height"]) == (
            (73, 129) if orientation in (6, 7) else (129, 73))
        if mode != "CMYK":
            alpha = np.asarray(actual.getchannel("A"))
            assert alpha.min() == 0 and alpha.max() == 255
            if edge == 48:
                assert ((alpha > 0) & (alpha < 255)).any()
            if edge == 400 and orientation in (1, 2, 4):
                start = {1: (0, 0), 2: (0, -1), 4: (-1, 0)}[orientation]
                end = {1: (-1, -1), 2: (-1, 0), 4: (0, -1)}[orientation]
                assert alpha[start] == 0 and alpha[end] == 255


def test_associated_gray_tiff16_rotation_and_alpha(tmp_path):
    path = tmp_path / "灰阶底片.tiff"
    alpha = np.full((52, 97), 32768, dtype=np.uint16)
    alpha[0, :21] = 0
    alpha[-4:, -12:] = 65535
    values = np.dstack((alpha // 2, alpha))
    tifffile.imwrite(path, values, photometric="minisblack", planarconfig="contig",
                     extrasamples=["assocalpha"], metadata=None,
                     iccprofile=imagecodecs.cms_profile("sgray"), extratags=[(274, "H", 1, 6, False)])
    doc = engine.load_document(path)
    assert doc.metadata["bit_depth"] == 16 and doc.metadata["embedded_icc"]
    assert doc.alpha[0, -1] == 0 and doc.alpha[-1, 0] == 1.
    assert doc.alpha[35, 35] == pytest.approx(32768 / 65535)
    np.testing.assert_allclose(engine.linear_to_srgb(doc.rgb[35, 35]), .5, atol=.001)
    for edge in (99, 43):
        assert np.array_equal(np.asarray(engine.load_thumbnail(path, edge)), _reference(path, edge))


def test_bitmap_png_with_embedded_gray_profile(tmp_path):
    path = tmp_path / "黑白扫描.png"
    pattern = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64) > 127
    Image.fromarray(pattern).save(path, icc_profile=imagecodecs.cms_profile("sgray"))
    doc = engine.load_document(path)
    assert doc.metadata["bit_depth"] == 1 and doc.metadata["embedded_icc"]
    np.testing.assert_allclose(doc.rgb[..., 1], pattern, atol=1.e-4)
    assert np.array_equal(np.asarray(engine.load_thumbnail(path, 45)), _reference(path, 45))


@pytest.mark.parametrize("suffix", ["jpg", "png", "tif"])
def test_incomplete_icc_never_falls_back_to_untagged_srgb(tmp_path, suffix):
    path = tmp_path / ("截断." + suffix)
    image = Image.new("RGB", (128, 64), (100, 155, 81))
    if suffix == "tif":
        tifffile.imwrite(path, np.asarray(image), photometric="rgb", iccprofile=engine.SRGB_ICC[:140])
    else:
        image.save(path, icc_profile=engine.SRGB_ICC)
        payload = bytearray(path.read_bytes())
        if suffix == "jpg":
            # Claim two parts while keeping the first part only. Pillow
            # represents the incomplete profile as a present None entry.
            payload[payload.index(b"ICC_PROFILE\0") + 13] = 2
        else:
            # Invalidate iCCP's compressed bytes but leave its PNG CRC valid.
            start = payload.index(b"iCCP")
            length = int.from_bytes(payload[start-4:start], "big")
            end = start + length + 4
            payload[payload.index(b"\0", start+4) + 2] = 0
            payload[end:end+4] = struct.pack(">I", zlib.crc32(payload[start:end]) & 0xffffffff)
        path.write_bytes(payload)
    for read in (engine.load_thumbnail, engine.load_document):
        with pytest.raises(ValueError, match="ICC"):
            read(path)


@pytest.mark.parametrize("mode", ["CMYK", "RGBA", "LA", "P"])
def test_wrong_profile_colorspace_cannot_enter_either_view(tmp_path, mode):
    path = _fixture(mode, 1, tmp_path)
    bad_profile = imagecodecs.cms_profile("displayp3" if mode in ("LA", "CMYK") else "sgray")
    with Image.open(path) as im:
        broken = im.copy()
    broken.save(path, icc_profile=bad_profile)
    for read in (engine.load_thumbnail, engine.load_document):
        with pytest.raises(ValueError, match="ICC"):
            read(path)


@pytest.mark.parametrize("suffix", ["jpg", "png"])
def test_untagged_opaque_fast_path_is_retained(tmp_path, suffix, monkeypatch):
    path = tmp_path / ("普通拍摄." + suffix)
    Image.new("RGB", (451, 300), (191, 174, 125)).save(path)
    assert not engine.load_document(path).metadata["embedded_icc"]
    monkeypatch.setattr(engine, "_read_raster", lambda *_: pytest.fail("unnecessary full-size decode"))
    assert engine.load_thumbnail(path, 80).size == (80, 53)


def test_palette_thumbnail_never_decodes_twice_or_rehashes(tmp_path, monkeypatch):
    path = _fixture("P", 2, tmp_path)
    with Image.open(path) as image:
        # Exercise a PNG without an eXIf header. Pillow's getexif() can
        # implicitly decode this whole image just to look for a late chunk.
        bare = image.copy()
    bare.info.pop("exif", None)
    bare.save(path)
    monkeypatch.setattr(engine, "hash_file", lambda *_: pytest.fail("thumbnail reread the entire source"))
    decodes = []
    old = Image.Image.load
    def track(image):
        if image.format == "PNG" and getattr(image, "tile", None):
            decodes.append(image)
        return old(image)
    monkeypatch.setattr(Image.Image, "load", track)
    assert engine.load_thumbnail(path, 48, metadata={}).size == (48, 27)
    assert len({id(image) for image in decodes}) == 1


def test_thumbnail_rejects_a_replaced_source_mid_decode(tmp_path, monkeypatch):
    path = _fixture("LA", 4, tmp_path)
    decode = engine._read_raster
    def replace_during_read(source):
        result = decode(source)
        Image.new("RGB", (16, 16)).save(source)
        return result
    monkeypatch.setattr(engine, "_read_raster", replace_during_read)
    with pytest.raises(ValueError, match="读取时发生变化"):
        engine.load_thumbnail(path, 48, metadata={})
