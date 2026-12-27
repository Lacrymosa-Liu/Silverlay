"""Camera metadata, high-bit-depth pixels and colour-managed file output.

Image data always crosses the render boundary as straight-alpha RGB. A catalog
thumbnail can use the camera's embedded JPEG. The development path never does.
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import io
from pathlib import Path
import struct
import zlib

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

PROFILES = ("srgb", "displayp3", "adobergb")
TIFF_EXTENSIONS = {".tiff", ".tif"}


def embedded_icc(info: dict) -> bytes | None:
    """Distinguish a missing profile from an incomplete JPEG/PNG profile.

    Pillow can return a present but empty entry when a JPEG APP2 segment
    is missing or PNG iCCP decompression fails. In that case assuming sRGB
    would silently assign a different colour space to an edited photograph.
    """
    if "icc_profile" not in info:
        return None
    data = info["icc_profile"]
    if (not isinstance(data, (bytes, bytearray, memoryview)) or len(data) < 128
            or data[36:40] != b"acsp" or not 128 <= int.from_bytes(data[:4], "big") <= len(data)):
        raise ValueError("嵌入的 ICC 配置损坏或不完整，已停止导入以避免颜色偏差")
    return bytes(data)


def _add_text(meta: dict, key: str, value) -> None:
    if isinstance(value, str):
        clean = " ".join(value.replace("\0", "").split())[:160]
        if clean:
            meta[key] = clean


def exif_metadata(image: Image.Image) -> dict:
    """Whitelist common exposure fields. Never collect serial, GPS or owner."""
    meta = {}
    try:
        exif = image.getexif()
        _add_text(meta, "camera_make", exif.get(271))
        _add_text(meta, "camera_model", exif.get(272))
        details = exif.get_ifd(0x8769) if 0x8769 in exif else {}
        _add_text(meta, "lens_model", details.get(42036) or exif.get(42036))
        stamp = details.get(36867) or exif.get(36867) or exif.get(306)
        if stamp:
            try:
                meta["captured_at"] = datetime.strptime(str(stamp)[:19], "%Y:%m:%d %H:%M:%S").isoformat()
            except ValueError:
                pass
        for tag, key in ((34855, "iso_speed"), (33434, "shutter_speed"),
                         (33437, "aperture"), (37386, "focal_length")):
            value = details.get(tag) or exif.get(tag)
            if isinstance(value, (list, tuple)) and value:
                value = value[0]
            try:
                number = float(value)
                if np.isfinite(number) and number > 0:
                    meta[key] = number
            except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                pass
    except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error, SyntaxError):
        # Incomplete camera notes should not hide a decodable photograph.
        pass
    return meta


def raw_camera_metadata(raw, rawpy, *, thumb=None) -> dict:
    """Read header fields only. In particular, never interpret JPEG as RAW data."""
    meta = {}
    try:
        if thumb is None:
            thumb = raw.extract_thumb()
        if thumb.format == rawpy.ThumbFormat.JPEG:
            with Image.open(io.BytesIO(thumb.data)) as embedded:
                meta.update(exif_metadata(embedded))
    except (AttributeError, OSError, ValueError, rawpy.LibRawError):
        pass
    try:
        _add_text(meta, "lens_model", raw.lens.model)
    except (AttributeError, TypeError, ValueError, rawpy.LibRawError):
        pass
    from .raw_balance import calibration
    try:
        meta.update(calibration(raw))
    except rawpy.LibRawError:
        pass
    other = getattr(raw, "other", None)
    if other is not None:
        for key in ("iso_speed", "shutter_speed", "aperture", "focal_length"):
            value = getattr(other, key, None)
            if value is not None and np.isfinite(value) and value > 0:
                meta[key] = float(value)
        stamp = getattr(other, "timestamp", None)
        if isinstance(stamp, datetime) and stamp.year > 1970:
            meta.setdefault("captured_at", stamp.isoformat(timespec="seconds"))
    return meta


def _decode_pixels(pixels: np.ndarray, profile: bytes | None, gray: bool,
                   associated=False, white_is_zero=False, gamma=None) -> tuple:
    """Decode gray or RGB pixels at native precision and unassociate TIFF alpha."""
    from .engine import SRGB_ICC, srgb_to_linear
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    n = 1 if gray else 3
    if pixels.ndim != 3 or pixels.shape[-1] not in (n, n + 1):
        raise ValueError("不支持此图像的通道布局")
    max_value = float(np.iinfo(pixels.dtype).max)
    color = pixels[..., :n]
    alpha = None
    if pixels.shape[-1] > n:
        alpha = np.ascontiguousarray(pixels[..., n], dtype=np.float32)
        alpha /= max_value
    if associated and alpha is not None:
        color = color.astype(np.float32)
        color /= np.maximum(alpha[..., None] * max_value, 1)
        np.clip(color, 0, 1, out=color)
        color[alpha == 0] = 0
        max_value = 1.0
    if white_is_zero:
        color = np.subtract(color.dtype.type(max_value), color)
    if profile:
        import imagecodecs
        try:
            # Explicit planar=False also handles 3-pixel high RGB images.
            encoded = imagecodecs.cms_transform(
                np.ascontiguousarray(color[..., 0] if gray else color),
                profile, SRGB_ICC, colorspace="gray" if gray else "rgb",
                planar=False, outplanar=False, outcolorspace="rgb",
                # The exact 8-bit input grid has a fast 16-bit LCMS path.
                # Use floating point for finer input grids to avoid coarse LUT
                # interpolation at the edges of Display P3 and Adobe RGB.
                outdtype=np.uint16 if color.dtype == np.uint8 else np.float32,
            )
            if encoded.dtype == np.uint16:
                encoded = encoded.astype(np.float32)
                encoded /= 65535.
        except (ValueError, TypeError, imagecodecs.CmsError, OverflowError) as error:
            raise ValueError("照片的 ICC 配置无法转换，已停止导入以避免错误颜色") from error
        np.clip(encoded, 0, 1, out=encoded)
        note = "已将嵌入 ICC 转换到 sRGB"
    else:
        encoded = np.ascontiguousarray(color, dtype=np.float32)
        if max_value != 1:
            encoded /= max_value
        if gray:
            encoded = np.repeat(encoded, 3, axis=2)
        note = "无 ICC，按 sRGB 解释"
    if not profile and gamma is not None:
        gamma = float(gamma)
        if not np.isfinite(gamma) or not .01 <= gamma <= 10:
            raise ValueError("PNG gamma 信息无效")
        rgb = np.power(encoded, 1. / gamma, out=encoded)
        note = f"无 ICC，按 PNG gamma {gamma:g} 与 sRGB 原色解释"
    else:
        rgb = srgb_to_linear(encoded)
    return rgb, alpha, note + f" · {pixels.dtype.itemsize * 8} 位"


def read_png16(path: Path, orientation: int, info: dict, metadata: dict) -> tuple:
    from .engine import _orient, _check_image_size
    import imagecodecs
    try:
        pixels = imagecodecs.png_decode(np.fromfile(path, dtype=np.uint8))
    except (ValueError, imagecodecs.PngError) as error:
        raise ValueError("无法读取 16 位 PNG") from error
    if pixels.dtype != np.uint16:
        raise ValueError("PNG 位深与文件头不一致")
    _check_image_size(pixels.shape[1], pixels.shape[0])
    pixels = _orient(pixels, orientation)
    gray = pixels.ndim == 2 or pixels.shape[-1] in (1, 2)
    gamma = None if "srgb" in info else info.get("gamma")
    result = _decode_pixels(pixels, embedded_icc(info), gray=gray, gamma=gamma)
    return *result, metadata


def read_tiff(path: Path) -> tuple:
    """Read the first full-resolution RGB / grayscale image, including alpha."""
    from .engine import _check_image_size, _orient
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        _check_image_size(page.imagewidth, page.imagelength, "TIFF")
        if (page.imagedepth != 1 or page.dtype is None or
                page.dtype.kind != "u" or page.bitspersample not in (8, 16)):
            raise ValueError("TIFF 需为 8 或 16 位整数，暂不支持浮点或三维数据")
        gray = page.photometric in (tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.MINISWHITE)
        if not gray and page.photometric != tifffile.PHOTOMETRIC.RGB:
            raise ValueError("TIFF 需为 RGB 或灰度图像")
        n = 1 if gray else 3
        if page.samplesperpixel not in (n, n + 1):
            raise ValueError("TIFF 含有不支持的附加通道，请保存为 RGB 或 RGBA")
        if page.samplesperpixel > n and tuple(page.extrasamples) not in ((1,), (2,)):
            raise ValueError("TIFF 透明通道未标明类型，请重新保存为 RGBA")
        associated = tuple(page.extrasamples) == (1,)
        tags = page.tags
        orientation = int(tags.valueof(274, 1))
        profile = embedded_icc({"icc_profile": tags.valueof(34675)}) if 34675 in tags else None
        metadata = {
            "raw": False, "source_format": "TIFF", "bit_depth": int(page.bitspersample),
            "source_mode": ("L" if gray else "RGB") + ("A" if page.samplesperpixel > n else ""),
            "embedded_icc": bool(profile),
        }
        _add_text(metadata, "camera_make", tags.valueof(271, None))
        _add_text(metadata, "camera_model", tags.valueof(272, None))
        stamp = tags.valueof(306, None)
        if stamp:
            try:
                metadata["captured_at"] = datetime.strptime(str(stamp)[:19], "%Y:%m:%d %H:%M:%S").isoformat()
            except ValueError:
                pass
        pixels = page.asarray(maxworkers=2)
        if page.planarconfig == tifffile.PLANARCONFIG.SEPARATE and pixels.ndim == 3:
            pixels = np.moveaxis(pixels, 0, -1)
        pixels = _orient(pixels, orientation)
        rgb, alpha, note = _decode_pixels(
            pixels, profile, gray, associated, page.photometric == tifffile.PHOTOMETRIC.MINISWHITE,
        )
        if tif.pages.is_multipage:
            note += " · 仅读取首页"
        return rgb, alpha, note, metadata


def _thumbnail_image(original: Image.Image, edge: int, raw_flip: int = 0) -> Image.Image:
    from .engine import _check_image_size, _SRGB_PROFILE
    _check_image_size(*original.size, "缩略图来源")
    orientation = original.getexif().get(274)
    if original.format == "JPEG":
        original.draft(None, (edge, edge))
    original.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    image = ImageOps.exif_transpose(original)
    if orientation is None and raw_flip in (3, 5, 6):
        action = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}
        image = image.transpose(action[raw_flip])
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    profile = embedded_icc(image.info)
    if profile:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            if image.mode in ("1", "LA"):
                color = image.convert("L")
            else:
                color = image if image.mode in ("RGB", "CMYK", "L") else image.convert("RGB")
            out = ImageCms.profileToProfile(color, source, _SRGB_PROFILE, outputMode="RGB")
        except Exception as error:
            raise ValueError("照片的 ICC 配置无法转换") from error
        if has_alpha:
            out.putalpha(image.convert("RGBA").getchannel("A"))
    else:
        out = image.convert("RGBA" if has_alpha else "RGB")
    out.info.clear()
    return out


def _raster_thumbnail_proxy(source: Path, edge: int):
    """Share the editor's raster decode without re-hashing an unedited file.

    The gallery needs no model inputs or exportable document. The culling
    worker verifies a saved digest separately whenever one is available.
    """
    from .engine import Document, _date_stamp, _read_raster, prepare_preview
    initial = source.stat()
    rgb, alpha, note, info = _read_raster(source)
    if not np.isfinite(rgb).all():
        raise ValueError("解码结果不是有效 RGB 图像")
    stat = source.stat()
    if ((initial.st_size, initial.st_mtime_ns, initial.st_ino) !=
            (stat.st_size, stat.st_mtime_ns, stat.st_ino)):
        raise ValueError("照片在读取时发生变化，请重新导入")
    info.update(file_size=stat.st_size, date_stamp=_date_stamp(info.get("captured_at"), stat.st_mtime),
                original_width=rgb.shape[1], original_height=rgb.shape[0],
                preview_only=True, working_space="linear sRGB float32")
    return prepare_preview(Document(str(source), rgb, alpha, note, metadata=info), max(32, edge))


def load_thumbnail(path: str | Path, max_edge: int = 320, *,
                   metadata: dict | None = None) -> Image.Image:
    """Return an sRGB catalog image. Optionally populate a camera metadata dict.

    RAW metadata comes from the same source as full development. It remains
    separate from the thumbnail pixels to keep camera notes out of saved JPEGs.
    """
    from .engine import (RAW_EXTENSIONS, SUPPORTED_EXTENSIONS, _check_image_size, _open_raw, _raw_sizes,
                         load_proxy, linear_to_srgb, ImageSizeError)
    if type(max_edge) is not int or not 1 <= max_edge <= 8192:
        raise ValueError("缩略图长边须为 1 到 8192 的整数")
    source = Path(path).expanduser().resolve(strict=True)
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("不支持此照片格式")
    if metadata is not None:
        metadata.clear()
        metadata.update(raw=suffix in RAW_EXTENSIONS, source_format=suffix[1:].upper())
    if suffix in RAW_EXTENSIONS:
        import rawpy
        try:
            with _open_raw(source, rawpy) as raw:
                sizes = _raw_sizes(raw)
                thumb = raw.extract_thumb()
                if metadata is not None:
                    width, height = sizes.iwidth or sizes.width, sizes.iheight or sizes.height
                    if getattr(sizes, "flip", 0) in (5, 6):
                        width, height = height, width
                    metadata.update(original_width=width, original_height=height)
                    metadata.update(raw_camera_metadata(raw, rawpy, thumb=thumb))
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(thumb.data)) as image:
                        return _thumbnail_image(image, max_edge, sizes.flip)
                if thumb.format == rawpy.ThumbFormat.BITMAP and thumb.data.dtype == np.uint8:
                    return _thumbnail_image(Image.fromarray(thumb.data), max_edge, sizes.flip)
        except ImageSizeError:
            raise
        except (OSError, rawpy.LibRawError, ValueError):
            # Some otherwise valid camera files have no decodable embedded JPEG.
            pass
        proxy = load_proxy(source, max(32, max_edge))
    else:
        if suffix not in TIFF_EXTENSIONS:
            with Image.open(source) as original:
                _check_image_size(*original.size, "缩略图来源")
                # Never resize CMYK ink amounts, palette indices or transparent
                # key colours. Keep the common opaque JPEG/PNG path fast.
                fast = original.format == "JPEG" and original.mode != "CMYK"
                if (original.format == "PNG" and original.mode in ("L", "RGB")
                        and "gamma" not in original.info and "transparency" not in original.info):
                    with source.open("rb") as f:
                        header = f.read(25)
                        fast = len(header) == 25 and header[24] <= 8
                if fast:
                    if metadata is not None:
                        # PNG getexif() can decode the entire image. Only ask
                        # for it when this same decoder will make the preview.
                        metadata.update(exif_metadata(original))
                    return _thumbnail_image(original, max_edge)
        proxy = _raster_thumbnail_proxy(source, max_edge)
    if metadata is not None:
        metadata.update(proxy.metadata)
    encoded = np.clip(linear_to_srgb(proxy.rgb), 0., 1.)
    if proxy.alpha is not None:
        encoded = np.dstack((encoded, proxy.alpha))
    image = Image.fromarray(np.rint(encoded * 255).astype(np.uint8))
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return image


@lru_cache(maxsize=3)
def output_icc(profile: str) -> bytes:
    if profile == "srgb":
        from .engine import SRGB_ICC
        return SRGB_ICC
    if profile not in PROFILES:
        raise ValueError("导出色彩配置需为 srgb、displayp3 或 adobergb")
    import imagecodecs
    return imagecodecs.cms_profile(profile)


def resize_export(rgb: np.ndarray, alpha: np.ndarray | None, edge: int | None, flatten: bool):
    """Downsample in linear light, filtering transparency in premultiplied form."""
    from .engine import srgb_to_linear, linear_to_srgb
    h, w = rgb.shape[:2]
    resize = edge is not None and edge < max(h, w)
    if not resize and not (alpha is not None and flatten):
        return rgb, alpha
    linear = srgb_to_linear(rgb)
    if alpha is not None:
        linear *= alpha[..., None]
    if resize:
        ratio = edge / max(h, w)
        size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        linear = cv2.resize(linear, size, interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    if alpha is not None:
        if flatten:
            linear += 1. - alpha[..., None]
            alpha = None
        else:
            linear /= np.maximum(alpha[..., None], 1e-8)
    return linear_to_srgb(linear), alpha


def _quantize(rgb, alpha, depth, profile, checkpoint):
    from .engine import SRGB_ICC
    dtype = np.uint16 if depth == 16 else np.uint8
    maximum = np.iinfo(dtype).max
    pixels = np.empty((*rgb.shape[:2], 3 if alpha is None else 4), dtype=dtype)
    icc = output_icc(profile)
    rows_per_strip = max(1, 1_048_576 // rgb.shape[1])
    for row in range(0, rgb.shape[0], rows_per_strip):
        checkpoint()
        strip = slice(row, row + rows_per_strip)
        if profile == "srgb":
            pixels[strip, :, :3] = np.rint(np.clip(rgb[strip], 0, 1) * maximum)
        else:
            import imagecodecs
            pixels[strip, :, :3] = imagecodecs.cms_transform(
                np.ascontiguousarray(rgb[strip]), SRGB_ICC, icc, colorspace="rgb", planar=False,
                outcolorspace="rgb", outplanar=False, outdtype=dtype,
                intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC,
            )
        if alpha is not None:
            pixels[strip, :, 3] = np.rint(np.clip(alpha[strip], 0, 1) * maximum)
    return pixels, icc


def _write_png16(stream, pixels, icc):
    """Add iCCP directly after IHDR; libpng encoder keeps all 16 bits."""
    import imagecodecs
    png = imagecodecs.png_encode(pixels, level=4)
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR" or png[24] != 16:
        raise ValueError("16 位 PNG 编码失败")
    payload = b"Silverlay ICC\x00\x00" + zlib.compress(icc)
    stream.write(png[:33])
    stream.write(struct.pack(">I", len(payload)) + b"iCCP" + payload)
    stream.write(struct.pack(">I", zlib.crc32(b"iCCP" + payload)))
    stream.write(memoryview(png)[33:])


def encode(stream, suffix: str, rgb, alpha, depth: int, quality: int, profile: str, checkpoint) -> None:
    """Encode straight sRGB to a tagged RGB file without copying source metadata."""
    pixels, icc = _quantize(rgb, alpha, depth, profile, checkpoint)
    checkpoint()
    if suffix in TIFF_EXTENSIONS:
        import tifffile
        tifffile.imwrite(
            stream, pixels, photometric="rgb", planarconfig="contig", iccprofile=icc,
            compression="deflate", compressionargs={"level": 2}, predictor=True,
            extrasamples=["unassalpha"] if alpha is not None else None,
            metadata=None, software="Silverlay", maxworkers=2,
        )
    elif suffix == ".png" and depth == 16:
        _write_png16(stream, pixels, icc)
    else:
        image = Image.fromarray(pixels)
        if suffix == ".png":
            image.save(stream, format="PNG", icc_profile=icc, compress_level=6)
        else:
            # Optimized Huffman output needs one large buffer. Pillow can
            # underestimate it on grainy high-quality 4:4:4 images. Stream
            # standard Huffman tables instead, with identical DCT quality.
            image.save(stream, format="JPEG", icc_profile=icc, quality=quality, subsampling=0, optimize=False)
