"""Local non-destructive photo renderer.

Working pixels are float32 linear-light sRGB. The initial LibRaw conversion is
16-bit integer, not an unbounded floating-point RAW development engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from .recipe import (HSL_NAMES, GEOMETRY_PARAMS, PORTRAIT_SKIN_PARAMS, SKIN_TONE_PARAMS, BACKGROUND_PARAMS,
                     PORTRAIT_FACE_PARAMS, validate_params, validate_portrait_state)

from .photo_io import (TIFF_EXTENSIONS, PROFILES, embedded_icc, exif_metadata, load_thumbnail,
                       raw_camera_metadata, read_png16, read_tiff)


RAW_EXTENSIONS = {".raf", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".dng", ".orf", ".rw2", ".pef", ".srw"}
RASTER_EXTENSIONS = {".jpg", ".jpeg", ".png"} | TIFF_EXTENSIONS
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | RASTER_EXTENSIONS
# Bound source allocations before raster decoding or RAW unpack/demosaicing.
# Full-resolution float processing holds several arrays; this is an input cap,
# not a promise that every combination of effects fits every machine's memory.
MAX_IMAGE_PIXELS = 60_000_000
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_ICC = _SRGB_PROFILE.tobytes()


class ImageSizeError(ValueError):
    """Source dimensions exceed this desktop prototype's processing limit."""


class RenderCancelled(RuntimeError):
    """A superseded preview stopped at a safe stage boundary."""


class RenderCache:
    """Worker-owned colour-prefix cache for immutable document source pixels.

    Bound storage by bytes and three resolutions, replacing each resolution's
    previous parameters. Full-size frames above the budget are never retained.
    Clear on document replacement; this cache is not shared across workers.
    """
    def __init__(self, max_bytes=96*1024*1024):
        self.max_bytes=max(0,int(max_bytes));self.entries=OrderedDict()
        self.hits=0;self.misses=0

    @property
    def nbytes(self):return sum(entry[3].nbytes for entry in self.entries.values())

    def clear(self):self.entries.clear()

    @staticmethod
    def key(params):
        names=("exposure","temperature","tint","highlights","shadows","whites","blacks",
               "contrast","curve","saturation","vibrance","hsl",
               "denoise_luma","denoise_chroma","highlight_rolloff","clarity","dehaze",
               "lens_vignette","lens_tca","raw_kelvin")
        values={key:params[key] for key in names}
        values.update({key:value for key,value in params.items() if key.startswith("film_")})
        return json.dumps(values,sort_keys=True,separators=(",",":"))

    def get(self,doc,key):
        entry=self.entries.get(id(doc))
        if entry is not None and entry[0] is doc and entry[1] is doc.rgb and entry[2]==key and entry[4] is doc.alpha:
            self.hits+=1;self.entries.move_to_end(id(doc));return entry[3].copy()
        self.misses+=1;return None

    def put(self,doc,key,rgb):
        self.entries.pop(id(doc),None)
        if rgb.nbytes>self.max_bytes:return
        while self.entries and (self.nbytes+rgb.nbytes>self.max_bytes or len(self.entries)>=3):
            self.entries.popitem(last=False)
        cached=rgb.copy();cached.flags.writeable=False
        self.entries[id(doc)]=(doc,doc.rgb,key,cached,doc.alpha)


def _check_image_size(width: int, height: int, label: str = "照片") -> None:
    if width <= 0 or height <= 0:
        raise ImageSizeError(f"{label}尺寸信息无效：{width} × {height}")
    if int(width) * int(height) > MAX_IMAGE_PIXELS:
        raise ImageSizeError(f"{label}尺寸 {width} × {height} 超过本版 {MAX_IMAGE_PIXELS:,} 像素上限，已停止导入。请先使用较小尺寸的副本。")


@dataclass
class Document:
    path: str
    rgb: np.ndarray
    alpha: np.ndarray | None = None
    icc_note: str = ""
    source_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])


def hash_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float32)
    # One owned float buffer instead of evaluating both full-image branches.
    # Keep the same float32 operation order as the reference transfer function.
    output = np.empty_like(rgb, dtype=np.float32, order="C")
    np.add(rgb, 0.055, out=output)
    np.divide(output, 1.055, out=output)
    np.maximum(output, 0, out=output)
    np.power(output, 2.4, out=output)
    np.divide(rgb, 12.92, out=output, where=rgb <= 0.04045)
    return output


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float32)
    output = np.empty_like(rgb, dtype=np.float32, order="C")
    np.maximum(rgb, 0, out=output)
    np.power(output, 1.0 / 2.4, out=output)
    np.multiply(output, 1.055, out=output)
    np.subtract(output, 0.055, out=output)
    np.multiply(rgb, 12.92, out=output, where=rgb <= 0.0031308)
    return output


def _orient(array: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return np.fliplr(array)
    if orientation == 3:
        return np.rot90(array, 2)
    if orientation == 4:
        return np.flipud(array)
    if orientation == 5:
        return np.swapaxes(array, 0, 1)
    if orientation == 6:
        return np.rot90(array, -1)
    if orientation == 7:
        return np.flip(np.swapaxes(array, 0, 1), axis=(0, 1))
    if orientation == 8:
        return np.rot90(array, 1)
    return array


def _read_raster(path: Path) -> tuple[np.ndarray, np.ndarray | None, str, dict]:
    if path.suffix.lower() in TIFF_EXTENSIONS:
        return read_tiff(path)
    with Image.open(path) as original:
        if original.format not in {"JPEG", "PNG"}:
            raise ValueError("仅接受 JPEG、PNG、TIFF 和支持的 RAW 照片")
        _check_image_size(*original.size)
        original.load()
        info = dict(original.info)
        orientation = int(original.getexif().get(274, 1))
        source_format = original.format
        bit_depth = 8
        if source_format == "PNG":
            with path.open("rb") as stream:
                header = stream.read(26)
            bit_depth = int(header[24]) if len(header) >= 25 else 8
        profile = embedded_icc(info)
        metadata = {"raw": False, "source_format": source_format, "bit_depth": bit_depth,
                    "source_mode": original.mode, "embedded_icc": bool(profile)}
        metadata.update(exif_metadata(original))
        if bit_depth == 16:
            return read_png16(path, orientation, info, metadata)
        else:
            oriented = ImageOps.exif_transpose(original)
            if oriented.mode in ("P", "PA") and "transparency" in info:
                # Resolve palette tRNS entries before separating colour from alpha.
                oriented = oriented.convert("RGBA")
            alpha = None
            if "A" in oriented.getbands() or "transparency" in info:
                alpha = np.asarray(oriented.convert("RGBA").getchannel("A"), dtype=np.float32) / 255.0
            if profile:
                # Keep the result of profile conversion above 8-bit precision.
                # Alpha is never a colour channel and must bypass LittleCMS.
                if oriented.mode not in ("CMYK", "LAB"):
                    from .photo_io import _decode_pixels
                    gray = oriented.mode in ("1", "L", "LA")
                    color = oriented.convert("L" if gray else "RGB")
                    rgb, _, note = _decode_pixels(np.asarray(color), profile, gray)
                    return rgb, alpha, note, metadata
                try:
                    input_profile = ImageCms.ImageCmsProfile(io.BytesIO(profile))
                    input_image = oriented if oriented.mode in ("RGB", "CMYK", "L", "LAB") else oriented.convert("RGB")
                    converted = ImageCms.profileToProfile(input_image, input_profile, _SRGB_PROFILE, outputMode="RGB")
                except Exception as error:
                    raise ValueError("照片的 ICC 配置无法转换；为避免错误颜色，本次导入已停止") from error
                note = "已将嵌入 ICC 转换到 sRGB"
            else:
                converted = oriented.convert("RGB")
                note = "无 ICC：按 sRGB 解释"
                if oriented.mode == "CMYK":
                    note = "无 ICC 的 CMYK JPEG：使用通用 RGB 转换，色彩精度有限"
            encoded = np.asarray(converted, dtype=np.float32) / 255.0
        if not profile and source_format == "PNG" and "srgb" not in info and "gamma" in info:
            gamma = float(info["gamma"])
            if not np.isfinite(gamma) or not 0.01 <= gamma <= 10:
                raise ValueError("PNG gamma 信息无效")
            rgb = np.power(np.clip(encoded, 0, 1), 1.0 / gamma).astype(np.float32)
            note = f"无 ICC：按 PNG gamma {gamma:g} 与 sRGB 原色解释"
        else:
            rgb = srgb_to_linear(encoded)
        return np.ascontiguousarray(rgb), alpha, note, metadata


def _open_raw(path: Path, rawpy):
    try:
        return rawpy.imread(str(path))
    except (OSError, UnicodeError, rawpy.LibRawIOError):
        # A build without wide-character open_file still accepts a file object.
        if os.name != "nt" or str(path).isascii():
            raise
        with path.open("rb") as stream:
            return rawpy.imread(stream)


def _raw_sizes(raw):
    sizes = raw.sizes
    _check_image_size(sizes.raw_width, sizes.raw_height, "RAW 传感器")
    _check_image_size(sizes.width, sizes.height, "RAW 有效图像")
    if sizes.iwidth > 0 and sizes.iheight > 0:
        _check_image_size(sizes.iwidth, sizes.iheight, "RAW 输出")
    return sizes


def _check_raw_scanlines(pixels):
    """Stop a broken guided OpenMP loop from publishing a striped RAW.

    Affected decoders leave most scans exactly zero. The isolated surviving
    bands start at geometrically decreasing intervals. Require both signatures
    so a black frame, sparse stars, or a letterboxed image stays valid.
    """
    if min(pixels.shape[:2]) < 128:
        return
    for plane in (pixels, pixels.swapaxes(0, 1)):
        active = plane[:, ::11].max(axis=(1, 2)) != 0
        if np.count_nonzero(active) > len(active) * .30:
            continue
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        if len(starts) < 7 or starts[0] > 8:
            continue
        gaps = np.diff(starts[:7])
        ratio = gaps[1:] / gaps[:-1]
        if .3 < np.median(ratio) < .97 and np.ptp(ratio) < .12:
            raise ValueError("RAW 显影出现异常空行，已阻止使用损坏画面。"
                             "请运行 Diagnose.cmd 检查 OpenMP，并使用 Silverlay.exe 重新打开。")


def _xtrans_preview(pixels, edge):
    """Reduce a 6x6 CFA preview in linear light, keeping luma detail.

    Use area reduction on uint16 before allocating the editing buffers.
    A weak chroma-only blur suppresses remaining red/blue lattice fringes.
    This routine is never used for original-size inspection or delivery.
    """
    height,width = pixels.shape[:2]
    ratio = min(1., edge/max(width,height))
    size = (max(1,round(width*ratio)),max(1,round(height*ratio)))
    reduced = cv2.resize(pixels,size,interpolation=cv2.INTER_AREA)
    rgb = reduced.astype(np.float32)
    rgb /= 65535.
    if ratio >= .13:
        luma = (rgb @ _LUMA)[...,None]
        rgb -= luma
        sigma = min(.5, .25 + ratio)
        cv2.GaussianBlur(rgb,(5,5),sigma,dst=rgb)
        rgb += luma
        np.clip(rgb,0.,1.,out=rgb)
    return rgb


def _read_raw(path: Path, *, proxy_edge: int | None = None, raw_kelvin: int = 0) -> tuple[np.ndarray, None, str, dict]:
    try:
        import rawpy
    except ImportError as error:
        raise ValueError("尚未安装 RAW 解码组件 rawpy") from error
    from .raw_balance import settings, CalibrationError, dng_calibration
    try:
        with _open_raw(path, rawpy) as raw:
            # rawpy 0.28 reads dimensions before unpack/demosaic. Remember them
            # now because half-size development changes raw.sizes in-place.
            sizes = _raw_sizes(raw)
            width = sizes.iwidth or sizes.width
            height = sizes.iheight or sizes.height
            if getattr(sizes, "flip", 0) in (5, 6):
                width, height = height, width
            proxy = proxy_edge is not None and 2 * proxy_edge <= max(width, height)
            # LibRaw 0.22.2 half_size can introduce unstable colour grids on
            # 6x6 X-Trans files. Full-sensor linear interpolation followed by
            # area reduction costs less than full X-Trans development.
            xtrans = bool(proxy and path.suffix.lower() == ".raf"
                          and np.shape(getattr(raw,"raw_pattern",None)) == (6,6))
            half = proxy and not xtrans
            metadata: dict[str, Any] = {
                "raw": True, "source_format": path.suffix[1:].upper(),
                "bit_depth": 16, "raw_engine": ".".join(map(str, rawpy.libraw_version)),
                "raw_output": "16-bit linear sRGB", "embedded_icc": False,
                "orientation_flip": getattr(sizes, "flip", 0),
            }
            metadata.update(raw_camera_metadata(raw, rawpy))
            if path.suffix.lower() == ".dng" and "raw_wb_matrix" not in metadata:
                metadata.update(dng_calibration(path, raw))
            options = settings(metadata, raw_kelvin)
            if xtrans:
                metadata.update(original_width=width, original_height=height, raw_proxy_method="xtrans_linear")
                options["demosaic_algorithm"] = rawpy.DemosaicAlgorithm.LINEAR
            elif half:
                metadata.update(original_width=width, original_height=height, raw_half_size=True)
            pixels = raw.postprocess(output_bps=16, gamma=(1, 1), half_size=half,
                                     no_auto_bright=True, output_color=rawpy.ColorSpace.sRGB, **options)
    except (ImageSizeError, CalibrationError):
        raise
    except Exception as error:
        raise ValueError(f"RAW 显影失败：此相机或压缩方式可能不受当前引擎支持，或文件已损坏。{error}") from error
    _check_image_size(pixels.shape[1], pixels.shape[0], "RAW 显影结果")
    if pixels.dtype != np.uint16:
        raise ValueError("RAW 显影未返回 16 位数据")
    _check_raw_scanlines(pixels)
    if xtrans:
        return _xtrans_preview(pixels,proxy_edge), None, "LibRaw · X-Trans 线性预览 · 16 位线性 sRGB", metadata
    rgb = np.ascontiguousarray(pixels, dtype=np.float32)
    rgb /= 65535.0
    label = "半尺寸预览" if half else "原尺寸"
    return rgb, None, f"LibRaw · {label} · 16 位线性 sRGB", metadata


def _date_stamp(captured_at: str | None, mtime: float) -> str:
    """Prefer exposure time over file-copy time for the optional film stamp."""
    import datetime
    when = datetime.datetime.fromisoformat(captured_at) if captured_at else datetime.datetime.fromtimestamp(mtime)
    return f"'{when:%y} {when.month} {when.day}"


def _load_document(path: str | Path, *, proxy_edge: int | None, raw_kelvin: int = 0) -> Document:
    source = Path(path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("请选择照片文件")
    suffix = source.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"此版本不支持 {suffix or '无扩展名'} 文件")
    initial = source.stat()
    if suffix in RAW_EXTENSIONS:
        if raw_kelvin:
            rgb, alpha, note, metadata = _read_raw(source, proxy_edge=proxy_edge, raw_kelvin=raw_kelvin)
            metadata["raw_decoded_kelvin"] = raw_kelvin
        else:
            rgb, alpha, note, metadata = _read_raw(source, proxy_edge=proxy_edge)
    else:
        try:
            rgb, alpha, note, metadata = _read_raster(source)
        except Image.DecompressionBombError as error:
            raise ImageSizeError(f"照片尺寸超过本版 {MAX_IMAGE_PIXELS:,} 像素上限，已停止导入。请先使用较小尺寸的副本。") from error
        except (UnidentifiedImageError, OSError, IndexError) as error:
            raise ValueError(f"无法读取照片：{error}") from error
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0 or not np.isfinite(rgb).all():
        raise ValueError("解码结果不是有效 RGB 图像")
    digest = hash_file(source)
    final = source.stat()
    if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
        raise ValueError("照片在读取时发生变化，请重新导入")
    metadata.setdefault("original_width", int(rgb.shape[1]))
    metadata.setdefault("original_height", int(rgb.shape[0]))
    metadata.update({"file_size": final.st_size, "working_space": "linear sRGB float32",
                     "date_stamp": _date_stamp(metadata.get("captured_at"), final.st_mtime)})
    rgb.flags.writeable = False
    if alpha is not None:
        alpha = np.ascontiguousarray(alpha, dtype=np.float32)
        alpha.flags.writeable = False
    doc = Document(str(source), rgb, alpha, note, digest, metadata)
    if proxy_edge is not None:
        metadata["preview_only"] = True
        proxy = prepare_preview(doc, proxy_edge)
        # The desktop keeps the full raster alive but an import worker must
        # release it. Compute its small detection image before that happens.
        # Two area resizes in succession can move an eyelid by several pixels.
        if proxy_edge==1800 and suffix not in RAW_EXTENSIONS and proxy is not doc:
            from .model_runtime import analysis_image
            # Keep just three bounded model inputs. Even the largest raster
            # need not stay alive for a multi-photo batch.
            proxy._model_inputs={edge:analysis_image(doc,edge) for edge in (1280,960,896)}
        return proxy
    return doc


def load_document(path: str | Path) -> Document:
    """Decode full pixels for 100% inspection and final export."""
    return _load_document(path, proxy_edge=None)


def load_proxy(path: str | Path, max_edge: int = 1800) -> Document:
    """Non-exportable analysis proxy, developed from sensor data for RAW."""
    if type(max_edge) is not int or max_edge < 32:
        raise ValueError("预览长边至少为 32 像素")
    return _load_document(path, proxy_edge=max_edge)


def prepare_preview(doc: Document, max_edge: int = 1800) -> Document:
    if not isinstance(max_edge, int) or max_edge < 32:
        raise ValueError("预览长边至少为 32 像素")
    ratio = min(1.0, max_edge / max(doc.width, doc.height))
    if ratio == 1:
        return doc
    size = (max(1, round(doc.width * ratio)), max(1, round(doc.height * ratio)))
    alpha = None
    if doc.alpha is None:
        rgb = cv2.resize(doc.rgb, size, interpolation=cv2.INTER_AREA)
    else:
        alpha = cv2.resize(doc.alpha, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(doc.rgb * doc.alpha[..., None], size, interpolation=cv2.INTER_AREA)
        rgb /= np.maximum(alpha[..., None], 1e-8)
        alpha.flags.writeable = False
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    rgb.flags.writeable = False
    from weakref import ref
    preview = Document(doc.path, rgb, alpha, doc.icc_note, doc.source_hash, dict(doc.metadata))
    # Use the same unedited reference for pose analysis at every zoom level,
    # without retaining the full decode after a photo switch.
    parent = getattr(doc, "_analysis_source", None)
    preview._analysis_source = parent if parent is not None and parent() is not None else ref(doc)
    return preview


def _hsl(rgb: np.ndarray, params: dict) -> np.ndarray:
    hls = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HLS)
    hue, light, saturation = hls[..., 0], hls[..., 1], hls[..., 2]
    hue_delta = np.zeros_like(hue)
    sat_delta = np.zeros_like(hue)
    light_delta = np.zeros_like(hue)
    weights = np.zeros_like(hue)
    centers = (0, 30, 60, 120, 180, 240, 280, 320)
    widths = (35, 30, 50, 65, 65, 55, 40, 40)
    for name, center, width in zip(HSL_NAMES, centers, widths):
        distance = np.abs((hue - center + 180) % 360 - 180)
        weight = np.maximum(0, 1 - distance / width)
        weight = weight * weight * (3 - 2 * weight)
        change = params["hsl"][name]
        weights += weight
        hue_delta += weight * (change["h"] * 0.3)
        sat_delta += weight * (change["s"] / 100.0)
        light_delta += weight * (change["l"] * 0.0025)
    weights = np.maximum(weights, 1e-5)
    hls[..., 0] = (hue + hue_delta / weights) % 360
    # Saturation suppresses changes on neutral pixels, preventing tinted grays.
    hls[..., 1] = np.clip(light + light_delta / weights * saturation, 0, 1)
    hls[..., 2] = np.clip(saturation * (1 + sat_delta / weights), 0, 1)
    return cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)


def _tone_strip(rgb, p):
    """Bound memory for per-pixel tone, curve and saturation adjustments."""
    if any(p[k] for k in ("highlights", "shadows", "whites", "blacks")):
        luminance = np.clip(rgb @ _LUMA, 0, 1)
        delta = (p["highlights"] * .0022 * luminance ** 3
                 + p["shadows"] * .004 * np.sqrt(luminance) * (1 - luminance) ** 2
                 + p["whites"] * .0025 * luminance ** 5
                 + p["blacks"] * .0015 * (1 - luminance) ** 5)
        rgb += delta[..., None]
    if p["contrast"]:
        rgb = (rgb - .5) * (1 + p["contrast"] / 100.0) + .5
    np.clip(rgb, 0, 1, out=rgb)
    if p["curve"] != [[0.0, 0.0], [1.0, 1.0]]:
        points = np.asarray(p["curve"], dtype=np.float32)
        rgb = np.interp(rgb, points[:, 0], points[:, 1]).astype(np.float32)
    if p["saturation"] or p["vibrance"]:
        luminance = rgb @ _LUMA
        chroma = np.maximum(rgb[...,0],rgb[...,1])
        np.maximum(chroma,rgb[...,2],out=chroma)
        low = np.minimum(rgb[...,0],rgb[...,1])
        np.minimum(low,rgb[...,2],out=low)
        np.subtract(chroma,low,out=chroma)
        sat = (1 + p["saturation"] / 100.0) * (1 + p["vibrance"] / 100.0 * (1 - chroma) ** 2)
        for channel in range(3):
            plane=rgb[...,channel]
            np.subtract(plane,luminance,out=plane)
            np.multiply(plane,sat,out=plane)
            np.add(plane,luminance,out=plane)
        np.clip(rgb, 0, 1, out=rgb)
    return rgb


def _render_color(doc: Document, p: dict, checkpoint) -> np.ndarray:
    from . import gpu, detail
    check = checkpoint if checkpoint is not None else lambda: None
    from .raw_balance import develop
    rgb = develop(doc, p["raw_kelvin"], check)
    # Align channels before denoising. Shifting them afterwards would turn
    # shared fine luminance noise back into coloured speckles.
    if p["lens_vignette"] or p["lens_tca"]:
        from .optics import correct_linear
        rgb = correct_linear(doc, rgb, p, check)
        check()
    if p["denoise_luma"] or p["denoise_chroma"]:
        scale = doc.width / max(1, int(doc.metadata.get("original_width", doc.width)))
        rgb = detail.denoise_linear(rgb, doc.alpha, p["denoise_luma"], p["denoise_chroma"], check, scale)
        check()
    film = p["film_enabled"] and p["film_amount"] > 0
    accelerated = False
    if gpu.enabled() and not film and not p["highlight_rolloff"] and rgb.size >= 65536 * 3:
        try:
            rgb = gpu.color(rgb, p)
            accelerated = True
        except Exception as error:
            gpu.failed(error)
        check()
    if not accelerated and not film:
        from . import pixels
        fused=pixels.color(rgb,p,check)
        if fused is not None:
            rgb=fused
            accelerated=True
        del fused
    if not accelerated:
        # Linear-light operations need owned storage only when enabled.
        if rgb is doc.rgb and any(p[k] for k in ("exposure", "temperature", "tint", "highlight_rolloff")):
            rgb = np.array(rgb, dtype=np.float32, copy=True, order="C")
        if p["exposure"]:
            rgb *= 2.0 ** p["exposure"]
        if p["temperature"] or p["tint"]:
            temp, tint = p["temperature"] / 100.0, p["tint"] / 100.0
            gains = np.exp(np.array([temp * .30 + tint * .10, -tint * .20, -temp * .30 + tint * .10], dtype=np.float32))
            gains /= float(gains @ _LUMA)
            rgb *= gains
        if p["highlight_rolloff"]:
            detail.highlight_shoulder(rgb, p["highlight_rolloff"], check)
        if film:
            try:
                from .film import apply_film
            except ImportError as error:
                raise ValueError("胶片显影模块尚未安装完整") from error
            rgb = apply_film(rgb, p, checkpoint=check) if checkpoint is not None else apply_film(rgb, p)
            if not rgb.flags.writeable or np.shares_memory(rgb, doc.rgb):
                rgb = rgb.copy()
        else:
            rgb = linear_to_srgb(rgb)
    check()
    has_hsl = any(v for group in p["hsl"].values() for v in group.values())
    if has_hsl or not accelerated:
        # Do not allocate multiple full-frame HSL / float64 curve arrays.
        rows = max(1, 750_000 // rgb.shape[1])
        for row in range(0, len(rgb), rows):
            block = rgb[row:row + rows]
            processed = block if accelerated else _tone_strip(block, p)
            if has_hsl:
                processed = _hsl(processed, p)
            if processed is not block:
                block[:] = processed
            check()
    if p["clarity"] or p["dehaze"]:
        detail.local_contrast(rgb, p["clarity"], p["dehaze"], check)
    check()
    return rgb


def render_with_alpha(doc: Document, params: dict, portrait_mask: np.ndarray | None = None,
                      portrait_state: dict | None = None, *,
                      cancel_check: Callable[[], bool] | None = None,
                      cache: RenderCache | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Render display sRGB and matching alpha, including reversible geometry."""
    def checkpoint() -> None:
        if cancel_check is not None and cancel_check():
            raise RenderCancelled("预览已被新的编辑替代")

    checkpoint()
    from .styles import resolve_style_params
    p = resolve_style_params(validate_params(params))
    state = validate_portrait_state(portrait_state)
    face = state["face"]
    if p["hairline_shift"] and state["hairline"] is None:
        raise ValueError("请先沿真实发际线描出定位线，再调整高低")
    if p["portrait_style"] != "none" and p["portrait_style_amount"] > 0 and face is None:
        raise ValueError("一键美颜需要先识别并选择人脸；当前照片尚无可用人脸")
    from .portrait_pipeline import validate_selection
    validate_selection(p, state, portrait_mask)
    mask = None
    if portrait_mask is not None:
        mask = np.asarray(portrait_mask, dtype=np.float32)
        if mask.shape != doc.rgb.shape[:2] or not np.isfinite(mask).all():
            raise ValueError("皮肤蒙版尺寸或数值无效")
        mask = np.clip(mask, 0, 1)
    checkpoint()
    resolution_scale = doc.width / max(1, int(doc.metadata.get("original_width", doc.width)))
    # The preview key must describe exactly the LUT consumed by _render_local,
    # even when the photographer updates a pack during an in-flight render.
    lut = None
    if p["lut_path"] and p["lut_amount"] > 0:
        from .lut_source import for_render
        lut = for_render(p, cancel=cancel_check)
    keys = None
    if hasattr(cache, "signature"):
        keys = (cache.signature(doc,p,state,mask,lut_digest=lut.digest) if lut is not None
                else cache.signature(doc,p,state,mask))
    if keys:
        result=cache.restore(doc,keys,"finished")
        if result is not None:
            checkpoint()
            return result
    late=cache.restore(doc,keys,"local") if keys else None
    if late is not None:
        rgb,_=late
    else:
        mid=cache.restore(doc,keys,"portrait") if keys else None
        if mid is not None:
            rgb,grade_w=mid
        else:
            scene=cache.restore(doc,keys,"scene") if keys else None
            if scene is not None:
                rgb,grade_w=scene
            else:
                rgb,grade_w=_render_scene(doc,p,state,mask,resolution_scale,cache,checkpoint,cancel_check)
                if keys:
                    cache.store_stage(doc,keys,"scene",rgb,grade_w)
            from .portrait_pipeline import apply_portrait
            rgb=apply_portrait(doc,rgb,p,state,mask,checkpoint)
            checkpoint()
            if keys:
                cache.store_stage(doc,keys,"portrait",rgb,grade_w)
        checkpoint()
        rgb=_render_local(doc,p,state,rgb,grade_w,resolution_scale,checkpoint,lut)
        if keys:
            cache.store_stage(doc,keys,"local",rgb)
    checkpoint()
    from . import hair_pipeline
    rgb,alpha=hair_pipeline.warp(doc,rgb,doc.alpha,p,state,checkpoint)
    if p["hairline_shift"]:
        from .hair_geometry import apply_hairline
        rgb, alpha = apply_hairline(rgb, state["hairline"], p["hairline_shift"], alpha)
    checkpoint()
    from .geometry import apply_geometry, geometry_extras, has_geometry
    if has_geometry(p, state):
        rgb, alpha = apply_geometry(rgb, face, p, state["liquify"], alpha,
                                    **geometry_extras(doc, p, state))
    checkpoint()
    if p["lens_distortion"]:
        from .optics import warp
        rgb, alpha = warp(doc, rgb, alpha, p, checkpoint)
        checkpoint()
    if state.get("frame"):
        from .framing import apply as apply_frame
        rgb,alpha = apply_frame(rgb,alpha,state["frame"])
    if p["film_border"] != "none" or p["film_date"] or p["film_leak"]:
        from .film_extras import finish
        rgb = finish(rgb, p, str(doc.metadata.get("date_stamp", "")))
    if not np.isfinite(rgb).all():
        raise ValueError("渲染结果含非有限值")
    if alpha is not None:
        if alpha.shape != rgb.shape[:2] or not np.isfinite(alpha).all():
            raise ValueError("渲染透明通道尺寸或数值无效")
        if alpha is not doc.alpha:
            alpha = np.ascontiguousarray(np.clip(alpha, 0, 1), dtype=np.float32)
    np.clip(rgb, 0, 1, out=rgb)
    rgb=np.ascontiguousarray(rgb,dtype=np.float32)
    checkpoint()
    if keys:
        cache.store_stage(doc,keys,"finished",rgb,alpha)
    return rgb,alpha


def _render_scene(doc,p,state,mask,resolution_scale,cache,checkpoint,cancel_check):
    from .portrait_pipeline import grade_skin
    prefix_key=cache.key(p) if cache is not None else None
    rgb=cache.get(doc,prefix_key) if cache is not None else None
    if rgb is None:
        rgb = _render_color(doc, p, checkpoint if cancel_check is not None else None)
        checkpoint()
        if cache is not None:cache.put(doc,prefix_key,rgb)
    checkpoint()
    # Per-channel curves and wheels are upstream of region blending, so
    # protecting skin also attenuates these corrections.
    from .grading import apply as apply_grade
    rgb = apply_grade(rgb,p)
    # Region-aware grading: the colour grade (incl. film) can be limited to the
    # background or the subject, and/or kept off skin. The ungraded base is the
    # source with the same lens corrections, independent of semantic masks.
    grade_w = None
    region_person = None
    if p["grade_scope"] != "all" or p["skin_protect"] or any(p[k] for k in BACKGROUND_PARAMS):
        from .regions import document_regions, grade_weight, blend, apply_background
        region_person, region_skin = document_regions(doc,need_skin=bool(p["skin_protect"]))
        if p["grade_scope"] != "all" or p["skin_protect"]:
            coverage = grade_skin(rgb.shape[:2], p, state, mask)
            grade_w = grade_weight(p["grade_scope"], p["skin_protect"], region_person, region_skin, coverage)
            del coverage
            from .raw_balance import develop
            base = develop(doc, p["raw_kelvin"], checkpoint)
            if p["lens_vignette"] or p["lens_tca"]:
                from .optics import correct_linear
                base = correct_linear(doc, base, p, checkpoint)
                np.clip(base, 0., 1., out=base)
            rgb = blend(base, rgb, grade_w, linear_base=True)
            del base
        rgb = apply_background(rgb, region_person, p, checkpoint)
        del region_person,region_skin
        checkpoint()
    if p["texture"]:
        from . import gpu
        accelerated=None
        if gpu.enabled() and rgb.size >= 65536*3:
            try: accelerated=gpu.detail(rgb,max(.2,2.0*resolution_scale),p["texture"]/100.,0)
            except Exception as error: gpu.failed(error)
        if accelerated is not None: rgb=accelerated
        else:
            luminance = rgb @ _LUMA
            low = cv2.GaussianBlur(luminance, (0, 0), max(.2, 2.0 * resolution_scale))
            rgb += ((luminance - low) * p["texture"] / 100.0)[..., None]
            np.clip(rgb, 0, 1, out=rgb)
    from .studio_light import apply as apply_scene
    rgb = apply_scene(doc,rgb,p,checkpoint)
    checkpoint()
    return rgb,grade_w


def _render_local(doc,p,state,rgb,grade_w,resolution_scale,checkpoint,lut):
    if p["sharpness"] and p["sharp_mask"]:
        from .detail import masked_sharpen
        rgb = masked_sharpen(rgb, p["sharpness"], p["sharp_mask"], resolution_scale, checkpoint)
    elif p["sharpness"]:
        from . import gpu
        accelerated=None
        if gpu.enabled() and rgb.size >= 65536*3:
            try: accelerated=gpu.detail(rgb,max(.2,.85*resolution_scale),p["sharpness"]*.012,1)
            except Exception as error: gpu.failed(error)
        if accelerated is not None: rgb=accelerated
        else:
            blurred = cv2.GaussianBlur(rgb, (0, 0), max(.2, .85 * resolution_scale))
            rgb += (rgb - blurred) * (p["sharpness"] * .012)
            np.clip(rgb, 0, 1, out=rgb)
    if lut is not None:
        from .looks import apply_cube
        before_lut = rgb
        rgb = apply_cube(rgb, lut.cube, p["lut_amount"])
        if grade_w is not None:
            from .regions import blend
            rgb = blend(before_lut, rgb, grade_w)
    checkpoint()
    if p["vignette"]:
        y = np.linspace(-1, 1, doc.height, dtype=np.float32)[:, None]
        x = np.linspace(-1, 1, doc.width, dtype=np.float32)[None, :]
        radius = np.sqrt(x * x + y * y)
        feather = np.clip((radius - .35) / 1.05, 0, 1)
        feather = feather * feather * (3 - 2 * feather)
        rgb *= (1 - feather * p["vignette"] * .007)[..., None]
    if state.get("masks"):
        from .local_masks import apply_layers
        rgb = apply_layers(doc,rgb,state["masks"],checkpoint)
    from .recipe import HAIR_RANGES
    if any(p[key] for key in HAIR_RANGES):
        from .hair_finish import hair_finish
        rgb = hair_finish(doc,rgb,p,state,checkpoint)
    from . import hair_pipeline
    rgb=hair_pipeline.surface(doc,rgb,p,state,checkpoint)
    if state["spots"] or state["local_strokes"]:
        from .retouch import apply_retouch
        rgb = apply_retouch(rgb, state)
    checkpoint()
    hair_guard, hair_allowed = None, False
    if (state["hair_cleanup"] and p["hair_cleanup_amount"]) or (state["hair_fill"] and p["hair_fill_amount"]):
        from .hair_masks import hair_edit_guard
        # Eyes/lashes/brows/lips/nostrils of every face remembered with the
        # strokes (plus the selected one) are never written or sampled. Without
        # trustworthy protection the strokes are skipped unless the user
        # explicitly accepted that; switching faces never drops protection.
        hair_guard, _, hair_allowed = hair_edit_guard(rgb.shape[:2], state)
    if state["hair_cleanup"] and p["hair_cleanup_amount"] and hair_allowed:
        from .hair import apply_hair_cleanup
        cleanup = {"hair_cleanup": [{**stroke, "strength": stroke["strength"] * p["hair_cleanup_amount"] / 100.}
                                     for stroke in state["hair_cleanup"]]}
        rgb = apply_hair_cleanup(rgb, cleanup, doc.alpha, hair_guard)
    checkpoint()
    if state["hair_fill"] and p["hair_fill_amount"] and hair_allowed:
        from .hair_fill import apply_hair_fill
        fill = {"hair_fill": [{**stroke, "strength": stroke["strength"] * p["hair_fill_amount"] / 100.}
                              for stroke in state["hair_fill"]]}
        rgb = apply_hair_fill(rgb, fill, doc.alpha, hair_guard)
    checkpoint()
    if p["filter_style"] != "none" and p["filter_amount"] > 0:
        from .styles import apply_filter
        before_filter = rgb
        rgb = apply_filter(rgb, p["filter_style"], p["filter_amount"],
                           int(doc.metadata.get("original_width", doc.width)),
                           source=doc, checkpoint=checkpoint)
        if grade_w is not None:
            from .regions import blend
            rgb = blend(before_filter, rgb, grade_w)
    checkpoint()
    return rgb



def render(doc: Document, params: dict, portrait_mask: np.ndarray | None = None,
           portrait_state: dict | None = None, *,
           cancel_check: Callable[[], bool] | None = None) -> np.ndarray:
    """Compatibility RGB renderer. Use render_with_alpha for transparent photos."""
    return render_with_alpha(doc, params, portrait_mask, portrait_state, cancel_check=cancel_check)[0]


def export_document(doc: Document, params: dict, path: str | Path,
                    portrait_mask: np.ndarray | None = None, quality: int = 95,
                    portrait_state: dict | None = None, *,
                    depth: int | None = None, max_edge: int | None = None,
                    cancel_check: Callable[[], bool] | None = None,
                    overwrite: bool = True, profile: str = "srgb",
                    before_publish: Callable[[Path, Path, tuple[int, int], str], None] | None = None) -> None:
    """Render the complete source and atomically publish a tagged photograph.

    JPEG is always eight bit. PNG defaults to eight, TIFF to sixteen. An output
    ICC profile re-encodes rendered sRGB. It cannot restore already clipped gamut.
    """
    from .photo_io import encode, resize_export

    def checkpoint() -> None:
        if cancel_check is not None and cancel_check():
            raise RenderCancelled("已取消导出")

    checkpoint()
    if type(overwrite) is not bool:
        raise ValueError("overwrite 必须为布尔值")
    requested = Path(path).expanduser()
    if not overwrite and requested.is_symlink():
        raise FileExistsError(f"导出目标已存在：{requested}")
    target = requested.resolve()
    source = Path(doc.path).expanduser().resolve()
    if target == source or (target.exists() and source.exists() and os.path.samefile(target, source)):
        raise ValueError("导出不能覆盖原始照片，请选择新的文件名")
    if target.exists():
        if not overwrite:
            raise FileExistsError(f"导出目标已存在：{target}")
        if doc.source_hash and hash_file(target) == doc.source_hash:
            raise ValueError("目标文件与原始照片相同，请使用新的导出文件名")
    suffix = target.suffix.lower()
    if suffix not in RASTER_EXTENSIONS:
        raise ValueError("可导出 JPEG、PNG 或 TIFF，RAW 原件由配方保留")
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError("JPEG 质量必须是 1～100 的整数")
    is_jpeg = suffix in {".jpg", ".jpeg"}
    if depth is None:
        depth = 16 if suffix in TIFF_EXTENSIONS else 8
    if type(depth) is not int or depth not in (8, 16) or (is_jpeg and depth != 8):
        raise ValueError("JPEG 仅支持 8 位，PNG 和 TIFF 支持 8 或 16 位")
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("导出色彩配置需为 srgb、displayp3 或 adobergb")
    if max_edge is not None and (type(max_edge) is not int or max_edge < 1):
        raise ValueError("导出长边须为正整数")
    expected = (doc.metadata.get("original_width", doc.width), doc.metadata.get("original_height", doc.height))
    if doc.metadata.get("preview_only") or (doc.width, doc.height) != expected:
        raise ValueError("请使用原始尺寸照片导出，不能导出预览代理图")
    rgb, alpha = render_with_alpha(doc, params, portrait_mask, portrait_state, cancel_check=cancel_check)
    checkpoint()
    rgb, alpha = resize_export(rgb, alpha, max_edge, is_jpeg)
    checkpoint()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=target.parent, prefix=".qingying-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            encode(stream, suffix, rgb, alpha, depth, quality, profile, checkpoint)
            stream.flush()
            os.fsync(stream.fileno())
        checkpoint()
        if before_publish is not None:
            # Persist the exact bytes of this encode before its name becomes
            # visible. A callback failure or cancellation leaves no partial file.
            before_publish(temporary, target, (rgb.shape[1],rgb.shape[0]), doc.source_hash)
            checkpoint()
        if overwrite:
            os.replace(temporary, target)
        elif os.name == "nt":
            # Windows rename fails atomically if the target exists.
            os.rename(temporary, target)
        else:
            # POSIX rename would silently replace a competing export.
            os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
