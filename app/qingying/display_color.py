"""Display-only ICC conversion and per-channel clipping indications.

All image data supplied here is already rendered, display-encoded sRGB. No
profile or warning is applied to a document, recipe, exported file or picker.
This module can be imported without Qt in headless checks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path

import numpy as np

MODES = ("auto", "srgb", "manual")
CLIPPING = ("off", "highlights", "shadows", "both")
_MAX_PROFILE = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Profile:
    mode: str = "srgb"
    name: str = "sRGB"
    path: str = ""
    warning: str = ""
    key: str = "srgb"
    data: bytes | None = field(default=None, repr=False, compare=False)

    @property
    def active(self) -> bool:
        return self.data is not None


def _windows_profile(hwnd) -> str:
    """Read the default profile for the monitor covering most of the window."""
    if os.name != "nt":
        raise OSError("当前平台不支持 Windows 显示器自动检测")
    import ctypes as ct
    from ctypes import wintypes as wt

    class MonitorInfo(ct.Structure):
        _fields_ = [
            ("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT),
            ("dwFlags", wt.DWORD), ("szDevice", wt.WCHAR * 32),
        ]

    user = ct.WinDLL("user32", use_last_error=True)
    gdi = ct.WinDLL("gdi32", use_last_error=True)
    user.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
    user.MonitorFromWindow.restype = wt.HANDLE
    user.GetMonitorInfoW.argtypes = [wt.HANDLE, ct.POINTER(MonitorInfo)]
    user.GetMonitorInfoW.restype = wt.BOOL
    gdi.CreateDCW.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ct.c_void_p]
    gdi.CreateDCW.restype = wt.HDC
    gdi.GetICMProfileW.argtypes = [wt.HDC, ct.POINTER(wt.DWORD), wt.LPWSTR]
    gdi.GetICMProfileW.restype = wt.BOOL
    gdi.DeleteDC.argtypes = [wt.HDC]
    gdi.DeleteDC.restype = wt.BOOL
    # MONITOR_DEFAULTTONEAREST (2), or DEFAULTTOPRIMARY (1) before show().
    monitor = user.MonitorFromWindow(int(hwnd or 0), 2 if hwnd else 1)
    info = MonitorInfo()
    info.cbSize = ct.sizeof(info)
    if not monitor or not user.GetMonitorInfoW(monitor, ct.byref(info)) or not info.szDevice:
        raise OSError("无法定位当前窗口所在显示器")
    dc = gdi.CreateDCW(info.szDevice, None, None, None)
    if not dc:
        raise OSError("无法打开显示器颜色设备")
    try:
        size = wt.DWORD(32768)
        filename = ct.create_unicode_buffer(size.value)
        if not gdi.GetICMProfileW(dc, ct.byref(size), filename) or not filename.value:
            raise OSError("系统未返回显示器 ICC 文件")
        return filename.value
    finally:
        gdi.DeleteDC(dc)


def _convert(rgb8: np.ndarray, data: bytes) -> np.ndarray:
    import imagecodecs
    from .engine import SRGB_ICC
    return imagecodecs.cms_transform(
        np.ascontiguousarray(rgb8), SRGB_ICC, data, colorspace="rgb", planar=False,
        outcolorspace="rgb", outplanar=False, outdtype=np.uint8,
        intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC,
        flags=imagecodecs.CMS.FLAGS.BLACKPOINTCOMPENSATION,
    )


def _profile_info(mode, path: str | Path) -> Profile:
    import imagecodecs
    filename = Path(path).expanduser()
    if filename.suffix.lower() not in (".icc", ".icm"):
        raise ValueError("请选择 .icc 或 .icm 显示器配置文件")
    filename = filename.resolve(strict=True)
    if not filename.is_file() or not 128 <= filename.stat().st_size <= _MAX_PROFILE:
        raise ValueError("ICC 文件大小无效，需为 128 字节到 32 MiB")
    with filename.open("rb") as f:
        payload = f.read(_MAX_PROFILE + 1)
    if len(payload) > _MAX_PROFILE or payload[36:40] != b"acsp":
        raise ValueError("文件缺少有效的 ICC 头")
    try:
        info = imagecodecs.cms_info(payload)
        if info["colorspace"] != "rgb" or info["deviceclass"] not in ("display", "colorspace"):
            raise ValueError("显示器校色需要 RGB 显示配置，不能使用打印机或灰度配置")
        # Construct a real transform before replacing a previously valid profile.
        # Some profiles have a valid header but no usable output tables.
        _convert(np.array([[[0, 0, 0], [90, 125, 203], [255, 255, 255]]], np.uint8), payload)
    except (imagecodecs.CmsError, TypeError, KeyError, OverflowError) as error:
        raise ValueError("LittleCMS 无法读取此显示器 ICC 文件") from error
    description = str(info.get("description") or filename.stem)
    name = " ".join(description.split())[:100]
    return Profile(mode=mode, name=name, path=str(filename),
                   key=hashlib.sha256(payload).hexdigest(), data=payload)


def resolve(mode: str = "auto", path: str | Path = "", *, hwnd=None) -> Profile:
    """Resolve on the GUI thread, then share an immutable profile with workers.

    An unavailable system profile falls back to sRGB with an explicit warning.
    Invalid manual choices raise ValueError and do not affect the active state.
    """
    if mode not in MODES:
        raise ValueError("不支持的显示器配置模式")
    if mode == "srgb":
        return Profile()
    try:
        return _profile_info(mode, _windows_profile(hwnd) if mode == "auto" else path)
    except (TypeError, OSError, ValueError, RuntimeError, ImportError) as error:
        if mode == "manual":
            raise ValueError(f"无法应用显示器配置。{error}") from error
        return Profile(mode="auto", warning=f"{error}，已按 sRGB 预览")


def clip_stats(rgb: np.ndarray, alpha: np.ndarray | None = None) -> dict:
    """Percentages at the 8-bit display endpoints, excluding transparent pixels.

    Use the unconverted sRGB preview or a representative sample of it. A pixel
    can count toward both ends if different channels reach opposite endpoints.
    """
    values = np.asarray(rgb)
    if values.ndim != 3 or values.shape[-1] != 3:
        raise ValueError("剪切统计要求 RGB 图像")
    if alpha is not None:
        alpha = np.asarray(alpha)
        if alpha.shape != values.shape[:2]:
            raise ValueError("剪切统计的透明通道尺寸不一致")
    low = np.zeros(3, np.int64)
    high = np.zeros(3, np.int64)
    low_any = high_any = total = 0
    rows = max(1, 524288 // max(1, values.shape[1]))
    for start in range(0, len(values), rows):
        strip = values[start:start+rows]
        if alpha is not None:
            strip = strip[alpha[start:start+rows] > 0]
        if values.dtype == np.uint8:
            encoded = strip
        elif np.issubdtype(values.dtype, np.floating) and np.isfinite(strip).all():
            encoded = np.rint(np.clip(strip, 0., 1.) * 255).astype(np.uint8)
        else:
            raise ValueError("剪切统计要求有限浮点数或 8 位 sRGB")
        samples = encoded.reshape(-1, 3)
        total += len(samples)
        low += np.count_nonzero(samples == 0, axis=0)
        high += np.count_nonzero(samples == 255, axis=0)
        low_any += int(np.count_nonzero(np.min(samples, axis=1) == 0))
        high_any += int(np.count_nonzero(np.max(samples, axis=1) == 255))
    factor = 100. / max(total, 1)
    return {
        "low": (low * factor).tolist(), "high": (high * factor).tolist(),
        "low_any": low_any * factor, "high_any": high_any * factor, "pixels": total,
    }


def _indicate(rgb, alpha, mode):
    """Tint clipped pixels without concealing their spatial detail."""
    low = np.min(rgb, axis=2) == 0 if mode in ("both", "shadows") else None
    high = np.max(rgb, axis=2) == 255 if mode in ("both", "highlights") else None

    def tint(where, color):
        if alpha is not None:
            where &= alpha > 0
        if where.any():
            # Preserve 1/4 of the underlying value for context and texture.
            rgb[where] = rgb[where] // 4 + np.array(color, np.uint8)

    if low is not None and high is not None:
        mixed = low & high
        tint(mixed, (169, 32, 188))
        low &= ~mixed
        high &= ~mixed
    if low is not None:
        tint(low, (12, 85, 189))
    if high is not None:
        tint(high, (191, 32, 12))


def preview_image(image, profile: Profile, clipping: str = "off"):
    """Return a display-only QImage. Never mutate the sRGB input or alpha.

    This is safe in the render worker. The result is untagged device RGB for
    the existing QWidget painter. A caller must keep the canonical sRGB copy
    for pickers, previews of other monitors, and thumbnail cache entries.
    """
    if clipping not in CLIPPING:
        raise ValueError("不支持的剪切提示模式")
    if image is None or (not profile.active and clipping == "off"):
        return image
    from PySide6.QtGui import QImage, QColorSpace
    channels = 4 if image.hasAlphaChannel() else 3
    fmt = QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888
    output = image.copy() if image.format() == fmt else image.convertToFormat(fmt)
    if output.isNull():
        raise ValueError("无法为屏幕校色创建预览图像")
    output.setColorSpace(QColorSpace())
    h, w, stride = output.height(), output.width(), output.bytesPerLine()
    raw = np.frombuffer(output.bits(), dtype=np.uint8, count=stride * h).reshape(h, stride)
    pixels = raw[:, :w * channels].reshape(h, w, channels)
    rows = max(1, 2_097_152 // w)
    for y in range(0, h, rows):
        block = pixels[y:y+rows]
        colors = block[..., :3]
        if clipping != "off":
            _indicate(colors, block[..., 3] if channels == 4 else None, clipping)
        if profile.data is not None:
            colors[:] = _convert(colors, profile.data)
    return output
