"""Local film engines: linear sRGB in, display sRGB out.

The default CPU renderer uses responses sampled from Andrea Volpato's
spektrafilm. Modified by Qingying, CC BY-SA 4.0, see film_data/. The legacy
SpektraLab Vulkan adapter can be selected explicitly with an independently
installed native package. Backend errors are never silently substituted.
"""
from __future__ import annotations

import atexit
import ctypes as ct
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import threading
from typing import Callable

import numpy as np


NATIVE_DIR = Path(__file__).resolve().parent / "native" / "spektralab"
FILM_DEFAULTS = {
    "film_enabled": False,
    "film_stock": "kodak_portra_400",
    "film_paper": "kodak_portra_endura",
    "film_amount": 100.0,
    "film_grain": 20.0,
    "film_halation": 25.0,
    "film_format_mm": 36.0,
    "film_exposure": 0.0,
    "film_auto_paper": False,
    "film_auto_exposure": False,
    "film_print_warmth": 0.0, "film_print_tint": 0.0, "film_contrast": 0.0,
}
FILM_RANGES = {
    "film_amount": (0.0, 100.0), "film_grain": (0.0, 100.0),
    "film_halation": (0.0, 100.0), "film_format_mm": (3.0, 300.0),
    "film_exposure": (-4.0, 4.0),
    "film_print_warmth": (-100.0, 100.0), "film_print_tint": (-100.0, 100.0), "film_contrast": (-100.0, 100.0),
}
_LOCK = threading.RLock()
_ENGINE = None


class FilmError(RuntimeError):
    """Missing resources, incompatible configuration, or render failure."""


def backend() -> str:
    """Pin the same backend for previews, exports and headless processing."""
    name = os.getenv("QINGYING_FILM_BACKEND", "cpu").strip().lower()
    if name not in ("cpu", "native"):
        raise FilmError("QINGYING_FILM_BACKEND 仅支持 cpu 或 native")
    return name


def _catalog() -> dict:
    if backend() == "cpu":
        from .film_cpu import catalog
        return catalog()
    return _native_catalog()


@lru_cache(maxsize=1)
def _native_catalog() -> dict:
    root = NATIVE_DIR / "resources" / "profiles"
    if not root.is_dir():
        raise FilmError("胶片资料未安装，请使用包含 native/spektralab 的完整程序包。")
    films, papers = [], []
    for path in sorted(root.glob("*.json")):
        info = json.loads(path.read_text(encoding="utf-8"))["info"]
        item = {"id": path.stem, "name": info["name"], "type": info["type"],
                "target_print": info.get("target_print")}
        if info["stage"] == "filming":
            films.append(item)
        elif info["stage"] == "printing":
            papers.append(item)
    if not films or not papers:
        raise FilmError("胶片或相纸资料为空，无法开始胶片处理。")
    return {"films": films, "papers": papers}


def list_profiles() -> dict:
    """Return shipped material IDs without creating a GPU device.

    Positive/reversal films bypass printing; their selected paper has no effect.
    The papers group also includes Kodak 2383/2393 cinema print film.
    """
    return {key: [dict(item) for item in rows] for key, rows in _catalog().items()}


def validate_film_params(params: dict) -> dict:
    result = {key: params.get(key, default) for key, default in FILM_DEFAULTS.items()}
    for key in ("film_enabled", "film_auto_paper", "film_auto_exposure"):
        if not isinstance(result[key], bool):
            raise ValueError(f"{key} 必须是布尔值")
    for key, (lo, hi) in FILM_RANGES.items():
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"{key} 必须为 {lo} 到 {hi} 的数字")
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{key} 超出范围 {lo} 到 {hi}")
        result[key] = float(value)
    catalog = _catalog()
    for key, group in (("film_stock", "films"), ("film_paper", "papers")):
        if not isinstance(result[key], str) or result[key] not in {row["id"] for row in catalog[group]}:
            raise ValueError(f"未知的胶片资料 {key}: {result[key]}")
    return result


class _Image(ct.Structure):
    _fields_ = [("data", ct.POINTER(ct.c_float)), ("width", ct.c_uint32),
                ("height", ct.c_uint32), ("channels", ct.c_uint32)]


class _Result(ct.Structure):
    _fields_ = [("rgba16", ct.POINTER(ct.c_uint16)), ("texture", ct.c_void_p),
                ("width", ct.c_uint32), ("height", ct.c_uint32),
                ("row_stride_px", ct.c_uint32), ("elapsed_ms", ct.c_double),
                ("reprint", ct.c_int32), ("negative_was_cached", ct.c_int32),
                ("progress_id", ct.c_char * 40)]


class _NativeEngine:
    def __init__(self):
        self.handle = None
        path = NATIVE_DIR / "spektralab_engine.dll"
        if not path.is_file():
            raise FilmError("胶片引擎未安装，请使用完整的 Windows 程序包。")
        try:
            self.lib = ct.CDLL(str(path))
        except OSError as exc:
            raise FilmError(f"胶片引擎无法载入：{exc}") from exc
        declarations = {
            "spk_engine_create": (ct.c_void_p, [ct.c_char_p, ct.c_void_p]),
            "spk_engine_destroy": (None, [ct.c_void_p]),
            "spk_last_error": (ct.c_char_p, [ct.c_void_p]),
            "spk_capabilities": (ct.c_char_p, [ct.c_void_p]),
            "spk_memory_report": (ct.c_char_p, [ct.c_void_p]),
            "spk_build_info": (ct.c_char_p, []),
            "spk_open": (ct.c_void_p, [ct.c_void_p, ct.POINTER(_Image),
                                      ct.c_char_p, ct.POINTER(ct.c_char_p)]),
            "spk_render": (ct.c_int32, [ct.c_void_p, ct.c_char_p, ct.POINTER(_Result)]),
            "spk_session_release": (None, [ct.c_void_p]),
            "spk_result_free": (None, [ct.POINTER(_Result)]),
            "spk_string_free": (None, [ct.c_char_p]),
        }
        for name, (restype, argtypes) in declarations.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = restype, argtypes
        self.handle = self.lib.spk_engine_create(
            str(NATIVE_DIR / "resources").encode("utf-8"), None)
        if not self.handle:
            raise FilmError("胶片处理需要可用的 Vulkan 显卡驱动：" + self.error())

    def error(self) -> str:
        return (self.lib.spk_last_error(self.handle) or b"unknown error").decode("utf-8", "replace")

    def close(self):
        if self.handle:
            self.lib.spk_engine_destroy(self.handle)
            self.handle = None

    def render(self, rgb: np.ndarray, delta: dict) -> np.ndarray:
        h, w = rgb.shape[:2]
        image = _Image(rgb.ctypes.data_as(ct.POINTER(ct.c_float)), w, h, 3)
        reply = ct.c_char_p()
        session = None
        result = _Result()
        try:
            session = self.lib.spk_open(self.handle, ct.byref(image),
                                       json.dumps(delta).encode("utf-8"), ct.byref(reply))
            if not session:
                raise FilmError("胶片照片载入失败：" + self.error())
            if self.lib.spk_render(session, b"full", ct.byref(result)) != 0:
                raise FilmError("胶片处理失败：" + self.error())
            if (result.width, result.height) != (w, h) or result.row_stride_px < w or not result.rgba16:
                raise FilmError("胶片引擎返回了不正确的照片尺寸。")
            view = np.ctypeslib.as_array(result.rgba16, shape=(h * result.row_stride_px * 4,))
            # Copy before freeing the owned native handle; padding is not image data.
            output = view.reshape(h, result.row_stride_px, 4)[:, :w, :3].astype(np.float32)
            output *= np.float32(1.0 / 65535.0)
            return output
        finally:
            self.lib.spk_result_free(ct.byref(result))
            if reply:
                self.lib.spk_string_free(reply)
            if session:
                self.lib.spk_session_release(session)
            # This Windows DLL does not export spk_trim_pool. Opening another
            # session trims its pool internally. Release large idle pools now
            # by destroying the device after the independent CPU result copy.
            if h * w > 2_600_000:
                self.close()


def _get_engine() -> _NativeEngine:
    global _ENGINE
    if _ENGINE is None or not _ENGINE.handle:
        _ENGINE = _NativeEngine()
    return _ENGINE


def close_engine():
    """Release cached responses and native resources."""
    global _ENGINE
    # Avoid importing optional modules during interpreter shutdown.
    import sys
    cpu = sys.modules.get(__package__ + ".film_cpu")
    if cpu is not None:
        cpu.clear_cache()
    _native_catalog.cache_clear()
    with _LOCK:
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None


atexit.register(close_engine)


def engine_info() -> dict:
    """Identify the selected backend, probing native hardware only on request."""
    if backend() == "cpu":
        from .film_cpu import info
        return info()
    with _LOCK:
        engine = _get_engine()
        return {"backend": "native", "build": engine.lib.spk_build_info().decode("utf-8"),
                "capabilities": json.loads(engine.lib.spk_capabilities(engine.handle)),
                "memory": json.loads(engine.lib.spk_memory_report(engine.handle))}


def _encode_srgb(rgb: np.ndarray) -> np.ndarray:
    # Same transfer function as engine.linear_to_srgb, without a circular import.
    return np.where(rgb <= 0.0031308, rgb * 12.92,
                    1.055 * np.power(np.maximum(rgb, 0), 1.0 / 2.4) - 0.055).astype(np.float32)


def _native_params(params: dict, pixels: int) -> dict:
    film = next(row for row in _catalog()["films"] if row["id"] == params["film_stock"])
    paper = params["film_paper"]
    if params.get("film_auto_paper") and film.get("target_print") in {row["id"] for row in _catalog()["papers"]}:
        paper = film["target_print"]   # each stock is printed on its own matching paper
    return {
        "film_stock": params["film_stock"], "print_stock": paper,
        "input_color_space": "sRGB", "input_cctf_decoding": False,
        "output_color_space": "sRGB", "output_cctf_encoding": True,
        "product_defaults": True,
        "auto_exposure": bool(params.get("film_auto_exposure")), "exposure_compensation_ev": params["film_exposure"],
        # Windows acceptance found severe red/dark clipping with the current
        # DIR branch (18% gray -> [0.103, .069, .071]). The native optical
        # model without this optional branch is continuous and neutral. Keep
        # it explicitly off until independently fixed and accepted upstream.
        "dir_couplers_active": False,
        "film_format_mm": params["film_format_mm"],
        "grain_active": params["film_grain"] > 0, "grain_amount": params["film_grain"] / 50.0,
        "grain_seed": 17041, "glare_active": False,
        "halation_active": params["film_halation"] > 0,
        "halation_amount": params["film_halation"] / 25.0,
        # The current Windows scatter-mixture path incorrectly raises a flat
        # gray field; disable that separate subeffect, retain back-reflection.
        "halation_scatter_amount": 0.0,
        "scan_film": film["type"] == "positive",
        # Bound large intermediates on an 8 GB GPU. This is the engine's real
        # stripe executor with spatial halos, not independent image tiles.
        "striped": pixels > 8_000_000, "strip_rows": 512,
    }


def apply_film(linear_rgb: np.ndarray, params: dict, *,
               checkpoint: Callable[[], None] | None = None) -> np.ndarray:
    """Render film; return float32 *encoded* sRGB HWC.

    Disabled or amount=0 is exactly the ordinary sRGB transfer, without loading
    a native library. Use in place of linear_to_srgb, before display edits.
    A fixed grain seed makes identical inputs/settings deterministic at the
    same resolution; resized preview grain is not pixel-identical to export.
    """
    rgb = np.asarray(linear_rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not min(rgb.shape[:2]):
        raise ValueError("胶片输入必须是非空 RGB 照片")
    if not np.isfinite(rgb).all():
        raise ValueError("胶片输入包含非有限像素")
    if not params.get("film_enabled", False) or params.get("film_amount", 100) == 0:
        return _encode_srgb(rgb)
    settings = validate_film_params(params)
    if backend() == "cpu":
        from .film_cpu import render
        return render(rgb, settings, checkpoint=checkpoint)
    if checkpoint:
        checkpoint()
    with _LOCK:
        result = _get_engine().render(np.ascontiguousarray(rgb),
                                     _native_params(settings, rgb.shape[0] * rgb.shape[1]))
    if settings["film_print_warmth"] or settings["film_print_tint"] or settings["film_contrast"]:
        from .film_extras import print_balance
        result = print_balance(result, settings["film_print_warmth"], settings["film_print_tint"], settings["film_contrast"])
    amount = settings["film_amount"] / 100.0
    if amount < 1:
        # Layer strength is a display-space blend; it does not alter measured profiles.
        base = _encode_srgb(rgb)
        result = base + np.float32(amount) * (result - base)
    return result
