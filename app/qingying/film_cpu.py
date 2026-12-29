"""Offline colour tables sampled from spektrafilm, with Qingying spatial effects.

The input is linear sRGB *after* camera corrections. Output is encoded sRGB.
See tools/bake_film.py and docs/FILM.md for the derivation and differences
from SpektraLab. Every response is derived from spektrafilm by Andrea Volpato
(https://github.com/andreavolpato/spektrafilm), modified by Qingying, CC BY-SA
4.0. The tables and full license are in film_data/.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from typing import Callable
from zipfile import BadZipFile, ZipFile
import zlib

import cv2
import numpy as np

from .film import FilmError
from .film_extras import print_balance

DATA = Path(__file__).resolve().parent / "film_data"
_SIDE = 49
_LOG_SCALE = 32.
_MAX_LIGHT = 8.
_GRID_GAIN = np.float32((_SIDE - 1) / np.log1p(_LOG_SCALE * _MAX_LIGHT))
_Y = np.array([.2126, .7152, .0722], dtype=np.float32)
_STRIPE_PIXELS = 65_536
_PARALLELISM = min(3, max(1, (os.cpu_count() or 1) - 1))


@lru_cache(maxsize=1)
def _manifest() -> dict:
    try:
        data = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        grid = data["grid"]
        if (data["version"], grid["side"], grid["log_scale"], grid["max_light"]) != (
                1, _SIDE, _LOG_SCALE, _MAX_LIGHT):
            raise ValueError("不兼容的胶片表版本")
        films, papers = (data["profile_catalog"][key] for key in ("films", "papers"))
        if (len(films), len(papers)) != (20, 8):
            raise ValueError("胶片目录不完整")
        pairs = {f["id"] + "__" + ("direct" if f["type"] == "positive" else p["id"])
                 for f in films for p in papers}
        if len(pairs) != 132 or pairs != data["tables"].keys():
            raise ValueError("胶片与相纸的对应关系不完整")
        with ZipFile(DATA / "responses.zip") as archive:
            if not all(key + ".bin" in archive.NameToInfo for key in pairs):
                raise ValueError("缺少胶片响应表")
        return data
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        raise FilmError(f"胶片资料缺失或不兼容，请检查 film_data 目录。{exc}") from exc


def catalog() -> dict:
    return {group: [{key: row[key] for key in ("id", "name", "type", "target_print")}
                    for row in rows] for group, rows in _manifest()["profile_catalog"].items()}


def info() -> dict:
    data = _manifest()
    return {"backend": "cpu", "build": data["backend"], "attribution": data["attribution"],
            "source": data["source"], "revision": data["revision"], "license": data["license"],
            "capabilities": {"grid_size": _SIDE, "combinations": len(data["tables"]),
                             "input": "linear sRGB", "output": "sRGB"}}


@lru_cache(maxsize=8)
def _table(name: str) -> np.ndarray:
    """Read one verified table. Eight 49³ float32 cubes use less than 11 MiB."""
    try:
        expected = _manifest()["tables"][name]
        with ZipFile(DATA / "responses.zip") as archive:
            entry = archive.getinfo(name + ".bin")
            if entry.file_size != _SIDE ** 3 * 3 * 2:
                raise ValueError("胶片表长度无效")
            payload = archive.read(entry)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("胶片表校验失败")
        planes = np.frombuffer(payload, dtype=np.uint8).reshape(2, -1)
        encoded = planes.T.copy().view("<u2").astype(np.int32)
        delta = ((encoded >> 1) ^ -(encoded & 1)).astype(np.uint16)
        values = delta.reshape(_SIDE, _SIDE, _SIDE, 3)
        for axis in (2, 1, 0):
            np.cumsum(values, dtype=np.uint16, axis=axis, out=values)
        result = values.reshape(-1, 3).astype(np.float32)
        result *= np.float32(1 / 65535.)
        result.flags.writeable = False
        return result
    except (OSError, KeyError, ValueError, TypeError, BadZipFile, zlib.error) as exc:
        raise FilmError(f"读取胶片表 {name} 失败。{exc}") from exc


def clear_cache() -> None:
    _table.cache_clear()
    _manifest.cache_clear()


def _lookup(linear: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Tetrahedral interpolation. The R axis varies fastest, then G, then B.

    The log shaper gives fine shadow resolution while leaving 3 EV above
    scene-linear 1. The six tetrahedra share their boundary values. Ties
    deliberately select R first for the maximum and B first for the minimum.
    """
    pos = np.clip(linear, 0., _MAX_LIGHT)
    pos *= _LOG_SCALE
    np.log1p(pos, out=pos)
    pos *= _GRID_GAIN
    np.minimum(pos, _SIDE - 1, out=pos)
    base = np.minimum(pos.astype(np.int32), _SIDE - 2)
    pos -= base
    i0 = base[..., 0] + _SIDE * (base[..., 1] + _SIDE * base[..., 2])
    i3 = i0 + (_SIDE ** 2 + _SIDE + 1)
    r, g, b = pos[..., 0], pos[..., 1], pos[..., 2]
    rg_max, rg_min = np.maximum(r, g), np.minimum(r, g)
    hi, lo = np.maximum(rg_max, b), np.minimum(rg_min, b)
    mid = np.minimum(rg_max, np.maximum(rg_min, b))
    r_first = r >= g
    i1 = i0 + np.where(rg_max >= b, np.where(r_first, 1, _SIDE), _SIDE ** 2)
    i2 = i3 - np.where(rg_min < b, np.where(r_first, _SIDE, 1), _SIDE ** 2)
    out = np.take(table, i0, axis=0) * (1 - hi[..., None])
    out += np.take(table, i1, axis=0) * (hi - mid)[..., None]
    out += np.take(table, i2, axis=0) * (mid - lo)[..., None]
    out += np.take(table, i3, axis=0) * lo[..., None]
    return out


def _band_mean(ordered, start, stop):
    """Mean of a rank interval with fractional coverage at both ends."""
    low, high = start * ordered.size, stop * ordered.size
    first, end = int(low), int(np.ceil(high))
    total = float(ordered[first:end].sum(dtype=np.float64))
    total -= (low - first) * float(ordered[first]) + (end - high) * float(ordered[end - 1])
    return total / (high - low)


def exposure_ev(linear: np.ndarray) -> float:
    """Opt-in CPU metering before the stock/paper response and EV trim.

    A broad window and a small lamp have different highlight budgets.
    Preserve a deliberate low key when a bright subject occupies a small
    part of the frame, even if the centre-weighted log average is very low.
    """
    h, w = linear.shape[:2]
    step = min(1., 384 / max(h, w))
    small = cv2.resize(linear, (max(1, round(w*step)), max(1, round(h*step))),
                       interpolation=cv2.INTER_AREA) if step < 1 else linear
    lum = np.maximum(0., small @ _Y)
    if lum.max() < 1e-6:
        return 0.
    h, w = lum.shape
    sx = (np.arange(w) + .5) * (2. / w) - 1
    sy = (np.arange(h) + .5) * (2. / h) - 1
    weight = 1 / (.3 + sx**2 + sy[:, None]**2)
    # A single rank can switch sides of a large gap in a night scene
    # when a few pixels move. Integrate around each rank in stop space.
    log_y = np.log2(np.maximum(1e-5, lum))
    ordered = np.sort(log_y, axis=None)
    low = _band_mean(ordered, .02, .14)
    median = _band_mean(ordered, .35, .65)
    high = _band_mean(ordered, .94, 1.)
    np.clip(log_y, low, high, out=log_y)
    ev = .67 * (np.log2(.18) - np.average(log_y, weights=weight))
    if ev <= 0:
        # Keep white backgrounds high-key. Manual EV remains independent.
        return float(.55 * np.tanh(ev / .87))
    # Check individual channels. A bright red light can have low luminance.
    peak = np.maximum(0., small.max(axis=2))
    broad = _band_mean(np.sort(peak, axis=None), .92, 1.)
    # Small lights need more weight than their area alone would give.
    # Taper only their influence towards the edge of the frame, where
    # a slight reframe can exclude a lamp. Keep broad windows untapered.
    distance = 1. - np.maximum(np.abs(sx), np.abs(sy)[:, None])
    edge = np.minimum(1., distance / .24).astype(np.float32)
    edge *= edge * (3. - 2. * edge)
    power = np.square(peak * (.75 + .25 * edge), dtype=np.float64)
    small_light = np.sqrt(_band_mean(np.sort(power, axis=None), .996, 1.))
    diffuse = max(0., np.log2(.91 / max(1e-5, broad)))
    specular = max(0., np.log2(1.06 / max(1e-5, small_light)))
    separation = high - median
    limit = min(.08 + .57 * diffuse, .16 + .65 * specular,
                1.6 - 1.22 * np.clip((separation - 2.) / 4., 0., 1.))
    return float(limit * np.tanh(ev / limit))


def _glow_field(linear: np.ndarray, gain: float, fmt: float, film: dict) -> np.ndarray:
    """Build two diffuse highlight scales once across the entire frame.

    Enlargements share the same physical radius. Downscaling before a wide
    blur keeps the kernel bounded on 24 MP originals and very small formats.
    """
    h, w = linear.shape[:2]
    sigma = max(.55, (.050 if film["use"] == "cine" else .065) * max(h, w) / fmt)
    scale = min(1., 2.8 / sigma)
    y = linear @ _Y
    y *= gain
    np.subtract(y, .26, out=y)
    np.clip(y, 0, _MAX_LIGHT, out=y)
    small = cv2.resize(y, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else y
    spread = cv2.GaussianBlur(small, (0, 0), sigma * scale)
    outer = cv2.GaussianBlur(small, (0, 0), sigma * scale * 1.65)
    # Reuse the first blur and release both scratch planes before expanding
    # to native resolution. Keep y intact even when small aliases it.
    cv2.addWeighted(spread, .72, outer, .28, 0, dst=spread)
    del outer, small
    if spread.shape != y.shape:
        spread = cv2.resize(spread, (w, h), interpolation=cv2.INTER_LINEAR)
    np.subtract(spread, y, out=spread)
    np.maximum(spread, 0, out=spread)
    return spread


def _grain_field(h: int, w: int, fmt: float, amount: float) -> np.ndarray:
    """Deterministic, predominantly luminance-based photographic texture.

    The random field spans the image before strip processing, so stripe
    height and thread scheduling never introduce seams or random shifts.
    """
    density = max(h, w) / 4000 * (36 / fmt)
    scale = max(1., min(density, 6.))
    rng = np.random.Generator(np.random.PCG64(17041))
    field = rng.standard_normal((max(1, round(h / scale)), max(1, round(w / scale))),
                                dtype=np.float32)
    # Interpolating a coarse field reduces its variance, compensate lightly.
    amp = .031 * (amount / 100.) * np.sqrt(np.clip(density, .065, 2.2))
    if field.shape != (h, w):
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
        amp *= 1.38
    else:
        cv2.GaussianBlur(field, (0, 0), .40, dst=field)
        amp *= 1.14
    field *= np.float32(amp)
    return field


def render(linear: np.ndarray, settings: dict, *,
           checkpoint: Callable[[], None] | None = None) -> np.ndarray:
    """Render colour and texture locally with a bounded per-stripe working set."""
    from .film import _encode_srgb

    check = checkpoint or (lambda: None)
    check()
    stock_id = settings["film_stock"]
    stock = next(stock for stock in _manifest()["profile_catalog"]["films"] if stock["id"] == stock_id)
    paper = stock["target_print"] if settings["film_auto_paper"] else settings["film_paper"]
    table = _table(stock_id + "__" + ("direct" if stock["type"] == "positive" else paper))
    auto = exposure_ev(linear) if settings["film_auto_exposure"] else 0.
    gain = np.float32(2. ** (settings["film_exposure"] + auto))
    fmt = settings["film_format_mm"]
    halo = settings["film_halation"]
    grain = settings["film_grain"]
    amount = np.float32(settings["film_amount"] / 100)
    h, w = linear.shape[:2]
    check()
    glow = _glow_field(linear, gain, fmt, stock) if halo else None
    tint = {"strong": [.015, .005, 0.], "weak": [.06, .017, 0.], "no": [.15, .05, .007]}
    reflection = np.asarray(tint[stock["antihalation"]], np.float32) * (halo / 25.)
    check()
    noise = _grain_field(h, w, fmt, grain) if grain else None
    output = np.empty(linear.shape, np.float32)
    rows = max(1, _STRIPE_PIXELS // w)
    balance = (settings["film_print_warmth"], settings["film_print_tint"], settings["film_contrast"])
    def process(top: int) -> None:
        stripe = slice(top, top + rows)
        src = linear[stripe]
        x = src * gain
        if glow is not None:
            x += glow[stripe, :, None] * reflection
        rgb = _lookup(x, table)
        if noise is not None:
            lum = rgb @ _Y
            strength = .22 + 3.12 * lum * (1 - lum)
            rgb += (noise[stripe] * strength)[..., None]
            np.clip(rgb, 0, 1, out=rgb)
        if any(balance):
            rgb = print_balance(rgb, *balance)
        if amount < 1.:
            base = _encode_srgb(src)
            rgb = base + amount * (rgb - base)
        output[stripe] = rgb

    # Numpy releases the GIL during the table gathers and arithmetic. Keep
    # at most three stripes live and run one in the caller. Queueing the whole
    # image here would make a cancelled preview wait behind pending stripes.
    workers = _PARALLELISM if h * w >= 384_000 else 1
    if workers == 1:
        for top in range(0, h, rows):
            check()
            process(top)
    else:
        with ThreadPoolExecutor(max_workers=workers - 1, thread_name_prefix="film") as pool:
            for top in range(0, h, workers * rows):
                check()
                band = range(top + rows, min(h, top + workers * rows), rows)
                active = [pool.submit(process, offset) for offset in band]
                process(top)
                for future in active:
                    future.result()
    return output
