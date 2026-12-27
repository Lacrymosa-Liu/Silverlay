"""Calibrated RAW lens corrections for selected APS-C systems.

Only bundled, attributed data is loaded. No online lookup or Lensfun install
is required at runtime. See optics_data/README.md for provenance and scope.
"""
from __future__ import annotations

from bisect import bisect_left
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import unicodedata
import zipfile

import cv2
import numpy as np


_DATA = Path(__file__).with_name("optics_data") / "aps-c.zip"
_CONTROLS = {"distortion": "畸变", "tca": "横向色差", "vignette": "暗角"}
_BRANDS = {"CR3": "canon", "RAF": "fujifilm"}


def read_metadata(path: str | Path) -> dict:
    """Look up a file before syncing without unpacking the sensor mosaic."""
    source = Path(path).expanduser().resolve(strict=True)
    fmt = source.suffix[1:].upper()
    meta = {"raw": fmt in _BRANDS, "source_format": fmt}
    if not meta["raw"]:
        return meta
    from .engine import _open_raw, _raw_sizes, raw_camera_metadata, ImageSizeError
    try:
        import rawpy
        with _open_raw(source, rawpy) as raw:
            sizes = _raw_sizes(raw)
            width, height = sizes.iwidth or sizes.width, sizes.iheight or sizes.height
            if getattr(sizes, "flip", 0) in (5, 6):
                width, height = height, width
            meta.update(original_width=width, original_height=height)
            meta.update(raw_camera_metadata(raw, rawpy))
    except ImageSizeError:
        raise
    except Exception as error:
        raise ValueError(f"无法读取 RAW 拍摄信息。{error}") from error
    return meta


def _member(name: str):
    with zipfile.ZipFile(_DATA) as archive:
        info = archive.getinfo(name)
        if info.file_size > 4 * 1024 * 1024:
            raise ValueError("镜头数据大小异常")
        return json.loads(archive.read(info))


def _identifier(name, brand=""):
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKC", name).casefold().strip()
    if brand:
        s = s.removeprefix(brand)
    # Preserve variant suffixes (e.g. "II", "IS", "STM"). Do not infer
    # lenses from a shared focal range or match an unknown brand.
    s = re.sub(r"(?<=\d)\.0(?=\D|$)", "", s)
    return re.sub(r"[\s\-/]", "", s)


@lru_cache(maxsize=1)
def _catalog():
    data = _member("catalog.json")
    if data["schema"] != 1:
        raise ValueError("镜头数据版本不兼容")
    result = {}
    for fmt, system in data["systems"].items():
        brand = _BRANDS[fmt]
        cameras = {_identifier(name, brand): name for name in system["cameras"]}
        lenses = {_identifier(name, brand): (name, key)
                  for name, key in system["lenses"].items()}
        if len(lenses) != len(system["lenses"]):
            raise ValueError("镜头数据出现重名")
        result[fmt] = (cameras, lenses)
    return result


@lru_cache(maxsize=8)
def _table(name):
    return _member(name)


def _positive(value):
    if isinstance(value, bool):
        return 0.
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return 0.
    return number if 0 < number < math.inf else 0.


def _lerp(x, rows, evaluate=lambda row: row[1:]):
    """Interpolate measured ranges only, accepting EXIF float round-off."""
    if not rows or x < rows[0][0] - .001 or x > rows[-1][0] + .001:
        return None
    i = bisect_left(rows, x, key=lambda row: row[0])
    if i == 0 or (i < len(rows) and abs(rows[i][0] - x) < .001):
        return evaluate(rows[i])
    if i == len(rows) or x - rows[i-1][0] < .001:
        return evaluate(rows[i-1])
    a, b = rows[i-1], rows[i]
    left, right = evaluate(a), evaluate(b)
    if left is None or right is None:
        return None
    weight = (x - a[0]) / (b[0] - a[0])
    return [u + weight * (v - u) for u, v in zip(left, right)]


def _lookup(doc):
    meta = getattr(doc, "metadata", doc)
    if not isinstance(meta, dict):
        meta = {}
    fmt = str(meta.get("source_format", "")).upper()
    camera = str(meta.get("camera_model") or "")
    lens = str(meta.get("lens_model") or "")
    info = dict(camera=camera, lens=lens, distortion=False, tca=False, vignette=False, reason="")

    def fail(reason):
        info["reason"] = reason
        return info, {}

    if not meta.get("raw") or fmt not in _BRANDS:
        return fail("仅对已校准的富士 RAF 或佳能 CR3 原片启用")
    brand = _BRANDS[fmt]
    if _identifier(meta.get("camera_make")) != brand:
        return fail("缺少匹配的相机厂商信息")
    width, height = (_positive(meta.get(f"original_{side}")) for side in ("width", "height"))
    if width and height and abs(max(width, height) / min(width, height) - 1.5) > .025:
        return fail("此画幅比例超出镜头校准范围")
    try:
        cameras, lenses = _catalog()[fmt]
        camera_id = _identifier(camera, brand)
        lens_id = _identifier(lens, brand)
        if camera_id not in cameras:
            return fail("此机身没有匹配的校准数据" if camera else "原片缺少机身型号")
        info["camera"] = cameras[camera_id]
        if lens_id not in lenses:
            return fail("此镜头没有匹配的校准数据" if lens else "原片缺少镜头型号")
        info["lens"], key = lenses[lens_id]
        focal = _positive(meta.get("focal_length"))
        if not focal:
            return fail("原片缺少有效的拍摄焦距")
        f_stop = _positive(meta.get("aperture"))
        table = _table(key)
        coeff = {"distortion": _lerp(focal, table["distortion"]),
                 "tca": _lerp(focal, table["tca"]),
                 "vignette": _lerp(focal, table["vignette"],
                                   lambda row: _lerp(f_stop, row[1])) if f_stop else None}
    except (OSError, ValueError, KeyError, TypeError, IndexError, zipfile.BadZipFile):
        return fail("本地校准数据缺失或损坏，请检查 optics_data 目录")
    if not any(coeff.values()):
        return fail("拍摄焦距超出此镜头的校准范围")
    unavailable = []
    for kind, label in _CONTROLS.items():
        info[kind] = bool(coeff[kind])
        if not info[kind]:
            if kind == "vignette" and not f_stop:
                unavailable.append("暗角校正需要拍摄光圈")
            elif kind == "vignette" and table[kind]:
                unavailable.append("此焦距和光圈无暗角校准")
            else:
                unavailable.append(f"此镜头和焦距无{label}校准")
    info["reason"] = "，".join(unavailable)
    return info, coeff


def profile_info(doc) -> dict:
    """Return the matched camera, lens, three availability flags and reason."""
    return _lookup(doc)[0]


def available_params(doc, params: dict) -> tuple[dict, list[str]]:
    """Sanitise only unsupported lens controls in a preset or sync payload."""
    clean = params.copy()
    if not any(clean.get("lens_" + kind) for kind in _CONTROLS):
        return clean, []
    info = profile_info(doc)
    skipped = []
    for kind, label in _CONTROLS.items():
        key = "lens_" + kind
        if clean.get(key) and not info[kind]:
            clean[key] = 0
            skipped.append(label)
    if not skipped:
        return clean, []
    return clean, ["已跳过镜头" + "、".join(skipped) + "。" + info["reason"]]


def _require(doc, params, *kinds):
    info, coeff = _lookup(doc)
    for kind in kinds:
        if params.get("lens_" + kind) and not info[kind]:
            raise ValueError("无法应用镜头" + _CONTROLS[kind] + "。" + info["reason"])
    return coeff


def _bands(shape, checkpoint):
    h, w = shape[:2]
    if max(w, h) >= 32767 or min(w, h) < 2:
        raise ValueError("镜头校正要求图像每边在 2 到 32766 像素之间")
    cx, cy = (w - 1) / 2., (h - 1) / 2.
    norm = np.float32(1. / (cx * cx + cy * cy))
    x = np.arange(w, dtype=np.float32)[None, :] - cx
    rows = max(1, 650000 // w)
    for start in range(0, h, rows):
        if checkpoint is not None:
            checkpoint()
        stop = min(h, start + rows)
        y = np.arange(start, stop, dtype=np.float32)[:, None] - cy
        r2 = (x * x + y * y) * norm
        yield slice(start, stop), x, y, r2


def _remap_grid(shape, checkpoint, strength, coeff):
    cx, cy = (shape[1] - 1) / 2., (shape[0] - 1) / 2.
    for strip, x, y, r in _bands(shape, checkpoint):
        np.sqrt(r, out=r)
        factor = np.full_like(r, coeff[-1])
        for c in reversed(coeff[:-1]):
            factor *= r
            factor += c
        factor *= strength
        factor += 1.
        yield strip, x * factor + cx, y * factor + cy


def correct_linear(doc, rgb, p, checkpoint=None):
    """Correct falloff before channel alignment, retaining exposure headroom."""
    v = float(p.get("lens_vignette", 0)) * .01
    t = float(p.get("lens_tca", 0)) * .01
    if not (v or t):
        return rgb
    coeff = _require(doc, p, "vignette", "tca")
    if checkpoint is not None:
        checkpoint()
    out = np.array(rgb, dtype=np.float32, order="C", copy=True)
    if v:
        a, b, c = coeff["vignette"]
        for strip, _x, _y, r2 in _bands(out.shape, checkpoint):
            denominator = 1. + r2 * (a + r2 * (b + r2 * c))
            # At most +2 EV in the extreme corners, to limit noise lift.
            np.clip(denominator, .25, 1., out=denominator)
            out[strip] *= (1. + v * (1. / denominator - 1.))[..., None]
    if t:
        # High ISO R50 samples contain correlated grain in the three planes.
        # Moving it independently creates false colour in shadows. Move the
        # optical component and retain the finest residual at its source site.
        meta = getattr(doc, "metadata", doc)
        iso = _positive(meta.get("iso_speed"))
        sigma = min(.85, .45 + .2 * math.log2(iso / 1600.)) if iso >= 1600. else 0.
        for channel, curve in ((0, coeff["tca"][:3]), (2, coeff["tca"][3:])):
            # One contiguous source plane per colour avoids a hidden full-frame
            # copy for every strip and keeps the green reference untouched.
            src = np.ascontiguousarray(out[..., channel])
            if sigma:
                src = cv2.GaussianBlur(src, (0, 0), sigma)
            for strip, mx, my in _remap_grid(out.shape, checkpoint, t, curve):
                adjusted = cv2.remap(src, mx, my, cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
                if sigma:
                    adjusted -= src[strip]
                    adjusted += out[strip, :, channel]
                np.maximum(adjusted, 0., out=out[strip, :, channel])
            del src
    return out


def warp(doc, rgb, alpha, p, checkpoint=None, *, linear=False):
    """Apply the inverse distortion map after source-space edits, before crop.

    The same geometry with linear interpolation projects masks and coordinates.
    """
    strength = float(p.get("lens_distortion", 0)) * .01
    if not strength:
        return rgb, alpha
    coeff = _require(doc, p, "distortion")["distortion"]
    interp = cv2.INTER_LINEAR if linear else cv2.INTER_CUBIC
    out = np.empty_like(rgb)
    coverage = np.empty_like(alpha) if alpha is not None else None
    src = rgb if alpha is None or linear else rgb * alpha[..., None]
    for strip, mx, my in _remap_grid(rgb.shape, checkpoint, strength, coeff):
        tile = cv2.remap(src, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)
        if alpha is not None:
            a = cv2.remap(alpha, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)
            coverage[strip] = np.clip(a, 0., 1.)
            if not linear:
                tile /= np.maximum(a[..., None], 1.e-6)
                tile[a < 1.e-6] = 0.
        np.clip(tile, 0., 1., out=out[strip])
    return out, coverage
