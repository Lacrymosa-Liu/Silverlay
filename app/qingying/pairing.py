"""Conservative, read-only pairing of camera RAW and companion JPEG files.

Names propose candidates. A pair additionally requires matching camera,
capture time, exposure evidence and image content. Neither directories nor
the catalogue are changed by scanning. Edits remain individual throughout.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image

from . import catalog, engine, photo_io

_JPEG = {".jpg", ".jpeg"}


@dataclass(frozen=True, slots=True)
class Pair:
    raw: str
    jpeg: str
    raw_stamp: tuple
    jpeg_stamp: tuple
    scene: float
    edges: float

    def other(self, path):
        if path == self.raw:
            return self.jpeg
        if path == self.jpeg:
            return self.raw
        raise ValueError("该照片不属于这一组")

    def current(self):
        try:
            return _stamp(self.raw) == self.raw_stamp and _stamp(self.jpeg) == self.jpeg_stamp
        except OSError:
            return False


@dataclass(frozen=True, slots=True)
class Issue:
    paths: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class Report:
    pairs: tuple[Pair, ...] = ()
    issues: tuple[Issue, ...] = ()


def _stamp(path):
    return catalog.file_stamp(os.stat(path))


def candidates(paths):
    """Only pair files explicitly present in the imported catalogue."""
    groups = {}
    for path in paths:
        src = Path(path)
        suffix = src.suffix.lower()
        if suffix in engine.RAW_EXTENSIONS:
            side = 0
        elif suffix in _JPEG:
            side = 1
        else:
            continue
        folder = os.path.normcase(str(src.parent))
        key = (folder, unicodedata.normalize("NFC", src.stem).casefold())
        groups.setdefault(key, ([], []))[side].append(str(src))
    return [(raw, jpeg) for raw, jpeg in groups.values() if raw and jpeg]


def _name(value, brand=""):
    if not isinstance(value, str):
        return ""
    s = unicodedata.normalize("NFKC", value).casefold().strip().removeprefix(brand)
    s = re.sub(r"(?<=\d)\.0(?=\D|$)", "", s)
    return re.sub(r"[\s\-/]", "", s)


def _fingerprint(image, meta, orientation=0):
    if image.format != "JPEG":
        raise ValueError("文件没有可核对的 JPEG 画面")
    exif = image.getexif()
    details = exif.get_ifd(0x8769) if 0x8769 in exif else {}
    fraction = details.get(37521) or exif.get(37521)
    if isinstance(fraction, str) and fraction.strip().isdigit():
        meta["subsecond"] = fraction.strip().rstrip("0") or "0"
    image_id = details.get(42016) or exif.get(42016)
    if isinstance(image_id, str) and re.fullmatch("[a-fA-F0-9]{32}", image_id.strip()):
        # Use the image identifier only to veto mismatches. Never retain it in
        # the catalog, serialized reports or the application's metadata.
        meta["image_id"] = image_id.strip().lower()
    raster = photo_io._thumbnail_image(image, 480, orientation)
    if min(raster.size) < 128:
        raise ValueError("预览太小，无法可靠核对画面")
    size = (192, 128) if raster.width >= raster.height else (128, 192)
    gray = np.asarray(raster.convert("L").resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    return meta, raster.width/raster.height, gray


def _inspect(path, is_raw):
    if is_raw:
        import rawpy
        with engine._open_raw(Path(path), rawpy) as raw:
            sizes = engine._raw_sizes(raw)
            thumb = raw.extract_thumb()
            if thumb.format != rawpy.ThumbFormat.JPEG:
                raise ValueError("RAW 原片缺少可核对的内嵌 JPEG")
            meta = photo_io.raw_camera_metadata(raw, rawpy, thumb=thumb)
            with Image.open(io.BytesIO(thumb.data)) as image:
                return _fingerprint(image, meta, getattr(sizes, "flip", 0))
    with Image.open(path) as image:
        return _fingerprint(image, photo_io.exif_metadata(image))


def _check_capture(a, b):
    brand = _name(a.get("camera_make"))
    model = _name(a.get("camera_model"), brand)
    if not brand or not model or not b.get("camera_make") or not b.get("camera_model"):
        raise ValueError("缺少机身信息")
    if _name(b["camera_make"]) != brand or _name(b["camera_model"], brand) != model:
        raise ValueError("相机厂商或型号不一致")
    if not a.get("captured_at") or not b.get("captured_at"):
        raise ValueError("缺少拍摄时间")
    if (a["captured_at"] != b["captured_at"] or
            (a.get("subsecond") and b.get("subsecond") and a["subsecond"] != b["subsecond"])):
        raise ValueError("拍摄时间不一致")
    if a.get("image_id") and b.get("image_id") and a["image_id"] != b["image_id"]:
        raise ValueError("拍摄图像标识不一致")
    if (a.get("lens_model") and b.get("lens_model") and
            _name(a["lens_model"], brand) != _name(b["lens_model"], brand)):
        raise ValueError("镜头型号不一致")
    compared = 0
    for key in ("iso_speed", "shutter_speed", "aperture", "focal_length"):
        if not a.get(key) or not b.get(key):
            continue
        compared += 1
        if not math.isclose(float(a[key]), float(b[key]), rel_tol=.015):
            raise ValueError("感光度、快门、光圈或焦距不一致")
    if compared < 2:
        raise ValueError("不足两项可交叉核对的拍摄参数")


def _correlation(a, b):
    x, y = a.ravel(), b.ravel()
    scale = float(np.linalg.norm(x)) * float(np.linalg.norm(y))
    return float(np.clip((x @ y) / scale, -1., 1.)) if scale > 1.e-4 else 0.


def _check_scene(a, b):
    if a.shape != b.shape:
        raise ValueError("照片方向或宽高比不一致")
    sigma_a, sigma_b = float(a.std()), float(b.std())
    if min(sigma_a, sigma_b) < 3.:
        raise ValueError("画面信息太少，无法区分同名照片")
    x, y = (a - a.mean()) / sigma_a, (b - b.mean()) / sigma_b
    scene = _correlation(x, y)

    def gradients(image):
        return np.stack((cv2.Sobel(image, cv2.CV_32F, 1, 0),
                         cv2.Sobel(image, cv2.CV_32F, 0, 1)))
    edges = _correlation(gradients(a), gradients(b))
    if scene < .996 or edges < .985:
        raise ValueError("画面构图或轮廓不一致")
    # A tripod burst can have almost identical global correlation while a
    # subject moves through just one or two tiles. Reject ambiguous matches.
    grid = (16, 12) if a.shape[1] >= a.shape[0] else (12, 16)
    if cv2.resize(np.abs(x-y), grid, interpolation=cv2.INTER_AREA).max() > .145:
        raise ValueError("画面局部细节不一致，可能为相邻帧")
    return scene, edges


def verify(raw, jpeg, hashes, *, unverified=(), stamps=None):
    start = (_stamp(raw), _stamp(jpeg))
    for p,stamp in zip((raw,jpeg),start):
        digest = hashes.get(p)
        if p in unverified or (not digest and stamps and p in stamps and stamps[p]!=stamp):
            raise ValueError(catalog.UNVERIFIED_SOURCE)
        if digest and engine.hash_file(p) != digest:
            raise ValueError("文件与项目指纹不一致")
    info_a, ratio_a, a = _inspect(raw, True)
    info_b, ratio_b, b = _inspect(jpeg, False)
    _check_capture(info_a, info_b)
    if not math.isclose(ratio_a, ratio_b, rel_tol=.025):
        raise ValueError("照片方向或宽高比不一致")
    scene, edges = _check_scene(a, b)
    pair = Pair(raw, jpeg, start[0], start[1], scene, edges)
    if not pair.current():
        raise ValueError("文件在核对期间发生变化")
    return pair


def scan_steps(paths, hashes=None, *, unverified=(), stamps=None):
    """Yield after each group so the thumbnail queue can run between chunks."""
    groups = candidates(paths)
    pairs, issues = [], []
    hashes = hashes or {}
    for index, (raws, jpegs) in enumerate(groups):
        if len(raws) != 1 or len(jpegs) != 1:
            issues.append(Issue(tuple(raws + jpegs), "同目录存在多个同名 RAW 或 JPEG"))
        else:
            try:
                pairs.append(verify(raws[0], jpegs[0], hashes,unverified=unverified,stamps=stamps))
            except ValueError as exc:
                issues.append(Issue((raws[0], jpegs[0]), str(exc)[:160]))
            except Exception:
                issues.append(Issue((raws[0], jpegs[0]), "无法核对内嵌预览或文件已移动"))
        yield index + 1, len(groups)
    return Report(tuple(pairs), tuple(issues))


def scan(paths, hashes=None, *, cancel=lambda: False, progress=None):
    """Skip ambiguous groups, damaged media and mismatches independently."""
    steps = scan_steps(paths, hashes)
    while not cancel():
        try:
            step = next(steps)
        except StopIteration as result:
            return result.value
        if progress:
            progress(*step)
    return None


def lookup(pairs):
    return {p: pair for pair in pairs for p in (pair.raw, pair.jpeg)}


def project(paths, index, preference="raw", overrides=None, expanded=None):
    """Choose at most one *already present* file per confirmed pair.

    A filtered result containing only the JPEG must never turn into a hidden
    RAW. Neither input order nor membership is otherwise changed.
    """
    if preference not in ("raw", "jpeg", "both"):
        raise ValueError("配对显示方式无效")
    if not index or preference == "both":
        return list(paths)
    members = set(paths)
    overrides = overrides or {}
    selected = []
    for path in paths:
        pair = index.get(path)
        if pair and pair.raw != expanded and pair.other(path) in members:
            preferred = overrides.get(pair.raw)
            if preferred not in (pair.raw, pair.jpeg):
                preferred = pair.raw if preference == "raw" else pair.jpeg
            if preferred != path:
                continue
        selected.append(path)
    return selected
