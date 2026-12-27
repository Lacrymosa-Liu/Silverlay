"""Offline contact-sheet review. No destructive operations or identity matching.

All measurements refer to an unedited, oriented, display-sRGB preview. The
scores are comparative heuristics for nearby takes, not technical verdicts.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math
import os
import time

import cv2
import numpy as np

from . import catalog,engine

VERSION = 1
MAX_EDGE = 1152
FLAG_LABELS = {
    "possibly_closed": "疑似闭眼", "soft": "清晰度偏低", "dark": "画面偏暗",
    "bright": "画面偏亮", "clipped_high": "高光溢出", "clipped_low": "暗部堵塞",
    "noisy": "噪点较多", "high_iso": "高感光度，请复查噪点",
    "low_texture": "纹理不足", "small_preview": "预览过小",
    "read_error": "读取失败",
}
EYE_LABELS = {
    "open": "睁眼", "possibly_closed": "疑似闭眼", "uncertain": "无法确定",
    "multiple": "多人待查", "not_detected": "未定位", "disabled": "未分析",
    "unavailable": "模型不可用",
}


def _check(cancel):
    if cancel():
        raise engine.RenderCancelled("已停止选片分析")


def _unit(value):
    return max(0., min(1., float(value)))


def _region(mask, box):
    """Clip a float x/y bounding box in pixels to a half-open NumPy ROI."""
    x0, y0, x1, y1 = box
    h, w = mask.shape[:2]
    return (slice(max(0, int(y0)), min(h, math.ceil(y1))),
            slice(max(0, int(x0)), min(w, math.ceil(x1))))


def _face_regions(faces, gray):
    """Conservative two-eye cue. Single stills cannot establish a blink."""
    if len(faces) != 1:
        return ("multiple" if faces else "not_detected"), None, None
    h, w = gray.shape
    face = faces[0]
    x, y, width, height = np.asarray(face["bbox"]) * [w, h, w, h]
    if min(width, height) < 64 or width*height < .012*w*h:
        return "uncertain", None, None
    face_region = _region(gray, (x+.14*width, y+.18*height,
                                 x+.86*width, y+.85*height))
    points = np.asarray(face["landmarks"], np.float32)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2:
        return "uncertain", None, face_region
    p = points[:, :2] * [w, h]
    # Distances are in square pixels. The lid gap is projected onto the
    # normal to the line between eye corners, making camera roll harmless.
    def eye(a, b, pairs):
        vec = p[b] - p[a]
        width = float(np.linalg.norm(vec))
        normal = np.array([-vec[1], vec[0]]) / max(.01, width)
        gaps = [abs(float((p[top]-p[bottom]) @ normal)) for top, bottom in pairs]
        return width, (p[a]+p[b])*.5, float(np.median(gaps)) / max(.01, width)

    lw, left, lr = eye(33, 133, [(160, 144), (159, 145), (158, 153)])
    rw, right, rr = eye(362, 263, [(385, 380), (386, 374), (387, 373)])
    if min(lw, rw) < 13 or min(lw, rw) < max(lw, rw)*.70:
        return "uncertain", None, face_region
    axis = right-left
    span = float(np.linalg.norm(axis))
    nose_x = float((p[1]-left) @ axis) / max(1., span**2)
    nose_y = float((p[1]-left) @ [-axis[1], axis[0]]) / max(1., span**2)
    if (not .27 < nose_x < .73 or not .12 < nose_y < .95 or
            span < 1.55*max(lw, rw) or abs(axis[1]) > .52*span or
            np.min(p[[33, 133, 362, 263]]) < 2 or
            np.min(np.array([w, h])-p[[33, 133, 362, 263]]) < 2):
        return "uncertain", None, face_region
    pad = (lw+rw)*.5
    eyes = _region(gray, (left[0]-pad, min(left[1], right[1])-.70*pad,
                         right[0]+pad, max(left[1], right[1])+.60*pad))
    result = "uncertain"
    if max(lr, rr) < .125 and (lr+rr)*.5 < .105:
        result = "possibly_closed"
    elif min(lr, rr) > .185:
        result = "open"
    return result, eyes, face_region


def _exposure(values, portrait=False):
    # Ignore isolated highlights. For a portrait the background can be
    # pure white or black without implying a badly exposed subject.
    p10, p25, med, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90])
    low = float(np.mean(values <= 4))
    high = float(np.mean(values >= 251))
    under = _unit((108-p75)/83) * _unit((172-p90)/95)
    over = _unit((p25-174)/74) * _unit((p10-115)/100)
    allowance = .012 if portrait else .052
    clipping = _unit((high-allowance)/.28) + _unit((low-allowance)/.37)
    flags = []
    if under > .42:
        flags.append("dark")
    if over > .42:
        flags.append("bright")
    if high > allowance*2.15 and (portrait or med > 80):
        flags.append("clipped_high")
    if low > max(.075, allowance*3) and (portrait or med < 168):
        flags.append("clipped_low")
    score = max(0., 100-67*(under+over)-37*clipping-20*min(1.,low+high))
    return round(score, 1), round(float(med)/255, 4), round(low, 4), round(high, 4), flags


def _detail(gray, valid):
    """Edge width proxy with a noise estimate from smooth neighbourhoods."""
    if min(gray.shape) < 12 or int(valid.sum()) < 150:
        return None, 0.
    g = gray.astype(np.float32, copy=False)
    base = cv2.GaussianBlur(g, (0, 0), 1.95)
    def magnitude(a):
        return cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125),
                             cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125))
    broad = magnitude(base)
    flat = valid & (broad < 2.6) & (g > 14) & (g < 247)
    noise = 0.
    if int(flat.sum()) > 100:
        kernel = np.asarray([[1,-2,1],[-2,4,-2],[1,-2,1]],np.float32) / 6
        residual = cv2.filter2D(g, cv2.CV_32F, kernel)
        noise = float(np.median(np.abs(residual[flat]))) * 1.4826
    # Compare corresponding *coherent* gradients. A high Laplacian variance
    # by itself would reward noise, JPEG ringing and busy backgrounds.
    cutoff = max(2.1, noise*.35, float(np.percentile(broad[valid], 88)))
    edges = valid & (broad >= cutoff)
    if int(edges.sum()) < max(40, int(valid.sum()*.001)):
        return None, round(noise, 2)
    fine = magnitude(cv2.GaussianBlur(g, (5, 5), .68))
    # A 3px support permits a narrow edge and a wider edge to have slightly
    # different centres. Use a robust quantile rather than one bright pixel.
    tight = cv2.dilate(fine, np.ones((3,3), np.uint8))
    wide = cv2.dilate(broad, np.ones((3,3), np.uint8))
    ratio = float(np.percentile(tight[edges] / np.maximum(wide[edges], 1), 60))
    ratio -= min(.25, noise*.013)
    # A hard upper clamp tied every crisp outdoor frame in a bracket.
    # Keep discriminating among narrow edges without letting them dominate.
    sharpness = 100*(1-math.exp(-1.4*max(0., ratio-1.025)))
    return round(sharpness, 1), round(noise, 2)


@dataclass
class _Signature:
    key: int
    aspect: float
    plane: np.ndarray
    color: np.ndarray
    spread: float
    folder: str


def _signature(rgb, gray, path):
    # A small, non-biometric, in-memory scene descriptor. Exclude the DCT
    # DC coefficient so bracketed exposures can still share a contact sheet.
    h, w = gray.shape
    plane = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(plane)[:8, :8].ravel()[1:]
    key = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "little")
    tiles = cv2.resize(rgb, (5, 5), interpolation=cv2.INTER_AREA).astype(np.float32)
    color = tiles-tiles.mean(axis=2, keepdims=True)
    spread = min(float(plane.std()), float(plane[2:-2, 2:-2].std()) * 1.75)
    return _Signature(key, w/h, plane, color, spread, os.path.normcase(str(path.parent)))


def _match(a, b):
    if a.folder != b.folder or abs(math.log(a.aspect/b.aspect)) > .045:
        return 0.
    faint = min(a.spread, b.spread) < 7
    if faint and (min(a.spread, b.spread) < 3 or max(a.spread, b.spread) < 14):
        return 0.
    distance = (a.key ^ b.key).bit_count()
    if distance > 22 or float(np.mean(np.abs(a.color-b.color))) > 21:
        return 0.
    # Allow small tracking/camera drift but require a strong spatial match.
    corr = float(cv2.matchTemplate(a.plane, b.plane[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED).max())
    # A severely underexposed bracket has low absolute variance. Accept it
    # only against a well-textured anchor with nearly identical structure.
    if faint and (distance > 6 or corr < .98):
        return 0.
    if corr < .865 or (distance > 14 and corr < .946):
        return 0.
    return corr - .003*distance


class _Groups:
    """Bounded recent-scene search plus a file-wide exact-preview index."""
    def __init__(self):
        self.recent = deque(maxlen=36)
        self.exact = {}
        self.rows = defaultdict(list)

    def add(self, row, rgb, gray, path):
        fingerprint = sha256(memoryview(np.ascontiguousarray(rgb))).digest()
        identity = (rgb.shape, fingerprint)
        match, row["same_preview"] = self.exact.get(identity, (None, None))
        if match is None:
            signature = _signature(rgb, gray, path)
            best = 0.
            for scene, anchor in reversed(self.recent):
                score = _match(signature, anchor)
                if score > best:
                    match, best = scene, score
            if match is None:
                match = len(self.rows)
                self.recent.append((match, signature))
            self.exact[identity] = match, row["path"]
        self.rows[match].append(row)

    def finish(self):
        groups = []
        for members in self.rows.values():
            if len(members) < 2:
                continue
            ordered = sorted(members, key=lambda r: -r["score"])
            ident = len(groups)+1
            for rank, row in enumerate(ordered, 1):
                row.update(group=ident, rank=rank)
            best = ordered[0]
            best["recommended"] = (best["sharpness"] is not None and best["sharpness"] >= 27
                                    and best["exposure"] >= 43 and best["score"] >= 48
                                    and best["eyes"] != "possibly_closed"
                                    and "small_preview" not in best["flags"])
            groups.append({"id": ident, "paths": [r["path"] for r in ordered],
                           "best": best["path"], "recommended": best["recommended"],
                           "close_call": best["score"]-ordered[1]["score"] < 2.0})
        return groups


def _measure(row, image, faces, metadata):
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    valid = np.ones(gray.shape, np.uint8)
    if "A" in image.getbands():
        valid = (np.asarray(image.getchannel("A")) >= 150).astype(np.uint8)
        gray = np.where(valid, gray, 127).astype(np.uint8)
        rgb = np.where(valid[..., None], rgb, 127).astype(np.uint8)
        valid = cv2.erode(valid, np.ones((7,7), np.uint8))
    valid = valid.astype(bool)
    h,w = gray.shape
    if min(h,w) < 8 or int(valid.sum()) < 64:
        raise ValueError("预览太小或有效像素不足")
    eyes, eye_region, face_region = _face_regions(faces, gray)
    if row["eyes"] not in ("disabled", "unavailable"):
        row["eyes"] = eyes
        row["face_count"] = len(faces)
    centre = _region(gray, (.08*w, .08*h, .92*w, .92*h))
    if face_region is not None and valid[face_region].sum() < 120:
        face_region = eye_region = None
        row["eyes"] = "uncertain"
    region = face_region or centre
    use = gray[region][valid[region]]
    if use.size < 64:
        use = gray[valid]
    exp, mid, lo, hi, flags = _exposure(use, face_region is not None)
    region = eye_region or face_region or centre
    focus, noise = _detail(gray[region], valid[region])
    area = "eyes" if eye_region else "face" if face_region else "frame"
    if focus is None and face_region is None:
        focus, noise = _detail(gray, valid)
    if focus is None:
        flags.append("low_texture")
    elif focus < 26:
        flags.append("soft")
    if max(h,w) < 320:
        flags.append("small_preview")
    if noise > 7:
        flags.append("noisy")
    iso = float(metadata.get("iso_speed") or 0)
    iso = round(iso) if math.isfinite(iso) and 0 < iso < 1e8 else None
    if iso and iso >= 6400:
        flags.append("high_iso")
    # A RAW's embedded JPEG may hide considerable noise. ISO is only a
    # weak tie-breaker, never a direct measurement of signal-to-noise ratio.
    iso_cost = min(6., 2*math.log2(iso/3200)) if iso and iso >= 6400 else 0.
    if row["eyes"] == "possibly_closed":
        flags.append("possibly_closed")
    detail = 32 if focus is None else focus
    score = (detail * .67 + exp * .33 - min(25., max(0.,noise-2)*1.8)
             - iso_cost - 20*("possibly_closed" in flags) - 12*("small_preview" in flags))
    row.update(sharpness=focus, exposure=exp, brightness=mid, clipped_low=lo, clipped_high=hi,
               score=round(max(0.,score),1), flags=flags, focus_area=area, noise=noise,
               exposure_area="face" if face_region is not None else "frame",
               iso_speed=iso, raw=bool(metadata.get("raw")), preview=[w,h])
    return rgb, gray


def analyze(paths, *, hashes=None, unverified=(), stamps=None, detect_people=True,
            cancel=lambda: False, progress=None):
    """Review ordered file paths and return JSON-safe, per-file suggestions.

    Optional hashes map absolute paths to saved SHA-256 digests. The callback
    receives (processed, total, absolute_path). No files or project state are
    written. Individual failures leave a reviewable row in the original order.
    """
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise ValueError("请选择一组照片路径")
    paths = list(paths)
    if not paths:
        raise ValueError("请选择需要分析的照片")
    hashes = hashes or {}
    stamps = stamps or {}
    rows, warnings = [], []
    groups = _Groups()
    start = time.monotonic()
    available = detect_people
    for number, original in enumerate(paths, 1):
        _check(cancel)
        path = Path(original).expanduser().absolute()
        row = dict(path=str(path), group=None, rank=None, score=None, sharpness=None, exposure=None,
                   eyes="not_detected" if detect_people else "disabled", face_count=None, flags=[],
                   recommended=False, error="")
        try:
            expected = hashes.get(str(path)) or hashes.get(path)
            if str(path) in unverified:
                raise ValueError(catalog.UNVERIFIED_SOURCE)
            stat = path.stat()
            if not expected and str(path) in stamps and stamps[str(path)]!=catalog.file_stamp(stat):
                raise ValueError(catalog.UNVERIFIED_SOURCE)
            if expected and engine.hash_file(path) != expected:
                raise ValueError("原片内容已变化，请核对或重新关联")
            _check(cancel)
            metadata = {}
            image = engine.load_thumbnail(path, max_edge=MAX_EDGE, metadata=metadata)
            _check(cancel)
            faces = []
            if available:
                from .portrait import detect_faces
                try:
                    faces = detect_faces(np.asarray(image.convert("RGB"),np.float32)/255.)
                except (RuntimeError, ValueError, OSError) as exc:
                    warnings.append("人眼检测不可用，仍分析清晰度和曝光。"+str(exc))
                    available = False
            if detect_people and not available:
                row["eyes"] = "unavailable"
            _check(cancel)
            rgb, gray = _measure(row, image, faces, metadata)
            final = path.stat()
            if catalog.file_stamp(stat)!=catalog.file_stamp(final):
                raise ValueError("读取期间原片发生变化，请重新分析")
            groups.add(row, rgb, gray, path)
            row["stamp"] = [stat.st_size, stat.st_mtime_ns]
        except engine.RenderCancelled:
            raise
        except Exception as exc:
            row.update(error=str(exc) or type(exc).__name__, flags=["read_error"], score=None,
                       sharpness=None, exposure=None)
        rows.append(row)
        if progress:
            progress(number, len(paths), str(path))
    _check(cancel)
    return {"version":VERSION, "rows":rows, "groups":groups.finish(), "warnings":warnings,
            "seconds":round(time.monotonic()-start, 3)}
