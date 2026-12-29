"""Source-only measurements shared by the studio, portrait and hair planners.

Segmentation owns the confidence maps. This cache stores only small numbers,
never another set of pixels, a document, slider values or a proposed edit.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import Lock

import cv2
import numpy as np

from . import model_runtime, segmentation


# "accessory" includes the segmenter's catch-all / other category.
REGIONS = ("background", "hair", "body_skin", "face_skin", "clothing", "accessory")
_legacy = {"background": "bg", "clothing": "fabric", "hair": "hair"}
_cache = OrderedDict()
_lock = Lock()


def clear():
    with _lock:
        _cache.clear()


model_runtime.register_close(clear)


def brightness(samples):
    """Median and upper-decile luminance in display sRGB, before any edits."""
    mid, peak = np.percentile(samples, (50, 90))
    return float(mid), float(peak)


def scene_stats(doc):
    """Return a flat, caller-owned report. Coverage excludes uncertain pixels.

    Preserve the older bg/fabric/skin/hair readings used for scene grading.
    Skin is the combined confidence of face and body, not a sum of areas.
    """
    image = model_runtime.analysis_image(doc, segmentation.EDGE)
    key = (doc.source_hash, image.shape[:2], bool(doc.metadata.get("preview_only")))
    cacheable = len(doc.source_hash) == 64
    if cacheable:
        with _lock:
            if key in _cache:
                _cache.move_to_end(key)
                return _cache[key].copy()
    try:
        stack, lum = segmentation._semantic(doc)
    except ValueError as exc:
        # An invalid confidence stack must not abort exposure or skin edits.
        raise RuntimeError(str(exc)) from exc
    r, g, b = cv2.split(image)
    chroma = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
    values = {}

    def measure(name, confidence):
        zone = confidence > 172
        count = np.count_nonzero(zone)
        values[name + "_coverage"] = count / zone.size
        if count >= 40:
            sample, y = chroma[zone], lum[zone]
            values[name + "_median"], values[name + "_p90"] = brightness(y)
            values[name + "_chroma"] = float(np.median(sample))
            if name == "clothing":
                values["white_fabric"] = float(np.mean((y > .56) & (sample < .19)))
        if name in _legacy or name == "skin":
            old = _legacy.get(name, name)
            values[old + "_area"] = values[name + "_coverage"]
            if old != name and count >= 40:
                for suffix in ("_median", "_p90", "_chroma"):
                    values[old + suffix] = values[name + suffix]

    for channel, region in enumerate(REGIONS):
        measure(region, stack[..., channel])
    measure("skin", cv2.add(stack[..., 2], stack[..., 3]))
    if cacheable:
        with _lock:
            _cache[key] = values.copy()
            _cache.move_to_end(key)
            while len(_cache) > 16:
                _cache.popitem(last=False)
    return values


def face_regions(doc):
    """Bounded semantic hints for a second look, never saved as faces."""
    try:
        confidence = segmentation._semantic(doc)[0][..., 3]
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        # The face detector can operate independently of the scene model.
        return []
    h, w = confidence.shape
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(np.uint8(confidence > 140))
    strong = np.bincount(labels[confidence > 185], minlength=len(boxes))
    candidates = []
    for i in np.argsort(-boxes[:, 4]):
        x, y, width, height, area = map(int, boxes[i])
        if area < max(80, .0015 * w * h):
            break
        if not i or strong[i] < .45 * area or area < .24 * width * height:
            continue
        if .38 < width / height < 1.75:
            candidates.append((x / w, y / h, width / w, height / h))
            if len(candidates) == 5:
                break
    return candidates
