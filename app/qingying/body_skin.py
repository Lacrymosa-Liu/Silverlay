"""Optional skin mask for body adjustments independent of face retouching.

Uses the bundled MediaPipe Selfie Multiclass model (body-skin / face-skin
classes). It is a coarse semantic estimate, not pixel-perfect matting:
  * find the selected connected component, with stricter limits if people touch;
  * the landmark face mask keeps priority; this mask only covers what lies
    outside it (neck, ears, arms, legs ...);
  * edges are refined with an image-guided filter to limit spill onto hair and
    clothes, and the user can inspect it with the existing mask overlay.
Only brightness and warmth are automatically mirrored by body_skin_sync.
Body-specific retouching and texture controls must be explicitly enabled.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "selfie_multiclass_256x256.tflite"
MANIFEST_PATH = MODEL_PATH.with_name("selfie_multiclass_manifest.json")
_FALLBACK_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
# Work resolution for the semantic pass: masks are resolution-independent so a
# 1800px preview and a full-size export produce the same normalized mask.
WORK_EDGE = 1024
BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHERS = range(6)

_segmenter: Any = None
_lock = threading.RLock()
_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_CACHE_ITEMS = 6


def _expected_sha() -> str:
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["sha256"]
    except Exception:
        return _FALLBACK_SHA256


def _get_segmenter() -> Any:
    global _segmenter
    if _segmenter is not None:
        return _segmenter
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"缺少身体皮肤分割模型：{MODEL_PATH}。请重新安装完整应用。")
    data = MODEL_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != _expected_sha():
        raise RuntimeError("身体皮肤分割模型校验失败，请重新安装完整应用。")
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("身体皮肤同步需要 MediaPipe 组件。") from exc
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=data,
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_confidence_masks=True, output_category_mask=False)
    _segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)
    from .model_runtime import register_close
    register_close(close)
    return _segmenter


def close() -> None:
    global _segmenter
    with _lock:
        if _segmenter is not None:
            _segmenter.close()
            _segmenter = None


def _segment(rgb_u8: np.ndarray) -> np.ndarray:
    import mediapipe as mp
    with _lock:
        result = _get_segmenter().segment(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8)))
    conf = np.stack([np.squeeze(np.asarray(c.numpy_view(), dtype=np.float32))
                     for c in result.confidence_masks], -1)
    if conf.shape[:2] != rgb_u8.shape[:2]:
        conf = cv2.resize(conf, (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    return conf


def _face_key(face: dict) -> str:
    pts = np.round(np.asarray(face["landmarks"], np.float64), 5)
    return hashlib.sha256(pts.tobytes()).hexdigest()[:24]


def normalized_body_mask(display_rgb: np.ndarray, face: dict, *, source_id: str = "") -> np.ndarray:
    """Body/ear/neck skin weight of the selected person, at WORK_EDGE scale.

    ``display_rgb`` is the *unedited* display-sRGB photo (any size). The result
    is cached per (source, face) so slider dragging never re-runs inference.
    """
    h, w = display_rgb.shape[:2]
    if not source_id:
        source_id = hashlib.sha256(np.ascontiguousarray(display_rgb)).hexdigest()
    key = f"{source_id}|{w}x{h}|{_face_key(face)}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    scale = min(1.0, WORK_EDGE / max(h, w))
    small = display_rgb if scale == 1 else cv2.resize(
        display_rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    u8 = np.clip(np.rint(np.clip(small, 0, 1) * 255), 0, 255).astype(np.uint8)
    sh, sw = u8.shape[:2]
    landmarks = np.asarray(face["landmarks"], np.float32) * [sw - 1, sh - 1]

    # Pass 1: whole frame, to find the selected person.
    conf = _segment(u8)
    person = (1.0 - conf[..., BACKGROUND]) > 0.5
    count, labels = cv2.connectedComponents(person.astype(np.uint8), connectivity=8)
    anchor = np.round(landmarks[[1, 4, 152, 10]]).astype(int)
    anchor[:, 0] = np.clip(anchor[:, 0], 0, sw - 1); anchor[:, 1] = np.clip(anchor[:, 1], 0, sh - 1)
    ids = [labels[y, x] for x, y in anchor if labels[y, x] > 0]
    if not ids:
        mask = np.zeros((sh, sw), np.float32)
    else:
        target = max(set(ids), key=ids.count)
        mine = labels == target
        # Pass 2: re-segment a crop around this person for more detail.
        ys, xs = np.nonzero(mine)
        pad = int(0.08 * max(sh, sw))
        x0, x1 = max(0, xs.min() - pad), min(sw, xs.max() + pad + 1)
        y0, y1 = max(0, ys.min() - pad), min(sh, ys.max() + pad + 1)
        if (x0, y0, x1, y1) != (0, 0, sw, sh):
            crop_conf = _segment(np.ascontiguousarray(u8[y0:y1, x0:x1]))
            conf[y0:y1, x0:x1] = crop_conf
        mine = cv2.dilate(mine.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        # Keep genuine body skin even for raised hands. Face-class pixels
        # can help recover the jaw/neck hand-off and ears, but must not leak
        # through the gap between the landmark forehead and the hairline.
        from .skin_guard import ramp
        vertical = landmarks[152] - landmarks[10]
        length = max(1., float(np.linalg.norm(vertical)))
        vertical /= length
        yy, xx = np.ogrid[:sh, :sw]
        dx = xx.astype(np.float32) - float(landmarks[152, 0])
        dy = yy.astype(np.float32) - float(landmarks[152, 1])
        depth = (float(vertical[0]) * dx + float(vertical[1]) * dy) / length
        lateral = np.abs(float(vertical[1]) * dx - float(vertical[0]) * dy) / length
        neck = ramp(depth, -.19, .015)
        ears = ramp(lateral, .28, .45) * ramp(depth, -.65, -.42)
        face_extra = conf[..., FACE_SKIN] * np.maximum(neck, ears)
        skin = np.maximum(conf[..., BODY_SKIN], face_extra)
        blockers = np.maximum(np.maximum(conf[..., HAIR], conf[..., CLOTHES]), conf[..., OTHERS])
        weight = np.clip((skin - 0.42) / 0.42, 0, 1) * (1 - np.clip((blockers - 0.24) / 0.38, 0, 1))
        weight[~mine] = 0
        # Edge-aware refinement guided by the photo, then drop speckles.
        guide = cv2.cvtColor(np.clip(small, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
            weight = cv2.ximgproc.guidedFilter(guide, weight.astype(np.float32),
                                               max(2, round(0.006 * max(sh, sw))), 1e-3)
        weight = np.clip(weight, 0, 1)
        keep = (weight > 0.5).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
        min_area = 0.0008 * sh * sw
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                weight[lab == i] = 0
        mask = weight.astype(np.float32)
        mask[mask < .04] = 0.
    mask.flags.writeable = False
    with _lock:
        _cache[key] = mask
        while len(_cache) > _CACHE_ITEMS:
            _cache.popitem(last=False)
    return mask


def body_skin_mask(display_rgb: np.ndarray, face: dict, shape: tuple[int, int],
                   face_mask: np.ndarray | None, *, source_id: str = "") -> np.ndarray:
    """Body weight at ``shape`` that only covers what the face mask does not.

    face_weight + body_weight never exceeds 1, so applying the same tone shift
    with both weights cannot double-process the face or leave a seam.
    """
    base = normalized_body_mask(display_rgb, face, source_id=source_id)
    h, w = int(shape[0]), int(shape[1])
    mask = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR) if base.shape != (h, w) else base.copy()
    mask = np.clip(mask, 0, 1).astype(np.float32)
    if face_mask is not None:
        mask *= 1.0 - np.clip(np.asarray(face_mask, np.float32), 0, 1)
    mask[mask < 1e-4] = 0
    return mask
