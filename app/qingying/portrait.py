"""Offline portrait masks and restrained, non-generative float32 retouching.

All coordinates refer to the EXIF-oriented image. Input/output color is display
sRGB, normalized to 0..1; detection alone uses a disposable 8-bit proxy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np


MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
_detector: Any = None
_detector_lock = threading.RLock()

_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
         397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
         172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
_LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158,
             159, 160, 161, 246]
_RIGHT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384,
              385, 386, 387, 388, 466]
_LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
_RIGHT_BROW = [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]
_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270,
         269, 267, 0, 37, 39, 40, 185]
_LOWER_NOSE = [98, 97, 2, 326, 327, 4]
_NOSTRILS = ([218,237,44,238,60,59,219], [438,457,274,458,290,289,439])


def _skin_exclusions(points, precise):
    common = (_LEFT_EYE, _RIGHT_EYE, _LEFT_BROW, _RIGHT_BROW, _LIPS)
    if precise:
        # Keep the tip and the wings available for specular correction.
        # Fall back conservatively for old, degenerate or profile meshes.
        width = max(1., float(np.linalg.norm(points[234] - points[454])))
        left,right = (points[ids] for ids in _NOSTRILS)
        distance = np.linalg.norm(left.mean(0)-right.mean(0)) / width
        if (.063 < distance < .32 and all(.014*width < np.ptp(part,axis=0).max() < .19*width
                                         for part in (left,right))):
            return (*common, *_NOSTRILS)
    return (*common, _LOWER_NOSE)


def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 1:
        raise ValueError("人像处理需要 H×W×3 的 RGB 图片。")
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return arr


def _close_detector() -> None:
    global _detector
    with _detector_lock:
        if _detector is not None:
            _detector.close()
            _detector = None


def close_models() -> None:
    """Call once after renderer workers have stopped (GUI, CLI or stdio MCP)."""
    from .model_runtime import close_all
    close_all()


def _get_detector() -> Any:
    global _detector
    if _detector is not None:
        return _detector
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"缺少离线人像模型：{MODEL_PATH}。请重新安装完整应用。")
    model_bytes = MODEL_PATH.read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError("离线人像模型校验失败，请重新安装完整应用。")
    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("人像定位组件未安装：需要 MediaPipe。") from exc
    try:
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                # MediaPipe's native filename reader fails on some Windows
                # non-ASCII paths. Python reads Unicode paths correctly; pass
                # the same hash-verified model bytes across the ABI instead.
                model_asset_buffer=model_bytes,
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=5,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        _detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        from .model_runtime import register_close
        register_close(_close_detector)
    except Exception as exc:
        raise RuntimeError(f"离线人像模型无法启动：{exc}") from exc
    return _detector


def _same_anchors(first, second, dimensions):
    """Two boxes can overlap on close sitters. Check the features too."""
    anchors = [33, 133, 263, 362, 1, 61, 291, 17]
    a, b = (np.asarray(f["landmarks"], np.float32)[anchors] * dimensions
            for f in (first, second))
    scale = min(np.linalg.norm(p[0]-p[2]) for p in (a, b))
    gap = np.linalg.norm(a-b, axis=1)
    return scale > 0 and np.median(gap) < .10 * scale and gap.max() < .23 * scale


def _iris_outside_mesh(points):
    """Reject a second person's iris estimate attached to this face."""
    core = points[:468]
    low, high = core.min(axis=0), core.max(axis=0)
    margin = .10 * (high-low)
    iris = points[[468, 473]]
    return bool(np.any((iris < low-margin) | (iris > high+margin)))


def detect_faces(rgb: np.ndarray, *, face_regions=()) -> list[dict[str, Any]]:
    """Return detected faces ordered largest first; no identity recognition.

    ``face_count`` is the number found, up to five, not a guaranteed crowd count.
    Landmarks and the bounding box are normalized to the oriented input image.
    If the whole frame finds none, five overlapping crops help with small faces.
    They use the same actual model, never synthesized or inferred landmarks.
    """
    arr = _validate_rgb(rgb)
    height, width = arr.shape[:2]
    scale = min(1.0, 1280.0 / max(height, width))
    if scale < 1.0:
        arr = cv2.resize(arr, (max(1, round(width * scale)),
                               max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    proxy = np.ascontiguousarray(np.rint(np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8))
    proxy_h, proxy_w = proxy.shape[:2]

    def decode(result, bounds):
        x0, y0, x1, y1 = bounds
        found = []
        for points in result.face_landmarks:
            landmarks = np.array([[point.x, point.y] for point in points], dtype=np.float32)
            if landmarks.size == 0 or not np.all(np.isfinite(landmarks)):
                continue
            if len(landmarks) == 478 and _iris_outside_mesh(landmarks):
                continue
            # Keep this transient flag out of serialized face records.
            cut = bool((x0 > 0 and landmarks[:, 0].min() < .012)
                       or (y0 > 0 and landmarks[:, 1].min() < .012)
                       or (x1 < proxy_w and landmarks[:, 0].max() > .988)
                       or (y1 < proxy_h and landmarks[:, 1].max() > .988))
            # Map from the exact integer crop, not rounded normalized bounds.
            landmarks *= [(x1-x0)/proxy_w, (y1-y0)/proxy_h]
            landmarks += [x0/proxy_w, y0/proxy_h]
            landmarks = np.clip(landmarks, 0.0, 1.0)
            low, high = landmarks.min(axis=0), landmarks.max(axis=0)
            size = high-low
            if min(size) <= 0:
                continue
            face = {"landmarks": landmarks.tolist(),
                    "bbox": [float(low[0]), float(low[1]), float(size[0]), float(size[1])],
                    "face_count": 0, "_crop_edge": cut}
            if len(landmarks) == 478 and any(
                    len(other["landmarks"]) == 478 and same_face(face, other)
                    and _same_anchors(face, other, (proxy_w, proxy_h)) for other in found):
                continue
            found.append(face)
        return found

    def same_face(first, second):
        a, b = first["bbox"], second["bbox"]
        overlap = max(0.0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0])) * max(
            0.0, min(a[1]+a[3], b[1]+b[3])-max(a[1], b[1]))
        area_a, area_b = a[2]*a[3], b[2]*b[3]
        return overlap / max(area_a+area_b-overlap, 1e-9) > 0.35 or (
            overlap / max(min(area_a, area_b), 1e-9) > 0.75)

    with _detector_lock:
        detector = _get_detector()
        import mediapipe as mp
        try:
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=proxy))
            faces = decode(result, (0, 0, proxy_w, proxy_h))
            # A wall-clock race in the five primary tiles could lose the same
            # sitter on a busy machine. Only optional group expansion may
            # time out. The primary pass has a fixed call budget instead.
            group_deadline = time.monotonic() + 2.0
            if not faces and min(proxy_h, proxy_w) >= 96:
                # Center first avoids a crop edge crossing a centered subject.
                # Then four 65% tiles cover the corners with generous overlap.
                # Keep the historical six-call path on small previews.
                crops = [(.25, .25, .75, .75), (0, 0, .65, .65),
                         (.35, 0, 1, .65), (0, .35, .65, 1), (.35, .35, 1, 1)]
                for bounds in crops:
                    box = tuple(round(v*s) for v, s in zip(bounds, (proxy_w, proxy_h, proxy_w, proxy_h)))
                    x0, y0, x1, y1 = box
                    tile = np.ascontiguousarray(proxy[y0:y1, x0:x1])
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=tile))
                    for candidate in decode(result, box):
                        if not any(same_face(candidate, other) for other in faces):
                            faces.append(candidate)
            # Long shots can contain several faces smaller than the full
            # frame detector's receptive field. A partial first detection is
            # not evidence that the group contains a single person.
            longest = max(proxy_h,proxy_w)
            if min(proxy_h,proxy_w)>=360 and longest>=640:
                def locate(box):
                    x0,y0,x1,y1 = box
                    tile = np.ascontiguousarray(proxy[y0:y1,x0:x1])
                    output = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=tile))
                    return decode(output,box)
                # At most five independent sitters, each verified in up to
                # three local crops. Never skip confirmation of a clipped ROI.
                if len(faces) > 5:
                    faces.sort(key=lambda f: f["bbox"][2]*f["bbox"][3], reverse=True)
                    del faces[5:]
                _refine_small_faces(faces,proxy_w,proxy_h,locate,same_face)
                spans = [max(f["bbox"][2]*proxy_w,f["bbox"][3]*proxy_h) for f in faces]
                group = len(faces) >= 2
                nearby = max(spans, default=0.) < .24*longest
                mixed = group and min(spans) < .22*longest and max(spans) < .45*longest
                if len(faces) < 5 and (nearby or mixed):
                    # Once a group is confirmed, a slow decode must not
                    # change the set of people receiving automatic edits.
                    # Keep speculative searches on the existing deadline.
                    deadline = None if group else group_deadline
                    if deadline is None or time.monotonic() < deadline:
                        _recover_group(faces,proxy_w,proxy_h,locate,same_face,deadline)
                if face_regions and len(faces) < 5:
                    _recover_regions(faces, face_regions, proxy_w, proxy_h, locate, same_face)
        except Exception as exc:
            raise RuntimeError(f"人像定位失败：{exc}") from exc
    faces = sorted(faces, key=lambda item: item["bbox"][2]*item["bbox"][3], reverse=True)[:5]
    for face in faces:
        face.pop("_crop_edge", None)
        face["face_count"] = len(faces)
    return faces


def _refine_small_faces(faces, width, height, locate, same_face, deadline=None):
    """Verify small detections when a tile can cut through the real forehead.

    A plausible mesh may extrapolate eyes onto a mouth at a crop edge. Agreeing
    low-error locations keep their exact coordinates. A substantial relocation
    requires two independently centred, unclipped local detections of the same
    face, neither of which may collide with another detected person.
    """
    dimensions = np.array([width, height], np.float32)
    anchors = [1, 4, 10, 33, 133, 152, 263, 362, 61, 291, 168, 234, 454, 159, 386, 17]
    def coordinates(face):
        return np.asarray(face["landmarks"], np.float32)[anchors]*dimensions
    def distance(a, b, span):
        return float(np.median(np.linalg.norm(a-b, axis=1))/span)

    verified = []
    for original in faces:
        x, y, w, h = np.asarray(original["bbox"])*[width, height, width, height]
        span = max(w, h)
        cut = original.get("_crop_edge", False)
        if len(original["landmarks"]) != 478 or not 20. <= span <= .21*max(width, height):
            verified.append(original)
            continue
        points = coordinates(original)
        candidates = []
        accepted = None
        seen = set()
        for zoom, offset in ((2.16, -.08), (2.68, .03), (3.34, -.18)):
            if deadline is not None and time.monotonic() >= deadline:
                break
            edge = min(width, height, max(96, round(span*zoom)))
            left = int(np.clip(round(x+.5*(w-edge)), 0, width-edge))
            top = int(np.clip(round(y+.5*(h-edge)+offset*span), 0, height-edge))
            box = (left, top, left+edge, top+edge)
            if box in seen:
                continue
            seen.add(box)
            options = []
            for face in locate(box):
                if len(face["landmarks"]) != 478 or face.get("_crop_edge"):
                    continue
                u, v, a, b = np.asarray(face["bbox"])*[width, height, width, height]
                if not .68*span <= max(a, b) <= 1.47*span:
                    continue
                if np.hypot(u+.5*a-x-.5*w, v+.5*b-y-.5*h) > .50*span:
                    continue
                if any(other is not original and same_face(face, other) for other in faces):
                    continue
                q = coordinates(face)
                options.append((distance(points, q, span), face, q))
            if len(options) != 1:
                continue
            error, face, q = options[0]
            if error <= .045:
                accepted = original
                break
            for prior, prior_points in candidates:
                if same_face(prior, face) and distance(q, prior_points, span) < .035:
                    accepted = prior if cut or error > .095 else original
                    break
            if accepted is not None:
                break
            candidates.append((face, q))
        # Unconfirmed extrapolation out of a clipped tile is unsafe. A
        # complete uncropped observation may still be valid for a profile.
        if accepted is None and not cut:
            accepted = original
        if accepted is not None and not any(same_face(accepted, item) for item in verified):
            verified.append(accepted)
    faces[:] = verified


def _confirm_group_mesh(face, width, height, locate, same_face, deadline, *, region=None, tight=False):
    """Require consistent eye, nose and mouth locations in a tighter crop.

    A small textured object can resemble a face to two overlapping wide tiles.
    A genuine recovered person should still show the same anatomical layout
    when most surrounding objects are removed. Never invent missing points.
    """
    x, y, w, h = np.asarray(face["bbox"])*[width, height, width, height]
    span = max(w, h)
    if span <= 0 or face.get("_crop_edge"):
        return False
    anchors = [33, 133, 263, 362, 1, 61, 291, 17, 152, 10, 234, 454]
    reference = np.asarray(face["landmarks"], np.float32)[anchors]
    # A profile mesh can omit the hidden cheek and shift the next crop.
    # Centre both checks on the source region if one was provided.
    if region is not None:
        x, y, w, h = np.asarray(region)*[width, height, width, height]
    seen = set()
    views = ((1.20, -.05), (1.20, .05)) if tight else ((1.93, 0.), (2.23, 0.))
    for zoom, offset in views:
        if deadline is not None and time.monotonic() >= deadline:
            break
        edge = min(width, height, max(56, round(zoom*max(w, h))))
        left = int(np.clip(round(x+.5*(w-edge)), 0, width-edge))
        top = int(np.clip(round(y+.5*(h-edge)+offset*max(w, h)), 0, height-edge))
        box = (left, top, left+edge, top+edge)
        if box in seen:
            continue
        seen.add(box)
        for other in locate(box):
            if len(other["landmarks"]) != 478 or other.get("_crop_edge") or not same_face(face, other):
                continue
            points = np.asarray(other["landmarks"], np.float32)[anchors]
            distances = np.linalg.norm((points-reference)*[width, height], axis=1)
            if np.median(distances) < span*.043 and np.percentile(distances, 90) < span*.081:
                return True
    return False


def _recover_regions(faces, regions, width, height, locate, same_face):
    """Confirm at most two unassigned face regions in two distinct crops.

    A profile can be visible to the scene model but missed in the full
    frame. Do not move or replace an existing mesh. The crop itself and
    a second view must independently support the same landmarks.
    """
    probes = 0
    for bounds in regions:
        if probes >= 2 or len(faces) >= 5:
            break
        region = {"bbox": bounds}
        if any(same_face(region, known) for known in faces):
            continue
        x, y, w, h = np.asarray(bounds) * [width, height, width, height]
        # On a close-up the search and both confirmation crops can all
        # collapse to the same short-edge square. Only in this otherwise
        # unconfirmable solo case, use a tighter view and shifted checks.
        tight = not faces and len(regions) == 1 and round(1.93 * max(w, h)) >= min(width, height)
        zoom = 1.25 if tight else 2.68
        edge = min(width, height, max(96, round(zoom * max(w, h))))
        left = int(np.clip(round(x + .5 * (w - edge)), 0, width - edge))
        top = int(np.clip(round(y + .5 * (h - edge)), 0, height - edge))
        box = (left, top, left + edge, top + edge)
        probes += 1
        for candidate in locate(box):
            if (len(candidate["landmarks"]) != 478 or candidate.get("_crop_edge")
                    or not same_face(region, candidate)
                    or any(same_face(candidate, known) for known in faces)):
                continue
            # With a clipped source a tight crop can be the original box.
            # Never count an identical crop twice as a confirmation.
            def independent(other):
                return () if other == box else locate(other)
            if _confirm_group_mesh(candidate, width, height, independent, same_face, None,
                                   region=bounds, tight=tight):
                faces.append(candidate)
            break


def _recover_group(faces,width,height,locate,same_face,deadline):
    """Confirm small group members in overlapping tiles, then recenter.

    Each additional face must be recovered in an independent view and
    pass a tight-crop mesh comparison. A tile touching an internal seam
    can nominate a location, never the final landmarks. Existing full-frame
    results always win overlapping detections.
    """
    longest = max(width,height)
    edge = min(width,height,round(.32*longest))
    def positions(size):
        count = max(1,int(np.ceil((size-edge)/(.625*edge))))
        return sorted(set(np.rint(np.linspace(0,size-edge,count+1)).astype(int).tolist()))
    # A square preview needs at most 5 x 5 tiles. Each additional
    # sitter needs one recentering and at most two local verifications.
    # Charge rejected candidates too. Never trust an unconfirmed mesh
    # just because the last allowed call returned a candidate.
    remaining = 25 + 3 * (5 - len(faces))

    def crowded():
        return (len(faces) >= 5 or remaining <= 0
                or (deadline is not None and time.monotonic() >= deadline))

    def sample(box):
        nonlocal remaining
        if crowded():
            return ()
        remaining -= 1
        return locate(box)

    def confirm(candidate):
        x, y, w, h = np.asarray(candidate["bbox"]) * [width, height, width, height]
        size = min(width, height, max(96, round(2.9 * max(w, h))))
        xx = int(np.clip(round(x + .5*(w-size)), 0, width-size))
        yy = int(np.clip(round(y + .5*(h-size)), 0, height-size))
        for refined in sample((xx, yy, xx+size, yy+size)):
            if (len(refined["landmarks"]) == 478 and same_face(candidate, refined)
                    and not any(same_face(refined, f) for f in faces)
                    and _confirm_group_mesh(refined, width, height, sample, same_face, deadline)):
                faces.append(refined)
                return

    boxes = [(x,y,x+edge,y+edge) for y in positions(height) for x in positions(width)]
    boxes.sort(key=lambda b:(b[0]+b[2]-width)**2 + (b[1]+b[3]-height)**2)
    seams = []
    for box in boxes:
        if crowded():
            break
        for candidate in sample(box):
            if crowded():
                return
            if (len(candidate["landmarks"]) != 478
                    or any(same_face(candidate, f) for f in faces)):
                continue
            w, h = np.asarray(candidate["bbox"][2:]) * [width, height]
            if min(w, h) < max(20., .019*longest):
                continue
            if candidate.get("_crop_edge"):
                if deadline is None and not any(same_face(candidate, f) for f in seams):
                    seams.append(candidate)
            else:
                confirm(candidate)
    # Give complete tiles priority. Use only the remaining calls for a
    # confirmed group member who straddles two otherwise useful tiles.
    for candidate in seams:
        if crowded():
            break
        if not any(same_face(candidate, f) for f in faces):
            confirm(candidate)


def detect_face(rgb: np.ndarray) -> dict[str, Any] | None:
    """Backward-compatible largest-face detection."""
    faces = detect_faces(rgb)
    return faces[0] if faces else None


def _stroke_mask(mask: np.ndarray, stroke: dict[str, Any]) -> None:
    height, width = mask.shape
    points = np.asarray(stroke.get("points", []), dtype=np.float32)
    if points.size == 0:
        return
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("蒙版笔画坐标不正确。")
    radius_norm = float(stroke.get("radius", 0.02))
    if not np.isfinite(radius_norm) or not 0.0 <= radius_norm <= 1.0:
        raise ValueError("蒙版画笔半径必须在 0 到 1 之间。")
    mode = stroke.get("mode", "add")
    if mode not in ("add", "erase"):
        raise ValueError("蒙版画笔模式必须是 add 或 erase。")
    if radius_norm == 0:
        return
    radius = max(1, int(round(radius_norm * width)))
    points = np.clip(points, 0.0, 1.0) * [max(1, width - 1), max(1, height - 1)]
    sigma = max(0.5, radius * 0.18)
    pad = radius + int(np.ceil(3 * sigma)) + 2
    x0 = max(0, int(np.floor(points[:, 0].min())) - pad)
    x1 = min(width, int(np.ceil(points[:, 0].max())) + pad + 1)
    y0 = max(0, int(np.floor(points[:, 1].min())) - pad)
    y1 = min(height, int(np.ceil(points[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    local = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    pts = np.rint(points - [x0, y0]).astype(np.int32)
    for point in pts:
        cv2.circle(local, tuple(point), radius, 1.0, -1)
    if len(pts) > 1:
        cv2.polylines(local, [pts], False, 1.0, 2 * radius)
    local = cv2.GaussianBlur(local, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    local[local < 1e-5] = 0.0
    target = mask[y0:y1, x0:x1]
    if mode == "add":
        target[:] = np.maximum(target, local)
    else:
        target *= 1.0 - local


def make_skin_mask(shape: tuple[int, int], face: dict[str, Any] | None,
                   strokes: list[dict[str, Any]] | None = None, *, bounded: bool = True,
                   precise: bool = False) -> np.ndarray:
    """Create a conservative feathered face mask, then apply brush edits.

    This is a landmark mask, not semantic skin segmentation. Hair, glasses and
    occlusions may require the visible add/erase brush. Radius is a fraction of
    image width. Brush edits are replayed in order and remain non-destructive.
    Studio masks rasterize the soft face guide at bounded resolution but
    retain exact full-size feature exclusions and replay every brush at the
    requested resolution. Set bounded=False for legacy recipe reproduction.
    """
    height, width = int(shape[0]), int(shape[1])
    if min(height, width) < 1:
        raise ValueError("蒙版尺寸必须大于 0。")
    mask = np.zeros((height, width), dtype=np.float32)
    if face is not None:
        points = np.asarray(face.get("landmarks", []), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 468:
            raise ValueError("人像关键点不完整，请重新检测人脸。")
        if not np.isfinite(points).all():
            raise ValueError("人像关键点包含无效坐标。")
        pixels = points * [max(1, width - 1), max(1, height - 1)]
        oval = pixels[_OVAL]
        face_width = max(1.0, float(np.ptp(oval[:, 0])))
        feather = max(0.7, face_width * 0.012)
        pad = int(np.ceil(4 * feather)) + 4
        x0 = max(0, int(np.floor(oval[:, 0].min())) - pad)
        x1 = min(width, int(np.ceil(oval[:, 0].max())) + pad + 1)
        y0 = max(0, int(np.floor(oval[:, 1].min())) - pad)
        y1 = min(height, int(np.ceil(oval[:, 1].max())) + pad + 1)
        if x1 > x0 and y1 > y0:
            h, w = y1-y0, x1-x0
            # Filtering an 8K silhouette with hundred-pixel kernels adds
            # several seconds without creating any additional coordinates.
            scale = min(1., 1180. / face_width, 1980. / max(h,w)) if bounded else 1.
            if scale > .85 or min(w,h) < 32:
                scale = 1.
            size = (max(1, round(w*scale)), max(1, round(h*scale)))
            local = np.zeros((size[1],size[0]), dtype=np.float32)
            exclusion = np.zeros_like(local)
            coords = pixels - [x0, y0]
            if scale < 1.:
                pts = np.rint((coords + .5) * [size[0]/w, size[1]/h] - .5).astype(np.int32)
                face_width *= scale
                feather = max(.7, feather * scale)
            else:
                pts = np.rint(coords).astype(np.int32)
            cv2.fillPoly(local, [pts[_OVAL]], 1.0)
            # Slightly inset the boundary to avoid spilling into hair/background.
            edge_radius = max(1, int(round(face_width * 0.006)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (2 * edge_radius + 1, 2 * edge_radius + 1))
            local = cv2.erode(local, kernel)
            exclusions = _skin_exclusions(pixels, precise)
            for indices in exclusions:
                cv2.fillConvexPoly(exclusion, cv2.convexHull(pts[indices]), 1.0)
            exclusion = cv2.dilate(exclusion, kernel)
            local = cv2.GaussianBlur(local, (0, 0), feather, borderType=cv2.BORDER_CONSTANT)
            soft_exclusion = cv2.GaussianBlur(exclusion, (0, 0), feather,
                                             borderType=cv2.BORDER_CONSTANT)
            local *= 1.0 - np.maximum(exclusion, soft_exclusion)
            np.clip(local, 0., 1., out=local)
            if scale < 1.:
                local = cv2.resize(local,(w,h),interpolation=cv2.INTER_LINEAR)
                full = np.rint(coords).astype(np.int32)
                for indices in exclusions:
                    cv2.fillConvexPoly(local, cv2.convexHull(full[indices]), 0.)
            local[local < 1e-5] = 0.0
            mask[y0:y1, x0:x1] = local
    for stroke in strokes or []:
        _stroke_mask(mask, stroke)
    return mask


def preview_skin_mask(doc, params: dict, state: dict, mask):
    """Effective texture mask for the UI. Never pass this back as the raw mask."""
    if mask is None:
        return None
    from .portrait_specs import EXTRA_BODY
    from .skin_guard import protected_masks
    face = state.get("face")
    others = [entry["face"] for entry in state.get("people", [])]
    tone, shown = protected_masks(doc, params, face, mask, protect_hair=not bool(state.get("strokes")), others=others)
    if face and (params.get("body_skin_sync") or any(params.get(k) for k in EXTRA_BODY)):
        from .body_retouch import body_mask
        body = body_mask(doc, face, np.maximum(mask,tone), state.get("strokes", []), others)
        shown = np.clip(shown + body, 0., 1.)
    return shown


def apply_skin(rgb_display: np.ndarray, mask: np.ndarray, smooth: float = 0.0,
               brighten: float = 0.0, *, detail: float = 60.0, version: int = 2) -> np.ndarray:
    """Retouch only masked pixels; zero settings are exactly identity.

    V2 separates uneven medium-scale tone from fine texture, with explicit
    texture retention. V1 remains available for exact legacy-recipe replay.
    Nonzero processing allocates filter intermediates only inside the mask ROI.
    """
    rgb = _validate_rgb(rgb_display)
    mask = np.asarray(mask, dtype=np.float32)
    if mask.shape != rgb.shape[:2] or not np.isfinite(mask).all():
        raise ValueError("皮肤蒙版尺寸不符或包含无效数值。")
    smooth = float(smooth)
    brighten = float(brighten)
    if not np.isfinite(detail) or not 0 <= detail <= 100 or type(version) is not int or version not in (1,2,3):
        raise ValueError("皮肤质感或处理版本无效。")
    if not np.isfinite([smooth, brighten]).all():
        raise ValueError("人像参数必须是有效数字。")
    smooth = float(np.clip(smooth, 0.0, 100.0)) / 100.0
    brighten = float(np.clip(brighten, 0.0, 100.0)) / 100.0
    if smooth == 0.0 and brighten == 0.0:
        return rgb.copy()
    positive = mask > 0
    rows = np.flatnonzero(np.any(positive, axis=1))
    cols = np.flatnonzero(np.any(positive, axis=0))
    if len(rows) == 0 or len(cols) == 0:
        return rgb.copy()
    span = max(16, min(int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)))
    radius = max(2, int(round(span * 0.018)))
    fine_sigma = max(0.6, span * 0.0025)
    pad = max(2 * radius + 2, int(np.ceil(4 * fine_sigma)))
    y0 = max(0, int(rows[0]) - pad)
    y1 = min(rgb.shape[0], int(rows[-1]) + pad + 1)
    x0 = max(0, int(cols[0]) - pad)
    x1 = min(rgb.shape[1], int(cols[-1]) + pad + 1)
    crop = rgb[y0:y1, x0:x1]
    local_mask = np.clip(mask[y0:y1, x0:x1], 0.0, 1.0)
    lum = (crop[..., 0] * 0.2126 + crop[..., 1] * 0.7152 + crop[..., 2] * 0.0722)
    target_lum = lum.copy()
    if smooth:
        if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "guidedFilter"):
            raise RuntimeError("缺少浮点磨皮组件：请安装 opencv-contrib-python。")
        base = cv2.GaussianBlur(lum, (0, 0), fine_sigma,
                                borderType=cv2.BORDER_REFLECT_101)
        smoothed_base = cv2.ximgproc.guidedFilter(base, base, radius, 0.0008 if version==1 else 0.003,
                                                 dDepth=cv2.CV_32F)
        shadow_guard = np.clip(lum / 0.12, 0.0, 1.0)
        if version==1:
            correction = np.clip(smoothed_base - base, -0.06, 0.06)
            target_lum += correction * (0.75 * smooth) * shadow_guard
        else:
            # Reduce uneven tone and pore/noise contrast independently. Broad
            # facial lighting survives the edge-aware base filter; no flat fill.
            medium = np.clip(smoothed_base-base,-.09,.09)
            fine = lum-base
            correction = medium*.95-fine*(1.-detail/100.)*.72
            if version == 3:
                # Preserve coherent thin structures (hair/contours) independently
                # of isotropic pore texture. This is not semantic hair detection.
                gx=cv2.Sobel(lum,cv2.CV_32F,1,0,ksize=3,scale=.125)
                gy=cv2.Sobel(lum,cv2.CV_32F,0,1,ksize=3,scale=.125)
                sigma=max(1.,span*.003)
                xx=cv2.GaussianBlur(gx*gx,(0,0),sigma)
                yy=cv2.GaussianBlur(gy*gy,(0,0),sigma)
                xy=cv2.GaussianBlur(gx*gy,(0,0),sigma)
                coherence=np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+1e-8)
                energy=np.sqrt(xx+yy)
                guard=np.clip((coherence-.45)/.4,0,1)*np.clip((energy-.006)/.020,0,1)
                correction*=1.-.9*guard
            target_lum += correction*smooth*shadow_guard
    if brighten:
        # Exposure-like midtone lift that tapers in deep shadows and highlights.
        weight = np.clip(4.0 * target_lum * (1.0 - target_lum), 0.0, 1.0)
        target_lum += 0.065 * brighten * weight
    ratio = np.divide(target_lum, np.maximum(lum, 1e-6))
    candidate = np.clip(crop * ratio[..., None], 0.0, 1.0)
    output = rgb.copy()
    destination = output[y0:y1, x0:x1]
    mixed = crop + (candidate - crop) * local_mask[..., None]
    # Explicit assignment only to positive mask pixels guarantees exact identity
    # outside the mask, including when floating-point roundoff is present.
    selected = local_mask > 0.0
    destination[selected] = mixed[selected]
    return output


def heal_spots(rgb: np.ndarray, spots: list[dict[str, Any]] | None = None) -> np.ndarray:
    """Float32 source-patch healing, with explicit editable source/target points.

    A spot is {target:[x,y], source:[x,y], radius:width_fraction, strength:0..1}.
    Nothing is automatically classified as a blemish. Operations replay in order.
    """
    image = _validate_rgb(rgb)
    if not spots:
        return image.copy()
    result = image.copy()
    height, width = image.shape[:2]
    for spot in spots:
        target = np.asarray(spot.get("target", []), dtype=np.float32)
        source = np.asarray(spot.get("source", []), dtype=np.float32)
        if target.shape != (2,) or source.shape != (2,) or not np.isfinite([target, source]).all():
            raise ValueError("修复点需要有效的目标和取样坐标。")
        radius_norm = float(spot.get("radius", 0.01))
        strength = float(spot.get("strength", 1.0))
        if not np.isfinite([radius_norm, strength]).all() or not 0 <= radius_norm <= 0.25:
            raise ValueError("修复半径必须在 0 到 0.25 之间。")
        strength = float(np.clip(strength, 0, 1))
        if radius_norm == 0 or strength == 0:
            continue
        tx, ty = np.clip(target, 0, 1) * [max(1, width - 1), max(1, height - 1)]
        sx, sy = np.clip(source, 0, 1) * [max(1, width - 1), max(1, height - 1)]
        radius = max(1.0, radius_norm * width)
        outer = 1.35 * radius
        x0, x1 = max(0, int(np.floor(tx - outer))), min(width, int(np.ceil(tx + outer)) + 1)
        y0, y1 = max(0, int(np.floor(ty - outer))), min(height, int(np.ceil(ty + outer)) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        distance = np.sqrt((xx - tx) ** 2 + (yy - ty) ** 2) / radius
        alpha = np.clip((1.0 - distance) / 0.35, 0, 1)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha) * strength
        source_patch = cv2.remap(result, xx + float(sx - tx), yy + float(sy - ty),
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        target_patch = result[y0:y1, x0:x1]
        ring = (distance >= 1.0) & (distance <= 1.3)
        if np.count_nonzero(ring) >= 8:
            # Match boundary color; transfer source texture without dark seams.
            offset = np.median(target_patch[ring] - source_patch[ring], axis=0)
            source_patch = np.clip(source_patch + offset, 0, 1)
        selected = alpha > 0
        target_patch[selected] += ((source_patch - target_patch) * alpha[..., None])[selected]
    return result
