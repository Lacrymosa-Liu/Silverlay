"""Opt-in, single-person body adjustments from an unedited source proxy."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
from threading import RLock

import numpy as np

from .model_runtime import analysis_image, register_close
from .portrait_specs import POSE_KEYS

MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_lite.task"
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
_lock = RLock()
_model = None
_cache: OrderedDict[tuple, tuple] = OrderedDict()


def close() -> None:
    global _model
    with _lock:
        if _model is not None:
            _model.close()
            _model = None
        _cache.clear()


def _detector():
    global _model
    if _model is not None:
        return _model
    if not MODEL_PATH.is_file():
        raise RuntimeError("缺少身体姿态模型 pose_landmarker_lite.task，请检查本地模型目录")
    data = MODEL_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("身体姿态模型内容校验未通过，请重新安装")
    try:
        import mediapipe as mp
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=data,
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            # A second pose is a veto, never a candidate for automatic edits.
            num_poses=2, min_pose_detection_confidence=.55,
            min_pose_presence_confidence=.6, output_segmentation_masks=False)
        _model = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
        register_close(close)
    except (ImportError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"本地身体姿态模型无法启动，{exc}") from exc
    return _model


def _detect(image: np.ndarray) -> tuple:
    with _lock:
        task = _detector()
        import mediapipe as mp
        u8 = np.ascontiguousarray(np.rint(image * 255).astype(np.uint8))
        result = task.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=u8))
        poses = []
        for pose in result.pose_landmarks:
            row = np.array([(point.x, point.y, point.visibility, point.presence)
                            for point in pose], dtype=np.float32)
            if row.shape == (33, 4) and np.isfinite(row).all():
                row.flags.writeable = False
                poses.append(row)
        return tuple(poses)


def pose_for(doc, face: dict | None) -> np.ndarray:
    """One reliable skeleton associated spatially with the selected face."""
    if not face or face.get("face_count", 1) != 1:
        raise ValueError("身体形态仅适用于能清楚识别一张脸的单人照")
    image = analysis_image(doc)
    # The anonymous in-memory case is deliberately uncached across documents.
    key = (doc.source_hash, bool(doc.metadata.get("preview_only")), image.shape)
    with _lock:
        if len(doc.source_hash) == 64 and key in _cache:
            _cache.move_to_end(key)
            poses = _cache[key]
        else:
            poses = _detect(image)
            if len(doc.source_hash) == 64:
                _cache[key] = poses
                while len(_cache) > 12:
                    _cache.popitem(last=False)
    if len(poses) != 1:
        raise ValueError("无法可靠定位单人姿态，请选择头部与肩部清晰入镜的单人照")
    points = poses[0]
    nose = np.asarray(face["landmarks"][1], np.float32)
    face_size = np.maximum(.01, np.asarray(face["bbox"][2:], np.float32))
    if np.max(np.abs(points[0, :2] - nose) / face_size) > .36 or min(points[0, 2:]) < .65:
        raise ValueError("身体定位与当前人脸不匹配，已停止形态调整")
    return points


def body_fields(pose, face, params, width: int, height: int):
    """Produce inverse-remap primitives in the same field as face and liquify."""
    from .geometry import _Field
    if not any(params.get(k, 0) for k in POSE_KEYS):
        return []
    if pose is None or not face or face.get("face_count", 1) != 1:
        raise ValueError("身体形态需要可靠的单人姿态")
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (33, 4) or not np.isfinite(pose).all():
        raise ValueError("身体姿态坐标无效")
    size = np.array([width - 1, height - 1], np.float32)
    points = pose[:, :2] * size
    face_pixels = np.asarray(face["landmarks"], np.float32) * size
    fields = []

    def visible(indices, name):
        pts = pose[list(indices)]
        if (np.min(pts[:, 2:]) < .58 or np.min(pts[:, :2]) < .018
                or np.max(pts[:, :2]) > .982):
            raise ValueError(f"请使用{name}清晰且完整入镜的单人照，或将该项归零")

    def norm(vec):
        return float(np.linalg.norm(vec))

    def add(center, axes, radii, kind, values, inner=.44):
        fields.append(_Field(np.asarray(center, np.float32), np.asarray(axes, np.float32),
                             tuple(max(1.5, float(n)) for n in radii), kind, tuple(values), inner,
                             head_limit=limit))

    visible((0, 11, 12), "双肩")
    shoulder = (points[11] + points[12]) * .5
    across = points[11] - points[12]
    span = norm(across)
    if span < max(4, 1.15 * norm(face_pixels[234] - face_pixels[454])):
        raise ValueError("双肩投影过窄，请选择更接近正面的半身或全身照片")
    across /= span
    if abs(across[1]) > .55:
        raise ValueError("身体倾斜过大，请改用局部液化")
    if across[0] < 0:
        across *= -1
    down = np.array([-across[1], across[0]], np.float32)
    axes = np.stack([across, down])
    # A broad sleeve/shoulder ellipse must not move the face, even at maximum
    # strength. Project the complete face hull onto the torso's vertical axis.
    edge = float(np.max(face_pixels @ down))
    limit = (float(down[0]), float(down[1]), edge, max(2., .16 * span))
    if float(shoulder @ down) - edge < .17 * span:
        raise ValueError("肩线与下巴重叠，无法保护面部，请改用局部液化")
    for sign, joint, elbow in ((1, 11, 13), (-1, 12, 14)):
        if params.get("shoulder_width") or params.get("shoulder_lift"):
            delta = across * (sign * span * .00031 * params.get("shoulder_width", 0))
            delta -= down * (span * .00035 * params.get("shoulder_lift", 0))
            add(points[joint] + sign * .04 * span * across, axes, (.54 * span, .43 * span),
                "translate", delta, .38)
        if params.get("arm_slim"):
            visible((13, 14), "双肘")
            arm = points[elbow] - points[joint]
            length = norm(arm)
            if length < .25 * span or length > 1.7 * span:
                raise ValueError("上臂存在遮挡或透视压缩，无法可靠调整")
            arm /= length
            arm_axes = np.stack([np.array([arm[1], -arm[0]], np.float32), arm])
            add((points[joint] + points[elbow]) * .5, arm_axes, (.38 * span, .68 * length),
                "scale", (1 - .0010 * params["arm_slim"], 1), .52)

    if not any(params.get(k) for k in ("waist_slim", "body_slim", "leg_length")):
        return fields
    visible((23, 24), "肩膀和髋部")
    hip = (points[23] + points[24]) * .5
    body_axis = hip - shoulder
    torso = norm(body_axis)
    if not (.62 * span < torso < 2.6 * span) or body_axis @ down < torso * .74:
        raise ValueError("请选用直立、未被遮挡的半身或全身照片")
    body_axis /= torso
    body_axes = np.stack([np.array([body_axis[1], -body_axis[0]], np.float32), body_axis])
    if params.get("body_slim"):
        add(shoulder * .46 + hip * .54, body_axes, (1.34 * span, .84 * torso),
            "scale", (1 - .00065 * params["body_slim"], 1), .54)
    if params.get("waist_slim"):
        add(shoulder * .32 + hip * .68, body_axes, (1.00 * span, .39 * torso),
            "scale", (1 - .00088 * params["waist_slim"], 1), .54)
    if params.get("leg_length"):
        visible((25, 26, 27, 28), "双膝与脚踝")
        knees = (points[25] + points[26]) * .5
        ankles = (points[27] + points[28]) * .5
        if (knees - hip) @ body_axis < .35 * torso or (ankles - knees) @ body_axis < .35 * torso:
            raise ValueError("长腿只适用于站姿全身照，需清楚定位腿部")
        # Raise the waistline slightly. Preserve face, ankles and floor contact.
        add(hip, body_axes, (1.28 * span, .7 * torso), "translate",
            -body_axis * (.00043 * torso * params["leg_length"]), .32)
    return fields
