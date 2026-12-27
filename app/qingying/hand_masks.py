"""Local, editable visible-hand selection from a fixed, ungraded document.

Landmarks are proposals, never a filled convex hull. The final matte combines
measured skin support with a tapered model of the visible palm and fingers.
No face detector, hand identity or cross-photo tracking is involved.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from . import segmentation
from .model_runtime import analysis_image, register_close

MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
_EDGE = 960
_MAX_HANDS = 6
_lock = RLock()
_model = None
_points: OrderedDict[tuple, tuple] = OrderedDict()
_mattes: OrderedDict[tuple, np.ndarray] = OrderedDict()


def close() -> None:
    """Release the native task and all source-dependent results."""
    global _model
    with _lock:
        task, _model = _model, None
        _points.clear()
        _mattes.clear()
        if task is not None:
            task.close()


def _detector():
    global _model
    if _model is not None:
        return _model
    try:
        data = MODEL_PATH.read_bytes()
    except OSError as exc:
        raise RuntimeError("无法读取手部模型 hand_landmarker.task，请检查本地模型目录") from exc
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("手部模型内容校验未通过，请重新安装")
    try:
        import mediapipe as mp
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=data,
                                              delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=_MAX_HANDS, min_hand_detection_confidence=.27,
            min_hand_presence_confidence=.43)
        _model = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        register_close(close)
    except (RuntimeError, ImportError, ValueError) as exc:
        raise RuntimeError(f"本地手部模型无法启动，{exc}") from exc
    return _model


def _key(doc, image):
    if len(doc.source_hash) == 64:
        return doc.source_hash, bool(doc.metadata.get("preview_only")), image.shape
    # Anonymous in-memory documents must never share a cache entry.
    return None


def _predict(task, view, origin):
    import mediapipe as mp
    h, w = view.shape[:2]
    raw = task.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(view)))
    for hand in raw.hand_landmarks:
        p = np.asarray([(q.x, q.y) for q in hand], np.float32)
        if p.shape == (21, 2) and np.isfinite(p).all():
            yield p * np.float32([w, h]) + np.float32(origin)


def _scale(p):
    # Edge-on palms collapse across the knuckles. Bent wrists can instead
    # foreshorten the wrist-to-middle distance, so use the longer dimension.
    return max(float(np.linalg.norm(p[9]-p[0])),
               float(np.linalg.norm(p[5]-p[17])) * 1.10,
               float(np.max(np.ptp(p, axis=0))) * .40)


def _same_hand(a, b):
    scale = max(_scale(a), _scale(b))
    if np.linalg.norm(a[0]-b[0]) > 1.32*scale:
        return False
    return (np.linalg.norm(a.mean(axis=0)-b.mean(axis=0)) < .82*scale or
            np.linalg.norm(a[0]-b[0]) < .37*scale)


def _support(p, size, stack):
    """Veto false proposals on nose bridges, cheeks, hair and clothing."""
    visible = ((p >= 0) & (p < size)).all(axis=1)
    scale = _scale(p)
    if visible.sum() < 14 or scale < 14. or scale > .65*max(size):
        return 0.
    h, w = stack.shape[:2]
    x, y = np.clip(np.rint(p[visible] * (np.float32([w, h])/size)),
                   0, [w-1, h-1]).astype(np.int32).T
    semantic = stack[y, x].astype(np.float32) / 255.
    body = semantic[:, 2]
    confidence, face = float(body.mean()), float(semantic[:, 3].mean())
    if (confidence < max(.188, face*.84) or face > .48
            or np.count_nonzero(body > .32) < 5 or (scale < 30 and confidence < .41)):
        return 0.
    return confidence


def _inconsistent_light(rgb, p):
    """Detect a hard luminance split inside one supposed palm.

    A cast silhouette on a lit prop can resemble a hand. Measure local steps,
    never the absolute brightness or colour of a person's skin.
    """
    h, w = rgb.shape[:2]
    fingers = p[1:].reshape(5, 4, 2)
    chain = np.concatenate((np.broadcast_to(p[0], (5, 1, 2)), fingers), axis=1)
    mid = .5*(chain[:, :-1]+chain[:, 1:])
    samples = np.vstack((p, mid.reshape(-1, 2)))
    x, y = np.clip(np.rint(samples), 0, [w-1, h-1]).astype(np.int32).T
    l = cv2.cvtColor(rgb[y, x][None], cv2.COLOR_RGB2Lab)[0, :, 0]
    levels = np.percentile(l, np.arange(5, 96, 5))
    return bool(levels[-1]-levels[0] > 135 and np.max(np.diff(levels[3:16])) > 80)


def _best(group):
    """Prefer a complete hand consistent with independent context windows."""
    if len(group) < 3:
        return max(group, key=lambda pair: pair[1])
    palms = np.stack([p for p, _ in group])
    differences = np.linalg.norm(palms[:, None]-palms[None, :], axis=-1)
    scale = max(_scale(p) for p, _ in group)
    cost = np.minimum(differences/scale, .50).mean(axis=(1, 2))
    return group[int(np.argmax(np.asarray([q for _, q in group]) - cost*3.4))]


def _proposals(doc, image):
    h, w = image.shape[:2]
    if min(h, w) < 32:
        return ()
    task = _detector()
    stack, _ = segmentation._semantic(doc)
    rgb = np.rint(image*255).astype(np.uint8)
    size = np.float32([w, h])
    candidates = []

    def scan(view, origin=(0, 0), bonus=0.):
        for p in _predict(task, view, origin):
            support = _support(p, size, stack)
            if not support or _inconsistent_light(rgb, p):
                continue
            for group in candidates:
                if _same_hand(group[0][0], p):
                    group.append((p, support+bonus))
                    break
            else:
                candidates.append([(p, support+bonus)])

    scan(rgb, bonus=.12)
    # Context windows recover small hands next to the face and hands obscured
    # by a sleeve. Two good, distinct full-frame hands rarely need a retry.
    if len(candidates) != 2:
        for window in ((.14, .05, .86, .64), (.05, .26, .95, .92)):
            x, y, r, b = np.rint(np.asarray(window)*[w, h, w, h]).astype(int)
            scan(rgb[y:b, x:r], (x, y), .07)
            if len(candidates) >= _MAX_HANDS:
                break
    gray = None
    uncertain = any(
        len(group) == 2 and
        np.linalg.norm(group[0][0]-group[1][0], axis=1).mean() > .12*_scale(group[0][0])
        for group in candidates)
    if not candidates or uncertain:
        # A neutral margin lets the network complete a partially cropped wrist.
        # Histogram expansion is restricted to the detector input.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        expanded = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2RGB)
        pad = round(.17*max(w, h))
        scan(cv2.copyMakeBorder(expanded, 0, pad, pad, pad, cv2.BORDER_CONSTANT,
                                value=(105,)*3), (-pad, 0))

    # Only examine a frame edge when bare skin actually reaches it. This
    # protects against spurious completions in tightly cropped headshots.
    def covered(right):
        return any((_best(group)[0][:, 0].mean() > w*.5) == right for group in candidates)

    if len(candidates) < 2:
        for right in (False, True):
            if covered(right):
                continue
            strip = max(1, stack.shape[1]//12)
            edge = stack[:, -strip:, 2] if right else stack[:, :strip, 2]
            support = float(np.mean(edge > 90))
            if support < .135:
                continue
            if support > .52:
                if gray is None:
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                view = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                windows = ((.55, .72, 0.), (.50, .65, .18))
            else:
                view = rgb
                windows = ((.55, .72, 0.),)
            for pad, part, y in windows:
                pad, part, y = round(max(w, h)*pad), round(w*part), round(h*y)
                strip = view[y:, w-part:] if right else view[y:, :part]
                padded = cv2.copyMakeBorder(strip, 0, 0, 0 if right else pad,
                                            pad if right else 0, cv2.BORDER_CONSTANT,
                                            value=(105,)*3)
                scan(padded, (w-part if right else -pad, y))
                if covered(right):
                    break

    candidates = [_best(group) for group in candidates]
    result = []
    for p, _ in sorted(candidates, key=lambda q: -q[1])[:_MAX_HANDS]:
        pts = np.clip(p/size, 0., 1.)
        pts.flags.writeable = False
        result.append(pts)
    return tuple(sorted(result, key=lambda p: float(p[:, 0].mean())))


def _get_points(doc, image, key):
    if key is not None and key in _points:
        _points.move_to_end(key)
        return _points[key]
    result = _proposals(doc, image)
    if key is not None:
        _points[key] = result
        while len(_points) > 32:
            _points.popitem(last=False)
    return result


def detect(doc) -> list[np.ndarray]:
    """Return independent 21×2 normalized hand landmarks, ordered left to right.

    Coordinates refer to the unedited EXIF-oriented image. Empty means no
    reliable hands. An unavailable or corrupt model raises RuntimeError.
    """
    image = analysis_image(doc, _EDGE)
    with _lock:
        return [p.copy() for p in _get_points(doc, image, _key(doc, image))]


def _smooth(t):
    v = np.clip(t, 0., 1.)
    return v*v*(3.-2.*v)


def _envelope(shape, p, s):
    """Signed distance from a palm and five tapered chains, in palm units."""
    core = np.zeros(shape, np.uint8)

    def capsule(a, b, r0, r1):
        v = b-a
        side = np.float32([-v[1], v[0]]) / max(1.e-5, float(np.linalg.norm(v)))
        corners = [a-side*r0, b-side*r1, b+side*r1, a+side*r0]
        cv2.fillConvexPoly(core, np.rint(corners).astype(np.int32), 1)
        for pt, r in ((a, r0), (b, r1)):
            cv2.circle(core, np.rint(pt).astype(np.int32), max(1, round(r)), 1, -1)

    center = p[[5, 9, 13, 17]].mean(axis=0)
    axis = center-p[0]
    axis /= max(1.e-5, float(np.linalg.norm(axis)))
    cross = np.float32([-axis[1], axis[0]])
    half = np.clip(np.linalg.norm(p[17]-p[5])*.35, s*.19, s*.35)
    wrist = p[0]+axis*(s*.055)
    contour = np.vstack([p[[1, 2, 5, 9, 13, 17]], wrist-cross*half, wrist+cross*half])
    cv2.fillConvexPoly(core, cv2.convexHull(np.rint(contour).astype(np.int32)), 1)
    capsule(wrist, center, .19*s, .19*s)
    for start, width in ((1, .164), (5, .131), (9, .134), (13, .127), (17, .114)):
        radii = (1.25, 1., .91, .81)
        for j in range(3):
            capsule(p[start+j], p[start+j+1], s*width*radii[j], s*width*radii[j+1])
    inside = cv2.distanceTransform(core, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1-core, cv2.DIST_L2, 5)
    return (inside-outside)/s


def _visible_thumb(lab, p, s):
    """Require local contrast before extending over an occluding forearm."""
    d = p[4]-p[2]
    d /= max(float(np.linalg.norm(d)), 1.e-5)
    axis = np.stack([d, [-d[1], d[0]]])
    offset = np.float32([(i, j) for i in (-.15, -.03, .13, .26)
                         for j in (-.28, -.15, 0., .15, .28)])
    h, w = lab.shape[:2]
    x, y = np.clip(np.rint(p[4] + s*(offset@axis)), 0, [w-1, h-1]).astype(np.int32).T
    samples = lab[y, x]
    delta = samples-.5*(samples[2]+samples[7])
    delta[:, 0] *= .65
    q = np.percentile(np.linalg.norm(delta, axis=1), 75)
    return float(_smooth((q-2.6)/4.))


def _finger_gaps(lab, p, s):
    """Find visible valleys between separated fingers over similar skin."""
    h, w = lab.shape[:2]
    gap = None
    for start in (5, 9, 13):
        a, b = p[start:start+4], p[start+4:start+8]
        axis = a[3]-a[0]+b[3]-b[0]
        side = np.float32([-axis[1], axis[0]]) / max(1.e-4, float(np.linalg.norm(axis)))
        width = np.abs((b-a) @ side)
        if np.median(width[1:]) < max(36., .48*s):
            continue
        # Probe each pair at the same relative joint positions. A wide
        # separation alone does not establish a gap in overlapping hands.
        steps = np.linspace(1., 3., 17, dtype=np.float32)
        k = np.minimum(2, steps.astype(np.int32))
        t = (steps-k)[:, None]
        u = a[k]+(a[k+1]-a[k])*t
        v = b[k]+(b[k+1]-b[k])*t
        mid = (u+v)*.5
        xy = np.stack([u, v, mid])
        x, y = np.moveaxis(np.clip(np.rint(xy), 0, [w-1, h-1]).astype(np.int32), -1, 0)
        colors = lab[y, x]
        contrast = np.linalg.norm(colors[:2]-colors[2], axis=2).min(axis=0)
        if np.median(contrast) < 11.:
            continue
        if gap is None:
            gap = np.zeros((h, w), np.float32)
        for center, span, value in zip(mid, np.abs((v-u) @ side), contrast):
            radius = min(.19*s, .5*span-.119*s)
            if radius > 1. and value > 7.:
                cv2.circle(gap, np.rint(center).astype(np.int32), round(radius), 1., -1)
    if gap is None:
        return None
    return cv2.GaussianBlur(gap, (0, 0), max(.8, s*.021))


def _matte_one(out, image, stack, coords):
    h, w = out.shape
    p = coords*np.float32([w, h])
    s = _scale(p)
    if s < 10:
        return
    pad = .78*s+3
    l, t = np.maximum(0, np.floor(p.min(axis=0)-pad).astype(int))
    r, b = np.minimum([w, h], np.ceil(p.max(axis=0)+pad).astype(int))
    region = out[t:b, l:r]
    guide = np.ascontiguousarray(image[t:b, l:r])
    sem = stack[t:b, l:r].astype(np.float32)/255.
    p -= np.float32([l, t])
    lab = cv2.cvtColor(guide, cv2.COLOR_RGB2Lab)
    visibility = _visible_thumb(lab, p, s)
    if visibility < 1.:
        p[2:5] = p[1] + visibility*(p[2:5]-p[1])
    signed = _envelope(region.shape, p, s)
    body, face = sem[:, :, 2], sem[:, :, 3]
    # Allow a little extra width for palm edges and fingertips, but do not
    # assume that the triangular gaps between spread fingers belong to skin.
    prior = _smooth((signed+.36)/.39)
    support = _smooth((body-.075)/.73)
    core = (signed > 0.) & (body > .52)
    if np.count_nonzero(core) < max(8, .022*s*s):
        return
    # A local, per-hand appearance estimate avoids fixed skin colour ranges.
    # Luminance has a wider tolerance for direct light and specular highlights.
    center = np.median(lab[core], axis=0)
    spread = np.median(np.abs(lab[core]-center), axis=0)
    spread = np.clip(spread*3.8, [29, 9, 10], [37, 17, 21]).astype(np.float32)
    diff = (lab-center)/spread
    match = np.exp(-.55*np.sum(diff*diff, axis=2))
    # A high-confidence geometric interior can recover fingers marked as
    # face near the cheek. The recovery ends at the observed skin boundary.
    direct = _smooth((signed+.015)/.12)
    # A same-class field beyond the knuckles is often a neck or a shoulder.
    # Allow less geometric spill where semantic boundaries are missing.
    skin = _smooth((body-.14)/.54)
    exterior = skin*_smooth((-signed-.09)/.21)
    k = max(1, round(s*.40))*2+1
    nearby = _smooth((cv2.boxFilter(exterior, -1, (k, k))-.012)/.32)
    prior *= 1.-nearby*_smooth((.058-signed)/.19)
    soft = support*(.06+.94*_smooth((match-.14)/.47))
    tip = direct*_smooth((body-.021)/.215)*_smooth((match-.24)/.42)
    # Keep high-contrast nail highlights inside a supported fingertip, even
    # when the whole-hand colour estimate comes from very different light.
    tips = np.zeros_like(direct)
    for q in p[8::4]:
        cv2.circle(tips, np.rint(q).astype(np.int32), max(1, round(.10*s)), 1., -1)
    nails = cv2.GaussianBlur(tips, (0, 0), max(.45, .030*s)) * support
    matte = np.maximum(soft*prior*(1.-_smooth((face-.34)/.39)),
                       np.maximum(tip*.93, nails*.83))
    matte *= 1.-_smooth((face-.61)/.28)
    gap = _finger_gaps(lab, p, s)
    if gap is not None:
        matte *= 1.-gap*_smooth((.034-signed)/.052)
    # Edge-aware propagation of confident skin and non-hand samples.
    weight = .056+_smooth((matte-.72)/.21)+_smooth((.20-matte)/.20)
    if (hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter")
            and hasattr(cv2.ximgproc, "createFastGlobalSmootherFilter")):
        g = np.rint(guide*255.).astype(np.uint8)
        f = cv2.ximgproc.createFastGlobalSmootherFilter(g, (.14*s)**2, 7.5)
        fit = f.filter(matte*weight)/np.maximum(1.e-5, f.filter(weight))
        fit = .86*fit+.14*matte
        matte = cv2.ximgproc.guidedFilter(guide, fit, max(2, round(.037*s)), .0006)
    else:
        matte = cv2.GaussianBlur(matte, (0, 0), max(.65, .018*s))
    matte = _smooth((matte-.11)/.70)
    matte *= 1.-_smooth((face-.73)/.18)
    # Reject tiny disconnected islands projected onto exposed skin nearby.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((matte > .08).astype(np.uint8))
    valid = np.zeros(count, bool)
    valid[labels[core]] = True
    valid &= stats[:, cv2.CC_STAT_AREA] >= max(5, .008*s*s)
    valid[0] = False
    matte *= valid[labels]*_smooth((matte-.08)/.09)
    np.maximum(region, matte, out=region)


def _build(doc, image, points):
    out = np.zeros(image.shape[:2], np.float32)
    if points:
        stack, _ = segmentation._semantic(doc)
        h, w = out.shape
        if stack.shape[:2] != out.shape:
            stack = cv2.resize(stack, (w, h), interpolation=cv2.INTER_LINEAR)
        for p in points:
            _matte_one(out, image, stack, p)
    return out


def probability(doc) -> np.ndarray:
    """Small source-aligned hand probabilities for local regional operators."""
    image = analysis_image(doc, _EDGE)
    key = _key(doc, image)
    with _lock:
        if key is not None and key in _mattes:
            _mattes.move_to_end(key)
            matte = _mattes[key]
        else:
            matte = _build(doc, image, _get_points(doc, image, key))
            if key is not None:
                matte.flags.writeable = False
                _mattes[key] = matte
                while len(_mattes) > 6:
                    _mattes.popitem(last=False)
    return matte


def mask(doc) -> np.ndarray:
    """Return a writable float32 H×W matte of visible hands, or all zeros."""
    return segmentation._resize(doc, probability(doc))
