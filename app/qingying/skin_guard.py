"""Image-aware portrait masks measured on the original, never the edited result.

The coarse semantic map identifies broad occlusions. Local line orientation,
contrast and colour protect the fine structures that a 256 px model misses.
A separate compact-pattern gate attenuates retouch of clustered freckles
without punching holes in skin colour or large-scale lighting.
"""
from __future__ import annotations

from collections import OrderedDict
import threading

import cv2
import numpy as np

from .model_runtime import analysis_image

_cache = OrderedDict()
_lock = threading.RLock()


def ramp(x: np.ndarray, low: float, high: float) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0., 1.)
    return t * t * (3. - 2. * t)


def broad_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Approximate large-radius Gaussian blur at a scale still sampling the kernel."""
    h, w = image.shape[:2]
    if sigma <= 6. or min(h, w) < 20:
        return cv2.GaussianBlur(image, (0, 0), max(.45, float(sigma)))
    step = max(1., float(sigma) / 4.)
    small = cv2.resize(image, (max(2, round(w / step)), max(2, round(h / step))),
                       interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), sigma / step)
    return cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)


def _appearance(srgb: np.ndarray, span: float, blocked: np.ndarray | None):
    lum = cv2.cvtColor(srgb, cv2.COLOR_RGB2GRAY)
    # All thresholds are relative to local illumination or oriented contrast.
    # There is no fixed 'skin colour' classifier or target brightness here.
    base = broad_blur(lum, max(.55, span * .0017))
    near = broad_blur(base, max(1.7, span * .011))
    wide = broad_blur(base, max(3., span * .033))
    dx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    sigma = max(1., span * .0055)
    xx = broad_blur(dx * dx, sigma)
    yy = broad_blur(dy * dy, sigma)
    xy = broad_blur(dx * dy, sigma)
    energy = xx + yy
    coherence = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (energy + 1e-8)
    lines = ramp(coherence, .47, .86) * ramp(np.sqrt(energy), .009, .031)
    # Also protect the centres of thick frame edges, dark beards and light hair.
    dark = ramp((wide - lum) / (wide + .10), .27, .59)
    bright = ramp(lum - near, .080, .225) * ramp(coherence, .31, .69)
    contour = np.maximum(np.maximum(dark, bright), lines)
    lab = cv2.cvtColor(srgb, cv2.COLOR_RGB2Lab)
    chroma = lab[..., 1:]
    local_ab = broad_blur(chroma, max(2., .025 * span))
    separate = np.sqrt(np.square(local_ab - chroma).sum(axis=-1))
    # Highly contrasting coloured decorations should not be smeared into skin.
    outlier = ramp(separate, 9., 21.) * ramp(np.abs(lum - wide), .053, .156)
    structure = np.maximum(contour, outlier)
    if blocked is not None:
        if hasattr(cv2, "ximgproc"):
            blocked = cv2.ximgproc.guidedFilter(lum, blocked, max(2, round(.012 * span)), .0012)
        structure = np.maximum(structure, ramp(blocked, .23, .78))
    structure = np.maximum(structure, broad_blur(structure, max(.48, span * .0017)))
    # Small, dark, compact variations receive protection in proportion to the
    # density of similar neighbours. Isolated red bumps remain available for
    # independently controlled local correction.
    red_excess = chroma[..., 0] - local_ab[..., 0]
    pigment = ramp(near - base, .006, .032) * (1. - .82 * ramp(red_excess, 4.5, 10.5))
    pigment *= 1. - .70 * lines
    density = broad_blur(pigment, max(3., span * .044))
    pigment *= .35 + .65 * ramp(density, .015, .070)
    radius = max(1, round(span * .0018))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    pattern = cv2.dilate(pigment, kernel)
    pattern = broad_blur(pattern, max(.55, span * .0022))
    # Fine structures need a hard veto against spot repair. Soft light instead
    # needs a continuous transition, avoiding dark islands around every pore.
    broad = broad_blur(structure, max(1., span * .013))
    broad = np.maximum(ramp(broad, .17, .83), broad * .9)
    return (np.clip(structure, 0, 1), np.clip(pattern * 1.18, 0, 1),
            np.clip(broad, 0, 1))


def _guard_maps(doc, face):
    from .segmentation import EDGE, _semantic
    image = analysis_image(doc, EDGE)
    h, w = image.shape[:2]
    if face:
        points = np.asarray(face["landmarks"], np.float32) * [w - 1, h - 1]
        span = float(np.linalg.norm(points[454] - points[234]))
    else:
        span = min(h, w) * .5
    span = max(24, round(span))
    key = (doc.source_hash, bool(doc.metadata.get("preview_only")), w, h, span, bool(face))
    cacheable = len(doc.source_hash) == 64
    with _lock:
        if cacheable and key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    blocked = None
    if face:
        stack, _ = _semantic(doc)
        blocked = np.clip(1. - (stack[..., 2].astype(np.float32) + stack[..., 3]) / 255., 0., 1.)
        # A hand can be classified as face skin where it crosses a cheek.
        # Restrict skin work near its fingers. The dedicated mask and the
        # independent geometry logic handle their own correction strengths.
        try:
            from .hand_masks import detect,mask as hand_selection
            if detect(doc):
                from .engine import prepare_preview
                hands=hand_selection(prepare_preview(doc,EDGE))
                if hands.shape!=(h,w):
                    hands=cv2.resize(hands,(w,h),interpolation=cv2.INTER_LINEAR)
                blocked=np.maximum(blocked,hands)
        except (ImportError,RuntimeError,OSError):
            pass
    masks = _appearance(image, span, blocked)
    for item in masks:
        item.flags.writeable = False
    with _lock:
        if cacheable:
            _cache[key] = masks
            while len(_cache) > 5:
                _cache.popitem(last=False)
    return masks


def _exclude_covered_hair(raw, probability):
    """An opaque fringe is not skin; protect its core and feather its edge."""
    if probability.shape != raw.shape:
        probability = cv2.resize(probability, (raw.shape[1], raw.shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
    coverage = np.sum(raw * (probability > .65)) / max(1., float(raw.sum()))
    if coverage < .025:
        return raw
    # Feather the probability itself. High-confidence hair stays exactly
    # unchanged; mixed pixels retain a continuous transition.
    keep = 1. - ramp(probability, .26, .65)
    return raw * keep


def _region_evidence(sem, oval):
    """Measure the connected confident semantic-face region touching a mesh.

    These ratios are support checks rather than an anatomical classifier or
    an identity estimate. A tiny plausible mesh lying on a much larger face
    region (for example a profile ear) is not reliable retouch geometry.
    """
    n,labels,counts,_=cv2.connectedComponentsWithStats((sem>.55).astype(np.uint8),8)
    hits=np.bincount(labels[oval>0],minlength=n)
    hits[0]=0
    if not hits.max():
        return 0.,0.,0.
    label=int(hits.argmax())
    area=max(1,int(oval.sum()))
    region=max(1,int(counts[label,cv2.CC_STAT_AREA]))
    return region/area, hits[label]/region, hits[label]/area


def semantic_location_reliable(doc, face):
    """Reject only strong contradictory source evidence; keep ordinary meshes."""
    from .segmentation import _semantic
    from .portrait import _OVAL
    stack,_=_semantic(doc)
    h,w=stack.shape[:2]
    points=np.asarray(face["landmarks"],np.float32)*[w-1,h-1]
    oval=np.zeros((h,w),np.uint8)
    cv2.fillPoly(oval,[np.rint(points[_OVAL]).astype(np.int32)],1)
    ratio,coverage,mesh=_region_evidence(stack[...,3].astype(np.float32)/255.,oval)
    # A large known group may contain one connected skin component; claim
    # no rejection unless a single-candidate scene has strong mismatch.
    return not (face.get("face_count",1)==1 and ratio>4.0 and coverage<.28 and mesh>.60)


def _semantic_face_partition(doc, face, raw, others=()):
    """Separate source-verified facial colour coverage from local texture.

    The mesh can end far below the visible hairline, particularly in a
    turned head. Extend only broad tone into nearby confidently segmented
    face skin, with a continuous join along the original oval. Keep eyes,
    lashes, lips and makeup decorations independent from skin texture.
    """
    from .segmentation import EDGE, _semantic
    from .portrait import _OVAL, _LEFT_EYE, _RIGHT_EYE, _LEFT_BROW, _RIGHT_BROW, _LIPS
    src=analysis_image(doc,EDGE)
    stack,_=_semantic(doc)
    h,w=src.shape[:2]
    if stack.shape[:2]!=(h,w):
        stack=cv2.resize(stack,(w,h),interpolation=cv2.INTER_LINEAR)
    points=np.asarray(face["landmarks"],np.float32)*[w-1,h-1]
    span=float(np.linalg.norm(points[234]-points[454]))
    if span<65.:
        return raw, None
    oval=np.zeros((h,w),np.uint8)
    cv2.fillPoly(oval,[np.rint(points[_OVAL]).astype(np.int32)],1)
    area=max(1,int(oval.sum()))
    sem=stack[...,3].astype(np.float32)/255.
    blocked=np.maximum.reduce([stack[...,1],stack[...,4],stack[...,5]]).astype(np.float32)/255.
    skin=ramp(sem,.55,.86)*(1.-ramp(blocked,.12,.42))
    outside=cv2.distanceTransform(1-oval,cv2.DIST_L2,5)
    inside=cv2.distanceTransform(oval,cv2.DIST_L2,5)
    # No extension down the neck or across the edge of a different head.
    top=points[10]; chin=points[152]; down=chin-top
    length=np.linalg.norm(down)
    down/=max(1.,length)
    yy,xx=np.ogrid[:h,:w]
    below=(xx-chin[0])*down[0]+(yy-chin[1])*down[1]
    adjacent=(outside<.25*span)&(below<.055*span)
    # Multi-person semantic labels do not encode identity. Only expand
    # when all detected neighbours have a known outline. Assign nearby
    # skin by distance to the actual outlines (rather than face centres),
    # with an unedited buffer at ambiguous touching boundaries.
    ownership=np.ones((h,w),np.float32)
    known=[]
    for other in others:
        if not other or len(other.get("landmarks",[]))<468:
            continue
        from .people import match_face
        if match_face(face,other) or any(match_face(other,o) for o in known):
            continue
        known.append(other)
        op=np.asarray(other["landmarks"],np.float32)*[w-1,h-1]
        other_oval=np.zeros((h,w),np.uint8)
        cv2.fillPoly(other_oval,[np.rint(op[_OVAL]).astype(np.int32)],1)
        other_dist=cv2.distanceTransform(1-other_oval,cv2.DIST_L2,5)
        ownership=np.minimum(ownership,ramp(other_dist-outside,.025*span,.10*span))
    all_known=len(known)+1>=face.get("face_count",1)
    ratio,coverage,mesh=_region_evidence(sem,oval)
    if not known and ratio>1.85 and coverage<.58 and mesh>.60:
        # The detector may have found only one of two touching faces.
        # The semantic component cannot separate them; retain the mesh
        # instead of bleeding broad colour into an unassigned neighbour.
        all_known=False
    reliable=(outside>2)&(skin>.70)&adjacent&(ownership>.85)
    gap=float(reliable.sum()/area)
    # A small outline mismatch is normal model noise; only rebuild the
    # broad tone transition when the visible skin is appreciably larger.
    broaden=gap>.045 and all_known
    # The mesh can also overlap opaque hair/clothing. Preserve exactly
    # the high-confidence non-skin core rather than merely dimming it.
    non_skin=1.-ramp(blocked,.30,.72)
    non_skin=cv2.resize(non_skin,(raw.shape[1],raw.shape[0]),interpolation=cv2.INTER_LINEAR)
    extensions=raw*non_skin
    feature=np.zeros_like(oval)
    eye_zone=np.zeros_like(oval)
    for a,b in ((_LEFT_EYE,_LEFT_BROW),(_RIGHT_EYE,_RIGHT_BROW)):
        cv2.fillConvexPoly(eye_zone,cv2.convexHull(np.rint(points[a+b]).astype(np.int32)),1)
    for ids in (_LEFT_EYE,_RIGHT_EYE,_LEFT_BROW,_RIGHT_BROW,_LIPS):
        cv2.fillConvexPoly(feature,cv2.convexHull(np.rint(points[ids]).astype(np.int32)),1)
    if broaden:
        # Join the existing tone mask on the inside of the oval, not at
        # its mathematical edge. Feather the outer semantic contour and
        # do not modify a feature or spill onto hair.
        width=max(2,int(round(span*.017)))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*width+1,)*2)
        feature=cv2.dilate(feature,kernel)
        joined=(1.-ramp(inside,.025*span,.115*span))*(1.-ramp(outside,.14*span,.25*span))
        joined*=1.-ramp(below,-.018*span,.055*span)
        added=skin*joined*ownership*(1.-broad_blur(feature.astype(np.float32),max(.7,span*.006)))
        added=broad_blur(added,max(.7,span*.006))*skin*ownership
        added*=1.-feature
        extensions=np.maximum(extensions,cv2.resize(added,(raw.shape[1],raw.shape[0]),interpolation=cv2.INTER_LINEAR))
    # Source-driven eye decorations: small bright spots that stand out
    # from their neighbourhood, with lower chroma than the surrounding
    # pigment. Inspect an expanded eye/brow zone, not all skin highlights.
    radius=max(2,int(round(.065*span)))
    eye_zone=cv2.dilate(eye_zone,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    lab=cv2.cvtColor(src,cv2.COLOR_RGB2Lab)
    lum=lab[...,0]
    near=broad_blur(lum,max(1.5,span*.009))
    chroma=np.linalg.norm(lab[...,1:],axis=2)
    normal=broad_blur(chroma,max(1.5,span*.012))
    bright=(lum-near>4.5)&(lum>55.)&((normal-chroma>1.4)|(lum-near>10.))&(eye_zone>0)&(skin>.40)
    # Reject broad specular fields, retain tiny isolated highlights.
    n,labels,stats,_=cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    keep=np.zeros(n,np.uint8)
    keep[1:]=((stats[1:,cv2.CC_STAT_AREA]>=1)&(stats[1:,cv2.CC_STAT_AREA]<max(5.,span**2*.0012))).astype(np.uint8)
    glint=keep[labels]
    if glint.any():
        r=max(1,int(round(span*.008)))
        glint=cv2.dilate(glint,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))
        protect=broad_blur(glint.astype(np.float32),max(.6,span*.003))
        protect=cv2.resize(protect,(raw.shape[1],raw.shape[0]),interpolation=cv2.INTER_LINEAR)
    else:
        protect=None
    return extensions,protect


def protected_masks(doc, params: dict, face, raw: np.ndarray, *, protect_hair=True, others=()):
    """Return (tone, texture) weights without ever changing the supplied mask."""
    guard = float(params.get("skin_guard", 0)) * .01
    freckles = float(params.get("freckle_guard", 0)) * .01
    # Manual retouch often has no explicit structure guard. The landmark
    # oval alone would smooth bangs over the forehead. Use semantic hair
    # protection even at zero optional guard, without changing established
    # high-guard studio recipes or overriding a user-drawn skin mask.
    if (protect_hair and face and guard < .95 and params.get("skin_smooth", 0) and
            params.get("skin_algorithm_version", 2) >= 2 and
            len(getattr(doc, "source_hash", "")) == 64):
        try:
            from .segmentation import _semantic
            stack, _ = _semantic(doc)
            hair = stack[..., 1].astype(np.float32) / 255.
            raw = _exclude_covered_hair(raw, hair)
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
            pass
    if not guard and not freckles:
        return raw, raw
    detail_raw=raw
    decoration=None
    if (protect_hair and face and guard>=.95 and params.get("skin_algorithm_version",2)>=3
            and len(getattr(doc,"source_hash",""))==64):
        try:
            raw,decoration=_semantic_face_partition(doc,face,raw,others)
        except (ImportError,OSError,RuntimeError,ValueError,cv2.error):
            pass
    structure, pattern, broad = _guard_maps(doc, face)

    def restrict(mask, barrier, strength):
        if not strength:
            return mask
        h, w = mask.shape
        if barrier.shape != (h, w):
            barrier = cv2.resize(barrier, (w, h), interpolation=cv2.INTER_LINEAR)
        weight = mask * (1. - strength * barrier)
        weight[weight < 1e-5] = 0.
        return weight

    # A hard polygon cut for eyes, mouth or the base of the nose would leave
    # a visible light step. Keep zeros exact and diffuse *only* the in-mask
    # adjustment, with a wider taper for illumination than for pore work.
    base = raw
    if face:
        h, w = raw.shape
        pts = np.asarray(face["landmarks"], np.float32) * [w - 1, h - 1]
        span = max(16., float(np.linalg.norm(pts[234] - pts[454])))
        yy = np.flatnonzero(np.any(raw > 1e-5, axis=1))
        xx = np.flatnonzero(np.any(raw > 1e-5, axis=0))
        if not len(xx):
            return raw, raw
        section = np.s_[max(0, yy[0]-1):yy[-1]+2, max(0, xx[0]-1):xx[-1]+2]
        tile = raw[section]
        distance = cv2.distanceTransform((tile > .01).astype(np.uint8), cv2.DIST_L2, 3)
        base = raw.copy()
        base[section] = np.minimum(tile, ramp(distance, .0, max(2., span * .022)))
        diffuse = broad_blur(base[section], max(1.2, span * .030))
        edge = ramp(distance, .0, max(3., span * .060))
        softness = raw.copy()
        softness[section] = np.minimum(tile, diffuse) * (.44 * edge + .56 * ramp(diffuse, .16, .94))
        np.minimum(softness[section], base[section], out=softness[section])
    else:
        softness = raw
    from . import pixels
    fast=pixels.protect(softness,base,(structure,pattern,broad),guard,freckles)
    if fast is not None:
        tone,texture=fast
    else:
        tone = restrict(softness, broad, guard)
        texture = restrict(restrict(base, structure, guard), pattern, freckles)
    if raw is not detail_raw:
        # Extension is illumination only; don't erase pore or lip texture
        # just because the wider semantic region includes it.
        texture=np.minimum(texture,detail_raw)
    if decoration is not None:
        texture=texture*(1.-decoration)
        tone=tone*(1.-.65*decoration)
    return tone,texture
