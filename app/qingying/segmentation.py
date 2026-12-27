"""Bounded, local semantic confidence maps for brushes and hair processing."""
from __future__ import annotations

from collections import OrderedDict
import threading

import cv2
import numpy as np

from . import body_skin as model

CLASSES = {"background":(0,), "subject":(1,2,3,4,5), "hair":(1,), "skin":(2,3),
           "body":(2,), "face":(3,), "clothes":(4,), "accessories":(5,)}
_cache = OrderedDict()
_masks = OrderedDict()
_lock = threading.RLock()
EDGE = 896


def _semantic(doc):
    """Store one compact mask stack per photo; don't retain document buffers."""
    from .model_runtime import analysis_image
    srgb = analysis_image(doc,EDGE)
    key = (doc.source_hash, srgb.shape[:2],bool(doc.metadata.get("preview_only")))
    with _lock:
        if doc.source_hash and key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    if min(srgb.shape[:2]) < 2:
        raise ValueError("图像过小，无法生成人物蒙版")
    probs = model._segment(np.rint(srgb*255).astype(np.uint8))
    if probs.ndim!=3 or probs.shape[2]!=6 or not np.isfinite(probs).all():
        raise ValueError("人物分割没有返回有效的六类区域")
    # Only the confidence cache is quantized. The source remains floating point.
    stack = np.rint(np.clip(probs,0,1)*255).astype(np.uint8)
    guide = cv2.cvtColor(srgb,cv2.COLOR_RGB2GRAY)
    result = (stack,guide)
    if doc.source_hash:
        with _lock:
            _cache[key] = result
            while len(_cache)>6:
                _cache.popitem(last=False)
    return result


def semantic_mask(doc,kind, *, conservative=False):
    stack,guide = _semantic(doc)
    # The small confidence maps are never handed out for in-place editing.
    # A key references the unedited stack and is independent of output size.
    cache_key=(doc.source_hash,stack.shape[:2],bool(doc.metadata.get("preview_only")),kind,conservative)
    if len(doc.source_hash)==64:
        with _lock:
            if cache_key in _masks:
                _masks.move_to_end(cache_key)
                return _resize(doc,_masks[cache_key])
    if kind=="subject":
        m = 1.-stack[...,0].astype(np.float32)/255
    else:
        m = stack[...,CLASSES[kind]].sum(axis=-1,dtype=np.float32)/255
    low,high = (.42,.88) if conservative else (.12,.91)
    m = np.clip((m-low)/(high-low),0.,1.)
    m *= m*(3.-2.*m)
    radius = max(2,round(max(m.shape)*.007))
    if hasattr(cv2,"ximgproc"):
        m = cv2.ximgproc.guidedFilter(guide,m,radius,.0016)
    m = np.clip(m,0,1)
    if len(doc.source_hash)==64:
        with _lock:
            m.flags.writeable=False
            _masks[cache_key]=m
            while len(_masks)>16:
                _masks.popitem(last=False)
    return _resize(doc,m)


def _resize(doc,m):
    if (doc.height,doc.width)!=m.shape:
        m = cv2.resize(m,(doc.width,doc.height),interpolation=cv2.INTER_LINEAR)
    else:
        m = m.copy()
    if doc.alpha is not None:
        m *= doc.alpha
    return m
