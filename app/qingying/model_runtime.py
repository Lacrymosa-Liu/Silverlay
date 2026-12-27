"""Bounded source proxies and orderly shutdown for local MediaPipe tasks."""
from __future__ import annotations

import atexit
from collections import OrderedDict
from threading import RLock
import threading

import cv2
import numpy as np

_registered = set()
_lock = RLock()
_proxies: OrderedDict[tuple, np.ndarray] = OrderedDict()


def register_close(callback) -> None:
    """Close a model before Python joins the native dispatcher's worker pool.

    The current MediaPipe Python bindings dispatch *close* on a worker thread.
    CPython executes ordinary atexit hooks after the thread pool is unavailable.
    Our primary GUI/MCP exit paths call close_models explicitly. Also cover
    direct users of the library on CPython after the executor was imported.
    """
    with _lock:
        if callback not in _registered:
            register = getattr(threading, "_register_atexit", atexit.register)
            register(callback)
            _registered.add(callback)


def close_all() -> None:
    with _lock:
        callbacks = tuple(_registered)
        _proxies.clear()
    for callback in callbacks:
        callback()


def analysis_image(doc, edge: int = 960) -> np.ndarray:
    """Return an immutable ungraded display-sRGB proxy, not full-size RGB.

    Regular previews point weakly to their unscaled Document. Analysis never
    prolongs its lifetime. An independently loaded RAW proxy uses its own
    pixels, with a separate cache entry from full demosaicing.
    """
    from .engine import linear_to_srgb
    reference = getattr(doc, "_analysis_source", None)
    source = (reference() if reference is not None else None) or doc
    inputs = getattr(source, "_model_inputs", None)
    if inputs and edge in inputs:
        return inputs[edge]
    identifier = getattr(source, "source_hash", "")
    key = (identifier, source.width, source.height, edge, bool(source.metadata.get("preview_only")))
    if len(identifier) == 64:
        with _lock:
            if key in _proxies:
                _proxies.move_to_end(key)
                return _proxies[key]
    h, w = source.rgb.shape[:2]
    scale = min(1.0, edge / max(h, w))
    if scale < 1:
        size = max(1, round(w * scale)), max(1, round(h * scale))
        small = cv2.resize(source.rgb, size, interpolation=cv2.INTER_AREA)
    else:
        small = source.rgb
    image = linear_to_srgb(small)
    np.clip(image, 0, 1, out=image)
    image.flags.writeable = False
    if len(identifier) == 64:
        with _lock:
            _proxies[key] = image
            while len(_proxies) > 3:
                _proxies.popitem(last=False)
    return image
