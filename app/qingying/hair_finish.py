"""Finish real strands inside the semantic hair mask, in display sRGB.

Local fill, cleanup and traced hairline movement remain independent of these
sliders. Guarded pixels and the background are excluded from neighbourhood
statistics as well as the final write.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os

import cv2
import numpy as np

from .hair_masks import face_protect_mask, remembered_faces
from .segmentation import semantic_mask

LABELS = {"hair_gloss":"光泽", "hair_smooth":"柔顺", "hair_detail":"发丝层次",
          "hair_silver":"淡化亮白细丝", "hair_tone":"发色冷暖", "hair_depth":"发色深浅",
          "hair_uniform":"发色统一", "hair_chroma":"发色饱和度"}


def hair_weight(doc, state):
    weight = semantic_mask(doc, "hair", conservative=True)
    if doc.alpha is not None:
        weight[doc.alpha < .999999] = 0.
    faces = remembered_faces(state)
    if faces:
        guard, _ = face_protect_mask(weight.shape, faces)
        if guard is not None:
            weight[guard > 0] = 0.
    return weight


def _luma(rgb):
    return rgb[..., 0]*.2126 + rgb[..., 1]*.7152 + rgb[..., 2]*.0722


def _masked_mean(y, support, sigma):
    """Normalized convolution. Explicit kernel size gives each strip the
    same sampling phase and ensures that neighbouring halos are sufficient.
    """
    radius = math.ceil(sigma*3.5)
    size = (2*radius+1,)*2
    divisor = cv2.GaussianBlur(support, size, sigma)
    mean = cv2.GaussianBlur(y*support, size, sigma)
    return np.divide(mean, divisor, out=y.copy(), where=divisor > 1e-5)


def _ridge(y, support, scale):
    """Opposite dark flanks distinguish a neutral thread from a bright edge.

    No padding or reflection is allowed to invent a second flank. A single
    supported direction suffices, so crossing individual strands survive.
    """
    step = max(2, round(2.25*scale))
    diagonal = max(1, round(step*.7071))
    height, width = y.shape
    strength = np.zeros_like(y)
    for dx, dy in ((step, 0), (0, step), (diagonal, diagonal), (-diagonal, diagonal)):
        x, z = abs(dx), abs(dy)
        if width <= 2*x or height <= 2*z:
            continue
        center = np.s_[z:height-z, x:width-x]
        left = np.s_[z-dy:height-z-dy, x-dx:width-x-dx]
        right = np.s_[z+dy:height-z+dy, x+dx:width-x+dx]
        flank = y[center] - np.maximum(y[left], y[right])
        flank *= np.minimum(support[left], support[right])
        np.maximum(strength[center], flank, out=strength[center])
    return np.clip((strength-.025)*8., 0., 1.)


def _light(block, p, scale, support, core):
    """Filter the complete halo, but blend only rows that will be written."""
    full_y = _luma(block)
    block = block[core]
    y = full_y[core]
    diff = np.zeros_like(y)
    if p["hair_smooth"] or p["hair_detail"]:
        fine = _masked_mean(full_y, support, max(.55, .65*scale))[core]
        diff += p["hair_detail"]*.006*(y-fine)
    if p["hair_smooth"] or p["hair_gloss"] or p["hair_silver"]:
        broad = _masked_mean(full_y, support, max(1.3, 3.4*scale))[core]
        if p["hair_smooth"]:
            band = broad-fine
            diff += p["hair_smooth"]*.006*band*np.exp(-np.square(band*8.))
        if p["hair_gloss"] or p["hair_silver"]:
            highlight = np.maximum(0., y-broad)
            if p["hair_gloss"]:
                diff += p["hair_gloss"]*.01*(.21*broad*(1.-broad)+.37*highlight)*(1.-y)
        if p["hair_silver"]:
            r, g, b = block[..., 0], block[..., 1], block[..., 2]
            chroma = np.maximum(np.maximum(r, g), b)-np.minimum(np.minimum(r, g), b)
            neutral = np.clip(1.-chroma/.15, 0., 1.)
            isolated = np.clip((highlight-.058)*5., 0., 1.)*np.clip((y-.37)*4., 0., 1.)
            dark = np.clip((.60-broad)*4, 0., 1.)
            thread = isolated*neutral*dark
            if np.any(thread > 0.):
                diff -= p["hair_silver"]*.0068*thread*highlight*_ridge(full_y, support, scale)[core]
    if p["hair_depth"]:
        diff += (p["hair_depth"]*.0036)*np.sqrt(np.maximum(y, 0.))*(1.-y)
    return y, diff


def _band(block, p, ref, scale, support, core=np.s_[:, :]):
    """Keep the original float32 operation order, including the Lab delta."""
    y, diff = _light(block, p, scale, support, core)
    block = block[core]
    v = np.empty_like(block)
    for i in range(3):
        np.add(block[..., i], diff, out=v[..., i])
    if p["hair_tone"] or p["hair_chroma"] or p["hair_uniform"]:
        # OpenCV Lab quantises the input. Apply only the *difference* between
        # two inverse transforms, so black strands and specular peaks stay clean.
        np.clip(v, 0., 1., out=v)
        lab = cv2.cvtColor(v, cv2.COLOR_RGB2Lab)
        before = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        # Two column vectors avoid NumPy's strided (..., 2) broadcasting
        # over an interleaved (..., 3) Lab image. Keep both factors separate.
        tone = np.array([.034, .104], np.float32)*p["hair_tone"]
        for i in (0, 1):
            channel = lab[..., i+1]
            if p["hair_uniform"]:
                channel += (ref[i]-channel)*p["hair_uniform"]*.0052
            if p["hair_chroma"]:
                channel *= 1.+p["hair_chroma"]*.009
            if p["hair_tone"]:
                channel += tone[i]
        colour = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        colour -= before
        del before, lab, channel
        strength = np.clip(y/.145, 0., 1.)*np.clip((1.-y)/.17, 0., 1.)
        for i in range(3):
            v[..., i] += colour[..., i]*strength
    return np.clip(v, 0., 1., out=v)


_STRIP_ROWS = 256
_PARALLEL_PIXELS = 4_000_000
_PARALLEL_STRIP = 128_000


def _rectangles(mask, y, pad):
    """Return the work halo, inner rows, inner columns and output for each run."""
    width = mask.shape[1]
    # A face or empty background often separates two locks. Skip only
    # spans of exactly zero support, never threshold soft strands.
    active = mask[y:y+_STRIP_ROWS] > 0.
    cols = np.flatnonzero(np.any(active, axis=0))
    if not len(cols):
        return [], 0
    x0, x1 = max(0, int(cols[0])-pad), min(width, int(cols[-1])+1+pad)
    gaps = np.flatnonzero(np.diff(cols) > max(192, pad*4, width//12))+1
    rectangles = []
    pixels = 0
    for run in np.split(cols, gaps) if gaps.size else (cols,):
        left, right = int(run[0]), int(run[-1])+1
        rows = np.flatnonzero(np.any(active[:, left:right], axis=1))
        first, last = y+int(rows[0]), y+int(rows[-1])+1
        # Preserve the original OpenCV SIMD phase at the left and
        # scalar tail at the right. A new internal edge has enough
        # padding for both a full Gaussian radius and a vector tail.
        x = x0 + max(0, left-pad-x0)//64*64
        top = max(0, first-pad)
        work = np.s_[top:last+pad, x:min(x1, right+max(64, pad))]
        target = np.s_[first:last, left:right]
        core = np.s_[first-top:last-top, :]
        rectangles.append((work, core, slice(left-x, right-x), target))
        pixels += (last-first)*(right-left)
    return rectangles, pixels


def _run_strips(mask, pad, apply, checkpoint):
    """Pair substantial strips only. Workers never call the UI checkpoint."""
    parallel = (mask.size >= _PARALLEL_PIXELS and (os.cpu_count() or 1) > 2)
    pool = pending = None
    try:
        for y in range(0, len(mask), _STRIP_ROWS):
            checkpoint()
            rectangles, pixels = _rectangles(mask, y, pad)
            if not rectangles:
                continue
            if not parallel or pixels < _PARALLEL_STRIP:
                apply(rectangles)
                continue
            if pending is None:
                pending = rectangles
                continue
            # A sparse photo or an ordinary preview needs no worker at all.
            try:
                if pool is None:
                    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HairFinish")
                task = pool.submit(apply, pending)
            except (OSError, RuntimeError, MemoryError):
                # Thread creation may fail after enqueue. Cancel unstarted
                # work, then use this thread for the rest of the photograph.
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
                    pool = None
                parallel = False
                apply(pending)
                apply(rectangles)
            else:
                apply(rectangles)
                task.result()  # Rendering errors must reach the caller.
            pending = None
        if pending is not None:
            apply(pending)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def hair_finish(doc, rgb, p, state, checkpoint):
    if not any(p[key] for key in LABELS):
        return rgb
    mask = hair_weight(doc, state)
    step = max(1, max(mask.shape)//512)
    sample_mask = mask[::step, ::step] > .55
    if not sample_mask.any():
        return rgb
    ref = None
    if p["hair_uniform"]:
        sample = rgb[::step, ::step][sample_mask]
        ref = np.median(cv2.cvtColor(sample.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab)[:, 0, 1:], axis=0)
    scale = min(4., max(mask.shape)/1800.)
    pad = math.ceil(3.5*max(1.3, 3.4*scale))+1
    result = rgb.copy()

    def apply(rectangles):
        # Overlapping halos read from immutable arrays. Output rows are
        # disjoint even when an adjacent strip runs concurrently.
        for work, core, columns, target in rectangles:
            v = _band(rgb[work], p, ref, scale, mask[work], core)[:, columns]
            src, dest, weight = rgb[target], result[target], mask[target]
            v -= src
            for i in range(3):
                np.add(src[..., i], v[..., i]*weight, out=dest[..., i])
            del v

    _run_strips(mask, pad, apply, checkpoint)
    return result
