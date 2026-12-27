"""Experimental hair-only edit gate. NOT integrated with Qingying.
Person alpha is not semantic hair. Caller must provide independent semantic hair
confidence, explicit edit selection, skin/face protection and oriented-source
coordinate identity. Designed for hair-only colour/texture edits, NOT external
flyaway cleanup (which intentionally edits visible background).
"""
import numpy as np


def plane(value, shape, name):
    if value is None:
        raise ValueError(name + ' is required; person alpha alone is insufficient')
    a = np.asarray(value)
    if a.dtype.kind not in 'fiu' or a.shape != shape or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
        raise ValueError(name + ' must be finite HxW [0,1] in the same coordinates')
    return a.astype(np.float32, copy=False)


def hair_edit_gate(person_alpha, semantic_hair, selection, protected, source_alpha, *, coordinate_space, shape):
    if coordinate_space != 'oriented_source_pre_geometry':
        raise ValueError('Unverified coordinate space; resample explicitly before calling')
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError('Invalid image shape')
    pa, hair, sel, protect, sa = [plane(v, shape, n) for v,n in zip(
        [person_alpha, semantic_hair, selection, protected, source_alpha],
        ['person_alpha','semantic_hair','selection','protected','source_alpha'])]
    # Conservative confidence floor, no dilation of semantic support; any
    # protection value blocks edits. Original transparency is not replaced.
    gate = np.minimum(np.minimum(pa, hair), sel).copy()
    gate[(hair < .9) | (protect > 0) | (sa < .999999)] = 0
    return gate


def blend_hair_edit(rgb, candidate, gate):
    source = np.asarray(rgb)
    changed = np.asarray(candidate)
    if source.dtype != np.float32 or source.ndim != 3 or source.shape[-1] != 3 or min(source.shape[:2]) < 1:
        raise ValueError('Require display-sRGB float32 HxWx3')
    if changed.shape != source.shape or not np.isfinite(source).all() or not np.isfinite(changed).all():
        raise ValueError('Invalid candidate/source')
    if np.any(source < 0) or np.any(source > 1) or np.any(changed < 0) or np.any(changed > 1):
        raise ValueError('RGB must be [0,1]')
    g = plane(gate, source.shape[:2], 'gate')
    out = source.copy()
    active = g > 0
    # Indexed writes preserve ALL protected/outside pixels bit-for-bit.
    out[active] = source[active] + (changed[active]-source[active])*g[active,None]
    return out
