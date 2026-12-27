"""Qingying print balance, light leaks, film rebates and camera date imprint.

Finishing is deterministic, inside the frame and independent of film selection.
The public functions never mutate their source. The combined pass allocates
one RGB result, plus strips for the leak and small masks around the imprint.
"""
from __future__ import annotations

import cv2
import numpy as np

BORDERS = ("none", "white", "black", "135")
_LUMA = np.array([.2126, .7152, .0722], np.float32)


def print_balance(rgb: np.ndarray, warmth: float, tint: float, contrast: float) -> np.ndarray:
    """Enlarger-style colour balance and print contrast on encoded sRGB."""
    if not (warmth or tint or contrast):
        return rgb
    out = np.clip(rgb, 0, 1).astype(np.float32, copy=False)
    if warmth or tint:
        from .engine import linear_to_srgb, srgb_to_linear
        w, t = warmth / 100.0, tint / 100.0
        gains = np.exp(np.array([w * .18 + t * .06, -t * .12, -w * .18 + t * .06], np.float32))
        gains /= float(gains @ _LUMA)
        out = srgb_to_linear(out)
        out *= gains
        # A channel above one would enter the descending branch of smoothstep.
        np.minimum(out, 1., out=out)
        out = linear_to_srgb(out)
    if contrast:
        k = contrast / 100.0
        smooth = out * out * (3 - 2 * out)
        out += (smooth - out) * (k if k > 0 else .8 * k)
    return np.clip(out, 0, 1, out=out)


def _add_leak(out: np.ndarray, amount: float, seed: int) -> None:
    h, w = out.shape[:2]
    rng = np.random.default_rng(1000 + int(seed))
    side = int(rng.integers(0, 4))
    yy = np.arange(h, dtype=np.float32)[:, None] / h
    xx = np.arange(w, dtype=np.float32)[None, :] / w
    u = (xx, 1 - xx, yy, 1 - yy)[side]
    along = yy if side < 2 else xx
    centre = float(rng.uniform(.25, .75))
    spread = float(rng.uniform(.18, .35))
    band = np.exp(-((along - centre) / spread) ** 2)
    falloff = np.exp(-u / float(rng.uniform(.10, .22)))
    x, y = (falloff, band) if side < 2 else (band, falloff)
    colour = np.array([1., rng.uniform(.35, .55), rng.uniform(.08, .2)], np.float32)
    # Screen blend in bounded strips instead of a 2 × H × W coordinate grid.
    rows = max(1, 262144 // w)
    for first in range(0, h, rows):
        pixels = out[first:first + rows]
        glow = y[first:first + rows] * x
        for channel, value in enumerate(colour):
            dst = pixels[..., channel]
            leak = np.minimum(glow * value * (amount / 100.) * 1.9, 1.)
            dst += (1 - dst) * leak


def light_leak(rgb: np.ndarray, amount: float, seed: int = 0) -> np.ndarray:
    if amount <= 0:
        return rgb
    result = rgb.copy()
    _add_leak(result, amount, seed)
    return result


_SEGMENTS = {  # seven-segment digit masks: a b c d e f g
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
    "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcfgd", " ": "", "'": "",
}


def _draw_digit(canvas, ch, x, y, size, thick):
    w, h = size * .55, size
    seg = {"a": [(x, y), (x + w, y)], "b": [(x + w, y), (x + w, y + h / 2)], "c": [(x + w, y + h / 2), (x + w, y + h)],
           "d": [(x, y + h), (x + w, y + h)], "e": [(x, y + h / 2), (x, y + h)], "f": [(x, y), (x, y + h / 2)],
           "g": [(x, y + h / 2), (x + w, y + h / 2)]}
    if ch == "'":
        cv2.line(canvas, (int(x + w * .3), int(y)), (int(x + w * .1), int(y + h * .25)), 255, thick, cv2.LINE_AA)
        return w * .5
    slant = size * .12
    for s in _SEGMENTS.get(ch, ""):
        (x0, y0), (x1, y1) = seg[s]
        p0 = (int(x0 + slant * (1 - (y0 - y) / h)), int(y0))
        p1 = (int(x1 + slant * (1 - (y1 - y) / h)), int(y1))
        cv2.line(canvas, p0, p1, 255, thick, cv2.LINE_AA)
    return w + size * .35


def _add_stamp(out: np.ndarray, text: str, inset: float) -> None:
    h, w = out.shape[:2]
    short = min(h, w)
    margin = .057 * short + inset
    units = sum(.275 if ch == "'" else .9 for ch in text)
    size = min(max(6., short * .034), (w - 2 * margin) / (units + .15), h - 2 * margin)
    if size < 1.:
        return
    pad = int(np.ceil(size * .85)) + 2
    x = w - margin - units * size
    y = h - margin - size
    x0 = max(0, int(x) - pad)
    x1 = min(w, int(w - margin) + pad)
    y0 = max(0, int(y) - pad)
    y1 = min(h, int(h - margin) + pad)
    region = out[y0:y1, x0:x1]
    # Supersample small seven-segment digits, including the apostrophe.
    scale = 3 if size < 30 else 1
    shape = (region.shape[0] * scale, region.shape[1] * scale)
    mask = np.zeros(shape, np.uint8)
    thick = max(1, int(round(size * scale * .079)))
    cursor = (x - x0) * scale
    for ch in text:
        cursor += _draw_digit(mask, ch, cursor, (y - y0) * scale, size * scale, thick)
    if scale != 1:
        mask = cv2.resize(mask, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_AREA)
    alpha = mask.astype(np.float32) / 255.
    glow = cv2.GaussianBlur(alpha, (0, 0), max(.85, size * .16))
    colour = np.array([1., .55, .18], np.float32)
    region += (colour - region) * alpha[..., None] * .93
    region += (1. - region) * glow[..., None] * colour * .60
    np.clip(region, 0, 1, out=region)


def date_stamp(rgb: np.ndarray, text: str, inset: float = 0.0) -> np.ndarray:
    """Amber date, kept inside the selected frame."""
    if not text:
        return rgb
    result = rgb.copy()
    _add_stamp(result, text, inset)
    return result


def _paper_border(out: np.ndarray, style: str) -> None:
    """The rectangular feather is separable, so blend only the edge strips."""
    h, w = out.shape[:2]
    short = min(h, w)
    margin = max(1, int(round(short * .045)))
    sigma = max(.6, short * .0015)
    colour = np.array([.96, .955, .94] if style == "white" else [.04, .04, .045], np.float32)
    for plane in (out, out.swapaxes(0, 1)):
        length = plane.shape[0]
        if length <= 2 * margin:
            plane[:] = colour
            continue
        weight = np.ones((1, length), np.float32)
        weight[:, :margin] = 0.
        weight[:, -margin:] = 0.
        weight = cv2.GaussianBlur(weight, (0, 0), sigma).ravel()
        count = min(length // 2, margin + int(np.ceil(4 * sigma)) + 1)
        edge_alpha = (1. - weight[:count, None, None]).clip(0, 1)
        for edge in (plane[:count], plane[::-1][:count]):
            edge += (colour - edge) * edge_alpha


def _sprockets(out: np.ndarray) -> None:
    """135-style rebate with evenly spaced rounded perforations on both sides."""
    h, w = out.shape[:2]
    surface = out if w >= h else out.swapaxes(0, 1)
    short, length = surface.shape[:2]
    edge = max(1, round(short * .13))
    count = max(1, round(length / (edge * 1.26)))
    pitch = length / count
    hole_width = max(1, round(edge * .50))
    hole_height = max(1, round(edge * .37))
    r = max(1, round(edge * .05))
    field = np.zeros((edge, length), np.uint8)
    for i in range(count):
        center = round((i + .5) * pitch)
        x0 = center - hole_width // 2
        x1 = x0 + hole_width - 1
        y0 = (edge - hole_height) // 2
        y1 = y0 + hole_height - 1
        if min(hole_width, hole_height) <= 2 * r:
            cv2.rectangle(field, (x0, y0), (x1, y1), 255, -1)
            continue
        cv2.rectangle(field, (x0 + r, y0), (x1 - r, y1), 255, -1)
        cv2.rectangle(field, (x0, y0 + r), (x1, y1 - r), 255, -1)
        for x in (x0 + r, x1 - r):
            for y in (y0 + r, y1 - r):
                cv2.circle(field, (x, y), r, 255, -1, cv2.LINE_AA)
    alpha = field.astype(np.float32) / 255.
    stock = (.045, .041, .038)
    holes = (.925, .909, .874)
    for channel, (dark, clear) in enumerate(zip(stock, holes)):
        strip = dark + (clear - dark) * alpha
        if edge >= 10:
            strip[-1] = dark * 1.55
        surface[:edge, :, channel] = strip
        surface[-edge:, :, channel] = strip[::-1]


def _add_border(out: np.ndarray, style: str) -> None:
    if style == "135":
        _sprockets(out)
    elif style in ("white", "black"):
        _paper_border(out, style)
    elif style != "none":
        raise ValueError("胶片边框样式无效")


def border(rgb: np.ndarray, style: str) -> np.ndarray:
    if style == "none":
        return rgb
    result = rgb.copy()
    _add_border(result, style)
    return result


def finish(rgb: np.ndarray, p: dict, date_text: str = "") -> np.ndarray:
    amount = float(p.get("film_leak", 0.0))
    style = p.get("film_border", "none")
    stamp = bool(p.get("film_date") and date_text)
    if not (amount or style != "none" or stamp):
        return rgb
    out = rgb.copy()
    if amount:
        _add_leak(out, amount, int(p.get("film_leak_seed", 0)))
    _add_border(out, style)
    if stamp:
        short = min(rgb.shape[:2])
        inset = {"none": 0., "white": short * .045, "black": short * .045, "135": short * .13}[style]
        _add_stamp(out, date_text, inset)
    return out
