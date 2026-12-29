"""One source-space analysis per head, shared across scales and edits.

The existing local segmentation models supply ownership and alpha. These
orientation and light estimates are deterministic, with no generated hair.
Only compact, immutable fields survive. Reprojection uses the exact same
pixel-centre convention at every resolution and on both sides of each tile.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import hair_view as view
from .hair_view import smooth


@dataclass(frozen=True)
class Structure:
    frame: view.Frame
    rect: tuple
    alpha: np.ndarray
    axis: np.ndarray           # int8 double angle, independent of tangent sign
    coherence: np.ndarray
    disorder: np.ndarray
    crossing: np.ndarray
    highlight: np.ndarray
    sparse: np.ndarray
    edits: np.ndarray          # signed L* x 128, silk, strand, sheen, source L*
    levels: tuple
    texture: tuple | None
    has_ends: bool
    detached: bool

    def coverage(self):
        core = self.alpha >= 166
        if not np.any(core):
            return {}
        return {"person_hair_"+key+"_coverage": float(np.mean(getattr(self, key)[core] >= 100))
                for key in ("coherence", "crossing", "highlight", "sparse")}

    def tile(self, size, box):
        """Project only this bounded tile, never a full camera-size field."""
        data = self.edits
        h, w = size
        x, y, r, b = box
        sx, sy = data.shape[1]/w, data.shape[0]/h
        # Round offsets on the global grid before cropping. An integer tile
        # translation cannot perturb a half-bin interpolation decision.
        u = np.float32((np.arange(x, r, dtype=np.float64)+.5)*sx-.5)
        v = np.float32((np.arange(y, b, dtype=np.float64)+.5)*sy-.5)
        xx, yy = np.meshgrid(u, v)
        packed = cv2.remap(data, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.split(packed.astype(np.float32)*(1./128.))


def _byte(field):
    return np.uint8(np.rint(np.clip(field, 0., 1.)*255.))


def _blur(values, sigma):
    # Match variance with three running box filters. This keeps the cost
    # independent of the support radius on a large close-up.
    r = max(0, int(sigma-.5))
    wide = round(1.5*(sigma*sigma-r*(r+1))/(r+1))
    for i in range(3):
        edge = 2*(r+(i < wide))+1
        if edge > 1:
            values = cv2.boxFilter(values, -1, (edge, edge))
    return values


def _bands(y, mask, unit):
    data = np.dstack((y*mask, mask))

    def mean(width):
        total, support = cv2.split(_blur(data, max(1., width*unit)))
        return total/np.maximum(support, .03), support

    locks, _ = mean(.005)
    ribbon, coverage = mean(.014)
    ambient, _ = mean(.058)
    highlight = smooth((ribbon-ambient-.65)/5.70)*smooth((coverage-.48)/.45)
    return locks, ribbon, highlight, coverage


def _sample(tx, ty, data, reach, steps):
    from . import hair_gpu
    from .hair_colour import _shift
    result = hair_gpu.trace(tx, ty, data, reach, steps)
    if result is not None:
        return result
    detail_sum = np.zeros_like(tx)
    detail_mass = np.zeros_like(tx)
    total, mass = np.zeros_like(tx), np.zeros_like(tx)
    crossing = np.zeros_like(tx)
    repair = np.zeros_like(tx)
    for index, step in enumerate(steps):
        left = _shift(data, -step*tx, -step*ty)
        right = _shift(data, step*tx, step*ty)
        a, b = left[..., 0], right[..., 0]
        valid = smooth((reach-step)/2.)
        valid *= smooth((np.minimum(left[..., 2], right[..., 2])-.52)/.4)
        valid *= smooth((np.minimum(left[..., 3], right[..., 3])-.055)/.27)
        valid /= 1.+np.square((a-b)/6.)
        total += (.5*(a+b))*valid
        mass += valid
        if index < 3:
            f, g = left[..., 1], right[..., 1]
            trust = valid/(1.+np.square((f-g)/7.))
            detail_sum += .5*(f+g)*trust
            detail_mass += trust
        if index == 1:
            # Donors must bracket a local extremum on the same side.
            # Do not classify a smooth turn or a light boundary as a hair.
            p = a+left[..., 1]
            q = b+right[..., 1]
            diff = .5*(p+q)-(data[..., 0]+data[..., 1])
            contrast = np.abs(diff)-.55*np.abs(p-q)
            crossing = valid*smooth((contrast-.76)/3.8)
            repair = crossing*np.clip(diff, -20., 20.)

    return total, mass, detail_sum, detail_mass, crossing, repair


def _reconstruct(y, mask, unit, field, locks, ribbon, sparse):
    """Trace both ends of a real lock, retaining its finer parallel detail."""
    from .hair_colour import _luma_guide
    tx, ty, coherence = field
    ax, ay, detail = _luma_guide(y, .48)
    turn = np.abs(ax*ty-ay*tx)
    inner = smooth((mask-.53)/.42)*(1.-sparse)
    # Require a coherent parent bundle and a resolved obstruction. A soft
    # shadow and a genuine change in the tangent have distinct support.
    confidence = smooth((coherence-.12)/.40)
    anomaly = smooth((turn-.16)/.60)*smooth((detail-.12)/.48)
    disorder = _blur(anomaly, max(1.6, .011*unit))
    disorder = smooth((disorder-.015)/.25)*confidence*inner
    band = locks-ribbon
    # At the display scale, sub-lock irregularities and true fibres overlap.
    # Blend a short, dense tangent profile only where its two sides agree.
    # A coherent fibre retains its original phase, including on curved hair.
    fine = y-locks
    data = np.dstack((band, fine, mask, coherence))
    reach = cv2.distanceTransform(np.uint8(mask>.34), cv2.DIST_C, 3)
    steps = np.float32([max(1.25 + i*.90, length*unit)
                        for i, length in enumerate((.004, .009, .016, .024, .034))])
    total, mass, detail_sum, detail_mass, edge, delta = _sample(tx, ty, data, reach, steps)
    crossing = anomaly*confidence*inner*edge
    repair = anomaly*confidence*inner*delta
    along = total/np.maximum(mass, .08)
    steady = smooth((mass-.12)/1.12)*confidence*inner
    # Loosen only the difference across a broken run. Following the band
    # adds definition to existing continuous locks at fit-to-screen scale.
    difference = along-band
    activity = np.maximum(disorder, smooth((np.abs(difference)-.52)/2.7))
    mend = np.clip(difference, -10., 10.)*activity
    # A well resolved bundle can sustain a small contrast increase across
    # the shaft. On weak or tightly crossed material use less of this term.
    definition = np.clip(along*.76, -4., 6.)*smooth((np.abs(along)-.18)/1.25)
    definition *= 1.-.72*smooth((np.abs(along)-2.)/3.)
    support = smooth((detail_mass-.18)/1.30)
    across = np.maximum(disorder, smooth((turn-.06)/.48))
    predicted = detail_sum/np.maximum(detail_mass, .08)
    damp = (.25+.69*across)*np.clip(predicted-fine, -14., 14.)
    fibre = .22*(1.-across)*np.clip(predicted, -5., 6.)
    # At a resolved obstruction, the signed endpoint estimate already
    # contains the detail and the parent lock. Avoid paying for both.
    silk = steady*(mend+definition+support*(damp+fibre))
    silk += smooth(crossing/.56)*(repair-silk)
    return disorder, crossing, silk, repair


def analyse(image, alpha, unit, scalp=None):
    """Return packed direction, confidence, material maps and signed residuals."""
    from . import hair_colour, hair_ribbons
    mask = alpha.astype(np.float32)/255.
    light = cv2.cvtColor(image, cv2.COLOR_RGB2Lab)[..., 0].copy()
    # Mask before all local operations so a detached sitter cannot donate.
    light[alpha == 0] = 0.
    locks, ribbon, highlight, coverage = _bands(light, mask, unit)
    sparse = 1.-smooth((coverage-.38)/.52)*smooth((mask-.29)/.61)
    if scalp is not None:
        part = cv2.dilate(scalp, np.ones((3, 3), np.uint8))
        sparse = np.maximum(sparse, smooth(part/.38))
    # Avoid a dark outline where orientation filters straddle the matte.
    y = locks + smooth(mask/.65)*(light-locks)
    field = hair_colour._bundle_field(y, mask, max(.7, min(1.6, unit/390.)))
    tx, ty, coherence = field
    coherence = np.clip(coherence, 0., 1.)
    disorder, crossing, silk, repair = _reconstruct(y, mask, unit, field, locks, ribbon, sparse)
    shine = hair_ribbons.relief(y, mask, tx, ty, coherence, highlight, sparse, unit)
    axis = np.int8(np.rint(np.dstack((tx*tx-ty*ty, 2.*tx*ty))*127.))
    edits = np.int16(np.rint(np.dstack((silk, repair, shine, light))*128.))
    maps = (axis, _byte(coherence), _byte(disorder), _byte(crossing),
            _byte(highlight), _byte(sparse), edits)
    for a in maps:
        a.flags.writeable = False
    return maps


@view.memo(capacity=4)
def source_map(source, face, others=()):
    """Bound the shared maps to four recent heads, each at most 960² cells."""
    from . import hair_colour, hair_part
    from .vision import brightness
    d = hair_colour._support(source, face, others)
    if d is None:
        return None
    x, y, r, b = d.rect
    image = d.frame.photo(source)[y:b, x:r]
    alpha = d.matte
    levels = d.luminance
    excluded = hair_colour._groom_exclusion(source, face, others)
    if excluded is not None:
        alpha = np.where(excluded, 0, alpha)
        hair = image[alpha >= 166]
        if len(hair) < 75:
            return None
        samples = hair[::max(1, len(hair)//45000)].reshape(-1, 1, 3)
        levels = brightness(cv2.cvtColor(samples, cv2.COLOR_RGB2GRAY))
    texture = hair_colour._texture(image, alpha, d.frame.unit)
    part = None
    if isinstance(d.frame, view.Frame):
        part = hair_part.crown_support(source, face, others, d.frame, d.rect)
    unit = d.frame.unit
    ratio = min(1., 960./max(alpha.shape))
    if ratio < 1.:
        size = tuple(max(1, round(n*ratio)) for n in alpha.shape[::-1])
        # Premultiplied downsampling keeps neighbouring colours out.
        weight = alpha.astype(np.float32)/255.
        total = cv2.resize(image*weight[..., None], size, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
        image = total/np.maximum(weight[..., None], .01)
        alpha = _byte(weight)
        if part is not None:
            part = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
        unit *= ratio
    alpha.flags.writeable = False
    maps = analyse(image, alpha, unit, part)
    return Structure(d.frame, d.rect, alpha, *maps, levels, texture, d.ends is not None, excluded is not None)
