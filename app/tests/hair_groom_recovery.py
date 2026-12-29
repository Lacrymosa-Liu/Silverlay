"""Add a known fine line to a real native lock and test isolated silk.

This counterfactual tests the local L* repair with perfect coverage. The
unaltered source is the reference. Real clean/edited portrait comparisons
and the line and lock reports are still required for visual acceptance.
"""
import argparse
from pathlib import Path

import numpy as np

from qingying import hair_colour

from .hair_groom_locks import RECORDS, _blur, _fibre_axes, lock_crops


def _occlusion(light, angle, width, sign):
    # Estimate the dominant axis before adding anything. The tested
    # implementation does not choose the orientation or test pixels.
    nx, ny, confidence = _fibre_axes(light)
    theta = .5 * np.arctan2(np.sum(2. * nx * ny * confidence),
                            np.sum((nx * nx - ny * ny) * confidence))
    theta += np.deg2rad(angle)
    y, x = np.indices(light.shape, np.float32)
    y -= (light.shape[0] - 1.) * .5
    x -= (light.shape[1] - 1.) * .5
    u = x * np.cos(theta) + y * np.sin(theta)
    v = y * np.cos(theta) - x * np.sin(theta)
    curve = u + .002 * v * v + 1.5 * np.sin(.054 * v)
    inside = (abs(x) < light.shape[1] / 2. - 13.) & (abs(y) < light.shape[0] / 2. - 13.)
    core = inside & (abs(curve) <= 1.5)
    shoulder = inside & (abs(curve) >= 2.5) & (abs(curve) <= 6.)
    extra = sign * 21. * np.exp(-.5 * (curve / width)**2)
    return np.float32(np.clip(light + extra, 0., 100.)), core, shoulder


def _score(reference, repaired, core, shoulder):
    error = abs(repaired - reference)
    # A narrow streak can disappear because the entire lock was blurred.
    a, b = [(im - _blur(im, .95))[core] for im in (reference, repaired)]
    phase = np.corrcoef(a, b)[0, 1] if min(a.std(), b.std()) > 1.e-5 else None
    return dict(core_L=float(error[core].mean()), side97_L=float(np.quantile(error[shoulder], .97)),
                phase=None if phase is None else float(phase))


def assess(light, scale):
    """Return paired measurements of both signs and two incidence angles."""
    if light.ndim != 2 or min(light.shape) < 48:
        raise ValueError("Expected an L* crop at least 48 pixels on each side")
    mask = np.ones(light.shape, np.float32)
    for angle, width in ((32, .78), (-71, 1.12)):
        for sign in (1, -1):
            photo, core, shoulder = _occlusion(light, angle, width, sign)
            lab = np.dstack((photo, np.zeros_like(photo), np.zeros_like(photo)))
            for silk in (0, 100):
                if silk:
                    hair_colour._flow(lab, mask, scale, {"hair_silk": silk})
                yield dict(scale=scale, angle=angle, sigma=width, sign=sign, silk=silk,
                           **_score(light, lab[..., 0], core, shoulder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--regions", type=Path, default=RECORDS / "hair-groom-locks.tsv")
    parser.add_argument("--scale", type=float, default=1., help="Fixed test scale from 0.68 to 3.7")
    args = parser.parse_args()
    if not .68 <= args.scale <= 3.7:
        parser.error("Unsupported test scale")
    count = 0
    seen = set()
    for folder in args.folders:
        for selected, originals, _ in lock_crops(folder, args.regions, {}):
            for region, original in zip(selected, originals):
                # Some portraits also appear as controls in another matrix.
                key = region["case"], region["lock"]
                if key in seen or region["target"] == "boundary":
                    continue
                seen.add(key)
                for result in assess(original, args.scale):
                    if not count:
                        print("case", "lock", *result, sep="\t")
                    print(region["case"], region["lock"],
                          *("NA" if v is None else round(v, 5) for v in result.values()), sep="\t")
                    count += 1
    if not count:
        parser.error("No matching interior locks in these matrices")
