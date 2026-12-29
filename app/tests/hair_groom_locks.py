"""Check native silk renders at identical positions in the original and both edits.

Run from app/ with python -m tests.hair_groom_locks ../path/to/native-matrix
Use "protect" rows as negative controls. Inspect "tidy" rows visually alongside
the separate line measurements. A zero edit would have perfect retention.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .hair_groom_lines import RECORDS


def _blur(light, sigma):
    return cv2.GaussianBlur(light, (0, 0), sigma)


def _gradient(light):
    return [cv2.Sobel(light, -1, dx, 1 - dx, scale=.125) for dx in (1, 0)]


def _fibre_axes(src):
    # Estimate only on the source to avoid crediting invented texture or
    # realigned ridges in the edit.
    x, y = _gradient(_blur(src, .65))
    u = _blur(x * x - y * y, 3.)
    v = _blur(2. * x * y, 3.)
    trust = cv2.magnitude(u, v) / (_blur(x * x + y * y, 3.) + .005)
    theta = .5 * cv2.phase(u, v)
    return np.cos(theta), np.sin(theta), trust


def _links(a):
    # Count original neighbouring bright pairs, including those at a bend.
    return np.concatenate([(a[:, 1:] & a[:, :-1]).ravel(), (a[1:] & a[:-1]).ravel()])


def measure_lock(original, edited):
    """Signed derivatives preserve fibre phase. Ratios alone can hide shifts."""
    if edited.shape != original.shape or original.ndim != 2 or min(original.shape) < 48:
        raise ValueError("Supply matching L* crops of at least 48 pixels per side")
    nx, ny, trust = _fibre_axes(original)
    valid = trust > .31
    valid[:8] = valid[-8:] = valid[:, :8] = valid[:, -8:] = False

    def bands(light):
        x, y = _gradient(light - _blur(light, 1.25))
        across = x * nx + y * ny
        along = y * nx - x * ny
        x, y = _gradient(_blur(light, 2.))
        return across, along, x * nx + y * ny, _blur(light, 5.)[8:-8, 8:-8]

    a, b, c, d = bands(original)
    f, g, h, j = bands(edited)
    delta = edited - original
    out = {"pixels": int(valid.sum()), "dL": float(delta.mean()), "abs_dL": float(abs(delta).mean())}

    def compare(name, ref, current, where):
        u, v = ref[where].astype(np.float64), current[where].astype(np.float64)
        if len(u) < 32 or u @ u < 1.e-8:
            out[name] = out[name + "_corr"] = None
            return
        source_norm = np.linalg.norm(u)
        result_norm = np.linalg.norm(v)
        out[name] = result_norm / source_norm
        out[name + "_corr"] = u @ v / (source_norm * result_norm) if result_norm > 0 else None

    compare("fibre", a, f, valid)
    compare("along", b, g, valid)
    edge = np.quantile(abs(c[valid]), .85) if valid.any() else np.inf
    compare("edge", c, h, valid & (abs(c) >= edge))
    threshold = np.quantile(d, .75)
    old, new = _links(d >= threshold), _links(j >= threshold)
    links = int(old.sum() + new.sum())
    out["bright_links"] = (2 * int((old & new).sum()) / links
                           if links and np.ptp(d) > 1. else None)
    return out


def lock_crops(folder, regions, controls):
    """Yield native L* crops. Load each large portrait just once per look."""
    with (RECORDS / "hair-groom-sources.csv").open(encoding="utf-8") as stream:
        cases = {case: row["file_sha256"] for row in csv.DictReader(stream) for case in row["cases"].split()}
    with regions.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if settings["edge"] or any(settings["looks"].get(k) != {"hair_silk": v} for k, v in controls.items()):
        raise ValueError("Use --edge 0 --looks silk50,silk with other controls off")
    for result in sorted(folder.glob("*/result.json")):
        record = json.loads(result.read_text(encoding="utf-8"))
        selected = [r for r in rows if (r.get("source_sha256") or cases[r["case"]]) == record["source_sha256"]]
        if not selected:
            continue
        if not record.get("interior_pixels"):
            raise ValueError(f"Cannot measure {result.parent.name} without a detected hair interior")
        crops = []
        for r in selected:
            x, y, w, h = (int(r[key]) for key in ("x", "y", "width", "height"))
            if x < 0 or y < 0 or x+w > record["size"][0] or y+h > record["size"][1]:
                raise ValueError(f"Out of frame: {r['case']} {r['lock']}")
            crops.append((x, y, x+w, y+h))

        def load(name):
            with Image.open(result.parent / (name + ".png")) as im:
                if list(im.size) != record["size"]:
                    raise ValueError(f"Mismatched image size in {result.parent.name}/{name}")
                return [cv2.cvtColor(np.float32(im.crop(box).convert("RGB")) / 255.,
                                     cv2.COLOR_RGB2Lab)[..., 0] for box in crops]

        yield selected, load("original"), {v: load(k) for k, v in controls.items()}


def inspect(folder, regions=RECORDS / "hair-groom-locks.tsv"):
    controls = {"silk50": 50, "silk": 100}
    for selected, refs, looks in lock_crops(folder, regions, controls):
        for strength, edits in looks.items():
            for r, ref, edit in zip(selected, refs, edits):
                yield dict(case=r["case"], target=r["target"], lock=r["lock"], silk=strength,
                           **measure_lock(ref, edit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--regions", type=Path, default=RECORDS / "hair-groom-locks.tsv")
    args = parser.parse_args()
    count = 0
    for row in inspect(args.folder, args.regions):
        if not count:
            print(*row, sep="\t")
        print(*("NA" if v is None else round(v, 5) if isinstance(v, float) else v
                for v in row.values()), sep="\t")
        count += 1
    if not count:
        parser.error("No matching marks in this matrix")
