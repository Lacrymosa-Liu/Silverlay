"""Rebuild the local colour response tables. Development only, Python 3.13.

This script deliberately does not download, install, or execute a remote
checkout. Supply a verified local source archive as described in docs/FILM.md.
The image editor does not import this module or any of its build dependencies.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import zipfile

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

VERSION = "3bb2c2d2801ff68b92019cf1dbcbb133d60832bc"
ARCHIVE_SHA256 = "b2aca043227bb76f7f09eef4466cd8f9410f0cd5832ae2f4d045b80cb13b328f"
URL = "https://github.com/andreavolpato/spektrafilm"
SIDE = 49
MAX_LIGHT = 8.0
LOG_SCALE = 32.0
LUMA = np.array([0.2126, 0.7152, 0.0722])
DIR_STRENGTH = 0.56
LICENSE = "SPEKTRAFILM_LICENSE.txt"

CHANGELOG = f"""Derived from spektrafilm by Andrea Volpato
{URL}
Licensed CC BY-SA 4.0. See {LICENSE} in this folder.
Modified by Qingying contributors. No affiliation or endorsement implied.

Qingying spectral print v1
Source revision {VERSION} (spektrafilm 0.3.4).
All 20 filming profiles and 8 printing profiles are sampled offline. For the
16 negative films we use all 8 print stocks, for the 4 reversal films we
scan directly. The profile names and IDs are retained. No profile was
modified in place. The supplied data is a derivative, not a profile dump.
The original notice and license file is preserved verbatim.

The simulator uses linear sRGB input, encoded sRGB output, deterministic
LUT mode, non-spatial DIR strength {DIR_STRENGTH}, and a CAM16-UCS lightness knee at 0.75.
Qingying adjusts scan luminance, compresses extreme chroma, and samples a
{SIDE}-point log grid per axis into 16-bit tables. See tools/bake_film.py for
all processing. Dynamic exposure, glow, grain, balance and frame finishing
are applied in the editor, separately from this data. These are not results
of the separate SpektraLab Vulkan renderer.
"""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scan_for_display(rgb: np.ndarray, linear: np.ndarray) -> np.ndarray:
    """Maintain texture in the shadows of already developed photographs.

    Retain the simulated hue, and mix a shoulder-compressed reference
    luminance into the print lightness. Avoid per-channel clipping by
    shortening the chroma vector as it approaches the sRGB gamut boundary.
    """
    y = np.maximum(linear @ LUMA, 0)
    over = np.maximum(0, y - .55)
    y = np.minimum(y, .55) + over / (1 + over / .45)
    reference = np.where(y > .0031308, 1.055 * y ** (1 / 2.4) - .055, 12.92 * y)
    paper = rgb @ LUMA
    target = .5 * (reference + paper) + .08 * paper ** 2
    shoulder = np.maximum(0, target - .92)
    target = np.minimum(target, .92) + shoulder / np.sqrt(1 + (shoulder / .08) ** 2)
    chroma = rgb - paper[..., None]
    relative = np.maximum(chroma.max(-1) / np.maximum(1e-9, 1 - target),
                          -chroma.min(-1) / np.maximum(1e-9, target))
    excess = np.maximum(0, relative - .84)
    scale = (.84 + excess / np.sqrt(1 + (excess / .16) ** 2)) / np.maximum(relative, .84)
    return np.clip(target[..., None] + chroma * scale[..., None], 0, 1)


def simulator(film_id: str, paper_id: str):
    from spektrafilm.runtime.api import Simulator, digest_params, init_params

    # The upstream API always constructs both profile objects. A reversal
    # scan does not execute the printing stage, so this argument is inert.
    p = init_params(film_id, paper_id or "kodak_portra_endura")
    p.io.input_color_space = p.io.output_color_space = "sRGB"
    p.io.input_cctf_decoding = False
    p.io.output_cctf_encoding = True
    p.io.scan_film = p.film.info.type == "positive"
    p.io.output_gamut_compress = replace(p.io.output_gamut_compress,
                                         lightness_compression=(.75, 1., 2.2))
    p.debug.lut_mode = True
    p.film_render.dir_couplers.amount = DIR_STRENGTH
    if p.io.scan_film != (not paper_id):
        raise ValueError(f"Invalid stock combination: {film_id} / {paper_id}")
    return Simulator(digest_params(p))


def pack_table(cube: np.ndarray) -> bytes:
    """Reversible encoding of the quantised table, for fast ZIP decompression.

    Three-axis finite differences modulo 65536, signed zig-zag, then
    separate low/high byte planes. Most high bytes become zero.
    """
    if not np.isfinite(cube).all() or cube.min() < 0. or cube.max() > 1.:
        raise ValueError("Invalid simulation result")
    q = np.rint(cube * 65535).astype("<u2")
    for axis in (0, 1, 2):
        a = q.swapaxes(axis, 0)
        a[1:] -= a[:-1]
    signed = q.view("<i2").astype(np.int32)
    zigzag = ((signed << 1) ^ (signed >> 31)).astype("<u2")
    return zigzag.view(np.uint8).reshape(-1, 2).T.tobytes()


def profile_list(source: Path) -> dict:
    catalog = {"films": [], "papers": []}
    for path in sorted((source / "src/spektrafilm/data/profiles").glob("*.json")):
        data = path.read_bytes()
        item = json.loads(data)
        info = item["info"]
        group = {"filming": "films", "printing": "papers"}[info["stage"]]
        assert path.stem == info["stock"]
        catalog[group].append({
            "id": path.stem, "name": info["name"], "type": info["type"],
            "target_print": info.get("target_print"), "use": info["use"],
            "antihalation": info["antihalation"], "sha256": digest(data),
            "version": item["metadata"]["version"],
        })
    if (len(catalog["films"]), len(catalog["papers"])) != (20, 8):
        raise RuntimeError("Unexpected profile catalogue")
    return catalog


def generate(source: Path, output: Path) -> None:
    sys.path.insert(0, str(source / "src"))
    catalog = profile_list(source)
    manifest = {
        "version": 1, "backend": "Qingying spectral print v1",
        "attribution": "Derived from spektrafilm by Andrea Volpato. Modified by Qingying contributors.",
        "license": "CC BY-SA 4.0", "source": URL, "revision": VERSION,
        "archive_sha256": ARCHIVE_SHA256, "profile_catalog": catalog,
        "grid": {"side": SIDE, "max_light": MAX_LIGHT, "log_scale": LOG_SCALE,
                 "encoding": "uint16, BGR axes / RGB output, delta-xyz, zigzag, LE planes"},
        "tables": {},
    }
    levels = np.expm1(np.linspace(0, 1, SIDE) * np.log1p(LOG_SCALE * MAX_LIGHT)) / LOG_SCALE
    rgb = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1)[..., ::-1]
    source_pixels = rgb.copy().reshape(-1, SIDE, 3)
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        shutil.copyfile(source / LICENSE, stage / LICENSE)
        (stage / "CHANGELOG.txt").write_bytes(CHANGELOG.encode("utf-8"))
        with zipfile.ZipFile(stage / "responses.zip", "w") as archive:
            def write(name: str, data: bytes) -> None:
                # Deterministic timestamps keep independently built ZIPs comparable.
                archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED,
                                 compresslevel=7)

            for stock in catalog["films"]:
                film = stock["id"]
                papers = [""] if stock["type"] == "positive" else [p["id"] for p in catalog["papers"]]
                for paper in papers:
                    key = film + "__" + (paper or "direct")
                    print(f"{len(manifest['tables']) + 1:3d}/132  {key}", flush=True)
                    processor = simulator(film, paper)
                    result = processor.process(source_pixels)
                    cube = scan_for_display(result, source_pixels).reshape(SIDE, SIDE, SIDE, 3)
                    packed = pack_table(cube)
                    write(key + ".bin", packed)
                    manifest["tables"][key] = digest(packed)
            if len(manifest["tables"]) != 132:
                raise RuntimeError("Missing response tables")
            (stage / "manifest.json").write_bytes(
                (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
            for name in ("manifest.json", "CHANGELOG.txt", LICENSE):
                write(name, (stage / name).read_bytes())

        for name in (LICENSE, "CHANGELOG.txt", "responses.zip", "manifest.json"):
            (stage / name).replace(output / name)


def verify(source: Path, output: Path, report: Path) -> None:
    """Compare runtime interpolation to independent, unquantised simulations."""
    sys.path[:0] = [str(source / "src"), str(Path(__file__).resolve().parents[1])]
    from qingying import film_cpu

    film_cpu.DATA = output.resolve()
    stocks = profile_list(source)
    rng = np.random.default_rng(184)
    seeds = rng.random((2, 4096, 3))
    seeds[1] = np.expm1(seeds[1] * np.log1p(LOG_SCALE * MAX_LIGHT)) / LOG_SCALE
    rgb = seeds.astype(np.float32)
    rows = []
    for stock in stocks["films"]:
        papers = [""] if stock["type"] == "positive" else [p["id"] for p in stocks["papers"]]
        for paper in papers:
            name = stock["id"] + "__" + (paper or "direct")
            print(f"Checking {name}", flush=True)
            simulator_rgb = simulator(stock["id"], paper).process(rgb)
            reference = scan_for_display(simulator_rgb, rgb.astype(np.float64))
            result = film_cpu._lookup(rgb, film_cpu._table(name))
            errors = np.abs(reference - result) * 255.
            for domain, error in zip(("linear_0_1", "log_0_8"), errors):
                rows.append({"table": name, "domain": domain,
                             "samples": error.shape[0], "mae_8bit": float(error.mean()),
                             "p99_8bit": float(np.percentile(error, 99)),
                             "max_8bit": float(error.max())})
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for domain in ("linear_0_1", "log_0_8"):
        subset = [r for r in rows if r["domain"] == domain]
        print("Domain", domain, "average MAE", np.mean([r["mae_8bit"] for r in subset]),
              "worst p99", max(r["p99_8bit"] for r in subset),
              "worst component", max(r["max_8bit"] for r in subset))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Verified upstream source .tar.gz")
    parser.add_argument("output", type=Path, help="Development output folder")
    parser.add_argument("--verify", type=Path, metavar="METRICS.csv",
                        help="Verify the existing response tables instead of rebuilding them")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13):
        sys.exit("Use Python 3.13 in a separate build environment.")
    if digest(args.archive.read_bytes()) != ARCHIVE_SHA256:
        sys.exit("This is not the verified spektrafilm archive. See docs/FILM.md.")
    with tempfile.TemporaryDirectory(dir=args.archive.parent) as work:
        with tarfile.open(args.archive, "r:gz") as archive:
            archive.extractall(work, filter="data")
        source = Path(work) / f"spektrafilm-{VERSION}"
        if args.verify:
            verify(source, args.output, args.verify)
        else:
            generate(source, args.output)


if __name__ == "__main__":
    main()
