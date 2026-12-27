"""Regenerate the offline Lensfun-derived coefficient tables.

Development only, with lensfunpy 1.18.0 and NumPy 2.2.6. Input is the four
pinned files listed in qingying/optics_data/README.md. No network access.
"""
from __future__ import annotations

import argparse
import zipfile
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import lensfunpy as lf
import numpy as np

REVISION = "4305b30012fc9fff7fe167dafd140116837be698"
FILES = {
    "mil-canon.xml": "2de8e9467a6af6f83cc9da834d3d3b94d1aaf54519f60c68ac6bc02780a77516",
    "mil-fujifilm.xml": "f34c9cffcd2e1b3065360d0c041e7c0b25dbf7331baaa80b95dc10e48a4d9253",
    "slr-canon.xml": "72d6f2733bc5eae96aae2f59cb46eee24f27a8c754232922dd8dff8191b8ee28",
    "COPYING.CC_BY-SA_3.0": "3f941b3b89cf7b8370ceb83cc76d2120d471b58735d8ca60238a751a48d7f72f",
}
TYPES = {
    "RAF": ("Fujifilm X", 1.534, ("XF", "XC")),
    "CR3": ("Canon RF", 1.613, ("Canon RF", "Canon EF-S")),
}
F_STOPS = (
    1, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 2.8, 3.2, 3.5, 4,
    4.5, 4.8, 5, 5.6, 6.3, 6.4, 6.7, 7.1, 7.2, 8, 9, 10, 11, 12.8, 13, 14,
    16, 18, 20, 22, 25, 29, 32, 36, 40, 45, 51, 57, 64,
)
DISTANCE = 10.


def read_database(source, prefixes):
    """Keep centred rectilinear profiles and convert XML schema 2 to 1."""
    root = ET.parse(source).getroot()
    root.attrib["version"] = "1"
    for lens in root.findall("lens"):
        model = lens.findtext("model", "")
        if (not model.startswith(prefixes) or "+" in model or
                lens.findtext("type", "rectilinear") != "rectilinear" or
                lens.find("center") is not None):
            root.remove(lens)
            continue
        for calibration in lens.findall("calibration"):
            for row in list(calibration):
                if row.get("model") == "acm":
                    calibration.remove(row)
                elif "real-focal" in row.attrib:
                    ET.SubElement(calibration, "real-focal-length", {
                        "real-focal": row.attrib.pop("real-focal"), "focal": row.get("focal"),
                    })
    return lf.Database(xml=ET.tostring(root, encoding="unicode"),
                       load_common=False, load_bundled=False)


def samples(lens, crop, focal, distortion):
    """Fit the native inverse map along the half diagonal, including scale."""
    width, height = 3073, 2049
    c = np.array([(width - 1) / 2, (height - 1) / 2])
    mod = lf.Modifier(lens, crop, width, height)
    flags = (lf.ModifyFlags.DISTORTION | lf.ModifyFlags.SCALE
             if distortion else lf.ModifyFlags.TCA)
    mod.initialize(focal, 5.6, DISTANCE, pixel_format=np.float32,
                   flags=flags, scale=0 if distortion else 1)
    mapping = mod.apply_geometry_distortion if distortion else mod.apply_subpixel_distortion
    radii = np.linspace(.02, 1., 30)
    delta = []
    for radius in radii:
        coords = mapping(*(c * (1 + radius)), 1, 1)
        if coords is None:
            return None
        xy = np.float64(coords[0, 0]).reshape(-1, 2)
        displacement = (xy - c) @ c / (c @ c) / radius - 1
        delta.append(displacement if distortion else displacement[[0, 2]])
    coeff = np.polynomial.polynomial.polyfit(radii, delta, 3 if distortion else 2, w=radii)
    residual = np.polynomial.polynomial.polyval(radii, coeff) - np.array(delta).T
    if np.max(np.abs(residual * radii)) > 1e-6:
        raise ValueError(f"Non-radial mapping for {lens.model} at {focal} mm")
    return coeff.T.flatten().round(10).tolist()


def focals(calibrations):
    """Native knots plus fine sampling for interpolation on short zooms."""
    knots = sorted(set(round(k.focal, 4) for k in calibrations))
    if not knots:
        return []
    result = set(knots)
    for a, b in zip(knots, knots[1:]):
        step = min(.5 if a < 36 else 1 if a < 85 else 3 if a < 220 else 5, (b - a) / 5)
        for f in np.linspace(a, b, math.ceil((b - a) / step) + 1):
            result.add(round(float(f), 5))
        for f in range(math.ceil(a), math.ceil(b), 1 if a < 85 else 5):
            result.add(f)
    return sorted(result)


def geometry(lens, crop, distortion):
    table = []
    cal = lens.calib_distortion if distortion else lens.calib_tca
    for focal in focals(cal):
        coeff = samples(lens, crop, focal, distortion)
        if coeff is not None:
            table.append([focal, *coeff])
    return table


def vignetting(lens, crop):
    cal = lens.calib_vignetting
    if not cal:
        return []
    stops = {round(k.aperture, 4) for k in cal}
    stops.update(a for a in F_STOPS if min(stops) <= a <= max(stops))
    factor = (lens.crop_factor / crop) ** np.array([2, 4, 6])
    table = []
    for focal in focals(cal):
        rows = []
        for f_stop in sorted(stops):
            model = lens.interpolate_vignetting(focal, f_stop, DISTANCE)
            if model is None:
                continue
            if model.model != lf.VignettingModel.PA:
                raise ValueError(f"Expected PA vignetting for {lens.model}")
            coeff = np.asarray(model.terms) * factor
            rows.append([f_stop, *coeff.round(8).tolist()])
        if rows:
            table.append([focal, rows])
    return table


def build(source: Path):
    obj = {"schema": 1, "source": REVISION, "license": "CC-BY-SA-3.0",
           "distance_m": DISTANCE, "systems": {}}
    for file, expected in FILES.items():
        if hashlib.sha256((source / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input hash for {file}")
    for fmt, (mount, crop, prefixes) in TYPES.items():
        # Keep the Cython database wrappers alive while sampling their lenses.
        dbs = [read_database(source / file, prefixes) for file in FILES if file.endswith(".xml")]
        cameras = sorted(cam.model for db in dbs for cam in db.cameras
                         if cam.mount == mount and abs(cam.crop_factor - crop) < .0001)
        lenses = {}
        candidates = sorted((lens for db in dbs for lens in db.lenses),
                            key=lambda lens: (lens.model, abs(lens.crop_factor - crop)))
        for lens in candidates:
            if lens.model in lenses:
                continue
            rows = {
                "distortion": geometry(lens, crop, True),
                "tca": geometry(lens, crop, False),
                "vignette": vignetting(lens, crop),
            }
            if any(rows.values()):
                lenses[lens.model] = rows
        obj["systems"][fmt] = {"crop": crop, "cameras": cameras, "lenses": lenses}
        print(fmt, len(cameras), "cameras", len(lenses), "lenses",
              {key: sum(bool(r[key]) for r in lenses.values()) for key in rows})
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "qingying" / "optics_data")
    args = parser.parse_args()
    data = build(args.source)
    args.out.mkdir(exist_ok=True, parents=True)
    # Individually compressed tables keep first-open latency and RAM low.
    with zipfile.ZipFile(args.out / "aps-c.zip", "w") as archive:
        def save(member, value):
            blob = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf8")
            archive.writestr(zipfile.ZipInfo(member), blob, zipfile.ZIP_DEFLATED, 9)
        for fmt, system in data["systems"].items():
            for i, (name, tables) in enumerate(system["lenses"].items()):
                member = f"{fmt}-{i:02d}.json"
                save(member, tables)
                system["lenses"][name] = member
        save("catalog.json", data)
    (args.out / "COPYING.CC_BY-SA_3.0").write_bytes((args.source / "COPYING.CC_BY-SA_3.0").read_bytes())


if __name__ == "__main__":
    main()
