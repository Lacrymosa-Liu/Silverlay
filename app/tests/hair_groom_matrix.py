"""Local, opt-in photographic benchmark. Run python -m tests.hair_groom_matrix from app/.

Supply licensed originals and an output folder outside the checkout. The output
contains portraits. Do not commit it. No download, identity matching or training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from qingying import batch, engine, hair_colour, hair_part, portrait

LOOKS = {
    "silk": {"hair_silk": 100},
    "groom": {"hair_silk": 100, "hair_strand": 100},
    "part": {"hair_part_fill": 85},
    "lustre": {"hair_lustre": 76},
    "medium": {"hair_silk": 58, "hair_strand": 48, "hair_lustre": 56, "hair_part_fill": 58},
    "strong": {"hair_silk": 90, "hair_strand": 85, "hair_lustre": 76, "hair_part_fill": 82},
}


DEFAULT_LOOKS = tuple(LOOKS)
LOOKS["silk50"] = {"hair_silk": 50}
for strength in (35, 65, 100):
    LOOKS[f"part{strength}"] = {"hair_part_fill": strength}


def _bands(rgb, inside, scale):
    # Measure tone and texture independently of edit magnitude. The narrow
    # band stays at pixel scale, the lock-sized band follows the head size.
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[..., 0]
    fine = light - cv2.GaussianBlur(light, (0, 0), .98)
    locks = (cv2.GaussianBlur(light, (0, 0), max(1.4, 1.5 * scale))
             - cv2.GaussianBlur(light, (0, 0), max(4., 6.5 * scale)))
    return {"fine_sd": float(fine[inside].std()), "lock_sd": float(locks[inside].std()),
            "mean_lightness": float(light[inside].mean())}


def _save(rgb, path):
    pixels = np.uint8(np.rint(np.clip(rgb, 0., 1.) * 255.))
    Image.fromarray(pixels).save(path, compress_level=2)
    return hashlib.sha256(pixels).hexdigest()


def measure(path, destination, edge, looks, *, record_rejections=False):
    try:
        source = engine.load_document(path)
    except ValueError as exc:
        # Preserve the source and case ordering for files the editor rejects
        # (e.g. a gray JPEG with an incompatible RGB profile). Render and
        # detection errors below still fail the run.
        if not record_rejections:
            raise
        return {"source_sha256": engine.hash_file(path), "import_error": str(exc)}
    doc = engine.prepare_preview(source, edge) if edge else source
    result = {"source_sha256": source.source_hash, "size": [doc.width, doc.height]}
    faces = batch._detect(source)
    result["faces"] = len(faces)
    if not faces:
        return result

    face, others = faces[0], faces[1:]
    state = {"face": face, "people": [{"face": f, "params": {}} for f in others]}
    result["part"] = hair_part.inspect(doc, face, others)["status"]
    support = hair_colour._support(doc, face, others)
    original = engine.render(doc, {}, portrait_state=state)
    inside = None
    if support is not None:
        area = support.frame.slices(original.shape, support.rect)
        matte, _ = hair_colour._maps(support, original[area].shape)
        inside = cv2.erode(matte, np.ones((5, 5), np.uint8)) > 229.5
        scale = float(np.clip(support.frame.span * doc.width / support.frame.w / 485., .68, 3.7))
        result["region"] = [area[1].start, area[0].start, area[1].stop, area[0].stop]
        result["interior_pixels"] = int(inside.sum())

    renders = result["renders"] = {}
    for name in ("original", *looks):
        start = time.perf_counter()
        rgb = original if name == "original" else engine.render(doc, LOOKS[name], portrait_state=state)
        entry = renders[name] = {}
        if name != "original":
            entry["warm_render_s"] = round(time.perf_counter() - start, 5)
        assert np.isfinite(rgb).all()
        entry["rgb8_sha256"] = _save(rgb, destination / (name + ".png"))
        entry["pixels_over_one_code"] = int(np.count_nonzero(np.max(abs(rgb - original), 2) > 1 / 255.))
        if inside is not None and inside.any():
            entry.update(_bands(rgb[area], inside, scale))
        del rgb
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--edge", type=int, default=1280, help="0 for native, otherwise longest preview edge")
    parser.add_argument("--record-rejections", action="store_true",
                        help="Log input validation failures in result.json and continue")
    parser.add_argument("--looks", type=lambda v: v.split(","), default=DEFAULT_LOOKS,
                        help="Comma-separated controls, optionally silk50, part35, part65, part100")
    args = parser.parse_args()
    if not set(args.looks) <= set(LOOKS):
        parser.error("Choose comma-separated looks from " + ", ".join(LOOKS))
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Choose a private output folder outside the repository")
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    settings = {"edge": args.edge, "looks": {k: LOOKS[k] for k in args.looks},
                "numpy": np.__version__, "opencv": cv2.__version__}
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    try:
        for i, path in enumerate(args.photos, 1):
            destination = args.out / f"{i:03}"
            destination.mkdir()
            result = measure(path, destination, args.edge, args.looks,
                             record_rejections=args.record_rejections)
            (destination / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            status = "import_error" if "import_error" in result else result.get("part", "no_face")
            print(destination.name, result["source_sha256"][:12], status, flush=True)
    finally:
        portrait.close_models()


if __name__ == "__main__":
    main()
