"""Opt-in real-photo checks of scalp placement under changes to the input.

Run from app/ with python -m tests.hair_part_variants --out PRIVATE_DIR PHOTOS...
Each variant goes back through the image loader, face detector and renderer.
The output includes crops of the photographs and must stay out of Git.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

from qingying import batch, engine, hair_part, portrait


def _pixels(rgb):
    return np.uint8(np.clip(rgb * 255. + .5, 0., 255.))


def _variants(source, directory):
    yield "original", source
    raw = engine.render(engine.prepare_preview(source, 1280), {})
    for quality in (88, 96):
        path = directory / f"q{quality}.jpg"
        Image.fromarray(_pixels(raw)).save(path, quality=quality)
        yield path.stem, engine.load_document(path)
    for name, gain in (("flip", 1.), ("down", .89), ("up", 1.11)):
        path = directory / f"{name}.png"
        rgb = raw[:, ::-1] if name == "flip" else raw * gain
        Image.fromarray(_pixels(rgb)).save(path, compress_level=2)
        yield name, engine.load_document(path)


def _measure(doc, name, destination):
    preview = engine.prepare_preview(doc, 1280)
    faces = batch._detect(doc)
    result = {"source_sha256": doc.source_hash, "faces": len(faces), "status": "no_face"}
    if not faces:
        return result
    face, others = faces[0], faces[1:]
    result["status"] = hair_part.inspect(preview, face, others)["status"]
    state = {"face": face, "people": [{"face": f, "params": {}} for f in others]}
    before = engine.render(preview, {}, portrait_state=state)
    after = engine.render(preview, {"hair_part_fill": 85}, portrait_state=state)
    if name == "flip":
        before, after = before[:, ::-1], after[:, ::-1]
    assert np.isfinite(after).all()
    difference = np.max(abs(after - before), axis=2)
    y, x = np.where(difference > 1. / 255.)
    result["pixels_over_one_code"] = len(y)
    if result["status"] != "ok":
        np.testing.assert_array_equal(before, after)
    if len(y):
        weights = difference[y, x]
        cx, cy = (int(np.average(v, weights=weights)) for v in (x, y))
        result["centroid"] = [cx, cy]
        left = max(0, min(cx - 80, before.shape[1] - 160))
        top = max(0, min(cy - 55, before.shape[0] - 110))
        roi = np.s_[top:top+110, left:left+160]
        comparison = np.hstack((before[roi], after[roi]))
        Image.fromarray(_pixels(comparison)).save(destination / f"{name}.png")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("photos", nargs="+", type=Path)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Choose a private output folder outside the repository")
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    try:
        for i, path in enumerate(args.photos, 1):
            destination = args.out / f"{i:03}"
            destination.mkdir()
            with tempfile.TemporaryDirectory() as tmp:
                variants = _variants(engine.load_document(path), Path(tmp))
                rows = {name: _measure(doc, name, destination) for name, doc in variants}
            (destination / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(destination.name, *(r["status"] for r in rows.values()), flush=True)
    finally:
        portrait.close_models()


if __name__ == "__main__":
    main()
