"""Compare shade, mixed light, background-only and crop changes on local photographs."""
from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np

from native_balance import arguments


def variations(rgb, mask):
    """Known perturbations after decode. These are not camera illuminant labels."""
    h, w = mask.shape
    luma = np.array([.2126, .7152, .0722], np.float32)
    light = np.cbrt(rgb @ luma)
    white = max(.01, np.percentile(light[mask < .12], 90))
    shade = np.clip((.84 - light / white) / .39, 0., 1.).astype(np.float32)
    lateral = np.clip((.68 - np.linspace(0., 1., w, dtype=np.float32)) / .36, 0., 1.)
    background = (mask < .12).astype(np.float32)
    background[:round(h * .36)] = 0.
    whole = np.s_[:, :]
    for name, offset in (("cool", .225 * shade), ("warm", -.135 * shade),
                         ("side", .195 * lateral[None, :]), ("object", .225 * background)):
        # At a fixed adaptation white, leave uniform gray luminance unchanged.
        gain = np.exp(offset[..., None] * np.array([-1., 0., 1.], np.float32))
        gain /= (gain @ luma)[..., None]
        yield name, np.minimum(1., rgb * gain), whole
    # Compare coincident pixels. No interpolation and no resizing after cropping.
    dx, dy = max(1, round(w * .02)), max(1, round(h * .02))
    for name, crop in (("left", np.s_[:, dx:]), ("right", np.s_[:, :-dx]),
                       ("top", np.s_[dy:, :]), ("bottom", np.s_[:-dy, :])):
        yield name, np.ascontiguousarray(rgb[crop]), crop


def measure(args, row):
    from qingying import engine, segmentation

    source = engine.load_proxy(args.sources / row["file"], 1800)
    if source.source_hash != row["sha256"] or source.alpha is not None:
        raise ValueError(f"Expected a verified opaque source for {row['id']}")
    doc = engine.prepare_preview(source, args.edge)
    mask = segmentation.semantic_mask(doc, "skin")
    mask = cv2.resize(mask, (doc.width, doc.height), interpolation=cv2.INTER_AREA)
    protected = mask > .78
    patch = dict(filter_style=args.style, filter_amount=80)
    report = dict(id=row["id"], split=row["split"], sha256=source.source_hash,
                  size=[doc.width, doc.height], patch=patch, pixels=int(protected.sum()))
    if min(protected.sum(), (mask < .12).sum()) < 100:
        return report

    def render(name, linear):
        # Re-run the renderer's own measurements every time. Do not let it
        # follow a preview reference back to the unmodified photograph.
        subject = engine.Document("", linear, metadata=doc.metadata.copy())
        pixels = engine.render(subject, patch)
        if args.images:
            from PIL import Image
            Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(
                args.out / f"{row['id']}-{name}.png", icc_profile=engine.SRGB_ICC)
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2Lab)

    base = render("base", doc.rgb)
    report["cases"] = cases = {}
    for name, linear, region in variations(doc.rgb, mask):
        # Region used for measurement is fixed. Re-segmentation changes
        # therefore contribute to the end-to-end error where they occur.
        roi = protected[region]
        if roi.sum() < 100:
            continue
        delta = (render(name, linear) - base[region])[roi]
        chroma = np.linalg.norm(delta[:, 1:], axis=1)
        cases[name] = dict(input_sha256=hashlib.sha256(linear).hexdigest(), pixels=len(delta),
                           mean_ab=float(chroma.mean()), p95_ab=float(np.percentile(chroma, 95)),
                           mean_abs_l=float(np.abs(delta[:, 0]).mean()))
    return report


def main():
    def configure(parser):
        parser.add_argument("--style", default="auto_studio")
        parser.add_argument("--edge", type=int, default=512)
        parser.add_argument("--images", action="store_true", help="Retain rendered variants locally")

    args, rows = arguments(__doc__, configure)
    from qingying.auto_grade import DIRECTIONS
    if args.style not in DIRECTIONS or not 64 <= args.edge <= 1800:
        raise ValueError("Use an adaptive direction and preview size 64 to 1800")
    for row in rows:
        report = measure(args, row)
        target = args.out / (row["id"] + ".json")
        target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(row["id"], report["pixels"], len(report.get("cases", {})), flush=True)


if __name__ == "__main__":
    main()
