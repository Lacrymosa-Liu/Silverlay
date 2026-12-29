"""Check DNG calibration, as-shot stability and manual sensor development locally."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from native_balance import arguments


def read(args, row):
    from qingying import engine, raw_balance

    path = args.sources / row["file"]
    doc = engine.load_proxy(path, 1800)
    if doc.source_hash != row["sha256"]:
        raise ValueError(f"Unexpected source digest for {row['id']}")
    report = dict(id=row["id"], sha256=doc.source_hash, size=[doc.width, doc.height],
                  linear_sha256=hashlib.sha256(doc.rgb).hexdigest(),
                  rgb_sha256=hashlib.sha256(engine.render(doc, {})).hexdigest(),
                  available=raw_balance.available(doc), estimate=doc.metadata.get("camera_wb_kelvin"))
    if report["available"]:
        # Use only the daylight transform to compute the warm/cool direction.
        # Verify the entire supported control range, including its endpoints.
        stops = range(raw_balance.MIN_K, raw_balance.MAX_K + 1, 50)
        gains = np.array([raw_balance.settings(doc.metadata, k)["user_wb"] for k in stops])
        assert (gains >= 1.).all() and (gains <= 16.).all()
        assert np.array_equal(gains[:, 1], gains[:, 3])
        report["minimum_gain_step"] = float(np.diff(np.log(gains[:, 0] / gains[:, 2])).min())
        if args.develop:
            # Keep the same set of pixels. Exclude clipped channels at any
            # measurement and very dark patches dominated by quantisation.
            valid = doc.rgb[::4, ::4].min(axis=2) > .005
            readings = []
            for kelvin in (3200, 5000, 7000):
                rgb = raw_balance.develop(doc, kelvin, lambda: None)[::4, ::4]
                valid &= (rgb.min(axis=2) > .002) & (rgb.max(axis=2) < .96)
                readings.append(np.log(np.maximum(.001, rgb[..., 0]) / np.maximum(.001, rgb[..., 2])))
            report["common_pixels"] = int(valid.sum())
            if valid.sum() >= 100:
                report["median_log_rb"] = [float(np.median(v[valid])) for v in readings]
            assert hashlib.sha256(doc.rgb).hexdigest() == report["linear_sha256"]
    return report


def main():
    args, rows = arguments(__doc__, lambda parser: parser.add_argument(
        "--develop", action="store_true", help="Also re-develop at 3200, 5000 and 7000 K"))
    selected = [row for row in rows if Path(row["file"]).suffix.lower() == ".dng"]
    if not selected:
        raise ValueError("Expected at least one DNG")
    for row in selected:
        report = read(args, row)
        (args.out / (row["id"] + ".json")).write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(row["id"], report["available"], report.get("median_log_rb"), flush=True)


if __name__ == "__main__":
    main()
