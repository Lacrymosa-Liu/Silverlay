"""Check Qingying OpenCL kernels against their CPU reference on one device.

Run with CPython and optional pyopencl. An explicitly requested CPU OpenCL
device verifies kernel arithmetic only. It does not measure GPU performance.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qingying import engine, gpu
from qingying.looks import CubeLUT, apply_cube
from qingying.recipe import validate_params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-opencl", action="store_true",
                        help="Use a CPU OpenCL device instead of a GPU for kernel parity testing.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import pyopencl as cl
    if args.cpu_opencl:
        cpus = [d for p in cl.get_platforms() for d in p.get_devices() if d.type & cl.device_type.CPU]
        if not cpus:
            raise SystemExit("A CPU OpenCL runtime is required for --cpu-opencl")
        gpu._devices = lambda _: cpus
    os.environ["QINGYING_GPU"] = "0"
    rng = np.random.default_rng(4060)
    x = rng.uniform(0., 1., (289, 337, 3)).astype(np.float32)
    x.flags.writeable = False
    doc = engine.Document("source.png", x)
    p = validate_params({
        "exposure": .27, "contrast": -7, "highlights": -20, "shadows": 10,
        "whites": 6, "blacks": -4, "temperature": 9, "tint": -13,
        "curve": [[0, 0], [.13, .20], [.8, .91], [1, 1]],
        "saturation": -12, "vibrance": 24,
    })
    table = CubeLUT(9, np.zeros(3, np.float32), np.ones(3, np.float32),
                    rng.random((9, 9, 9, 3), dtype=np.float32))
    checks = {}

    def measure(name, obtained, reference):
        error = np.abs(obtained - reference)
        checks[name] = {"max_abs": float(error.max()), "mean_abs": float(error.mean())}
        np.testing.assert_allclose(obtained, reference, rtol=0., atol=5.e-6)

    reference = engine.render(doc, p)
    measure("tone", gpu.color(x, p), reference)
    measure("tone_cached", gpu.color(x, p), reference)
    measure("cube", gpu.cube(x, table, 68), apply_cube(x, table, 68))
    y = x @ np.array([.2126, .7152, .0722], np.float32)
    for mode, name, plane, sigma in ((0, "texture", y, 2.), (1, "sharpen", x, .85)):
        blurred = cv2.GaussianBlur(plane, (0, 0), sigma)
        difference = plane - blurred
        if mode == 0:
            difference = difference[..., None]
        measure(name, gpu.detail(x, sigma, .3, mode), np.clip(x + difference * .3, 0., 1.))
    for label, source in (("mono", y), ("rgb", x)):
        measure(f"gaussian_{label}", gpu.gaussian(source, 5.),
                cv2.GaussianBlur(source, (0, 0), 5.))
    report = {
        "test": "kernel parity, not a performance measurement",
        "backend": "CPU OpenCL" if args.cpu_opencl else "GPU OpenCL",
        "device": gpu.STATUS["device"], "driver": gpu.STATUS["driver"],
        "pyopencl": cl.VERSION_TEXT, "calls": gpu.STATUS["calls"], "checks": checks,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
