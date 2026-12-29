"""Offline MODNet compatibility probe. Keep all portraits and outputs local."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, __version__ as pillow_version


WEIGHT = "https://huggingface.co/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx"
SHA = "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9"
DEFAULT_NAMES = ("02-window", "03-golden-hair", "07-neon-profile", "09-dual", "15-wind")


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def prepare(source: Path):
    with Image.open(source) as file:
        rgb = ImageOps.exif_transpose(file).convert("RGB")
    w, h = rgb.size
    ratio = 512 / min(w, h)
    dims = tuple(int(round(n * ratio, 7)) // 32 * 32 for n in (w, h))
    if max(dims) > 2048:
        raise ValueError("Unsupported aspect ratio in this portrait probe")
    small = rgb.resize(dims, Image.Resampling.BILINEAR)
    x = np.asarray(small, dtype=np.float32) / np.float32(127.5) - np.float32(1)
    return rgb.size, np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def load_backend(backend: str, weight: Path, threads: int):
    if backend == "opencv":
        cv2.setNumThreads(threads)
        net = cv2.dnn.readNetFromONNX(str(weight))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        def cv_infer(x):
            net.setInput(x, "input")
            return net.forward("output")

        return cv_infer
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(weight), sess_options=options, providers=["CPUExecutionProvider"])
    return lambda x: session.run(["output"], {"input": x})[0]


def fixed_opencv(args, target: Path):
    """Test an explicit shape without modifying or redistributing the source."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    height, width = args.fixed_opencv
    for dim, val in (("batch_size", 1), ("height", height), ("width", width)):
        options.add_free_dimension_override_by_name(dim, val)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    run = load_backend("opencv", target, args.threads)

    def infer(x):
        if x.shape != (1, 3, height, width):
            raise ValueError(f"Fixed graph expects 1x3x{height}x{width}, got {x.shape}")
        return run(x)

    return infer


def compare(left, right):
    error = np.abs(left - right)
    left_mask, right_mask = left > 0.5, right > 0.5
    union = np.count_nonzero(left_mask | right_mask)
    return dict(mean=float(error.mean()), maximum=float(error.max()),
                mask_iou=float(np.count_nonzero(left_mask & right_mask) / union) if union else None)


def evaluate(run, x: np.ndarray, repeats: int):
    started = perf_counter()
    y = run(x)
    warmup = (perf_counter() - started) * 1000
    times = []
    for _ in range(repeats):
        started = perf_counter()
        y = run(x)
        times.append(round((perf_counter() - started) * 1000, 3))
    expected = (1, 1, *x.shape[-2:])
    if y.shape != expected or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError(f"Expected finite float32 output {expected}, received {y.shape}, {y.dtype}")
    alpha = y[0, 0]
    if alpha.min() < -1e-5 or alpha.max() > 1 + 1e-5:
        raise ValueError("alpha outside [0, 1]")
    return alpha, dict(
        output_shape=list(y.shape),
        warmup_ms=round(warmup, 3),
        forward_ms=times,
        median_ms=statistics.median(times),
        alpha_min=float(alpha.min()),
        alpha_max=float(alpha.max()),
        mean_alpha=float(alpha.mean()),
        fraction_above_half=float((alpha > 0.5).mean()),
        fraction_soft=float(((alpha > 0.05) & (alpha < 0.95)).mean()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos", required=True, type=Path, help="Local portrait-sources directory with sources.json")
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("modnet.onnx"))
    p.add_argument("--out", type=Path, required=True, help="Fresh private results directory")
    p.add_argument("--names", nargs="+", default=DEFAULT_NAMES)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--fixed-opencv", type=int, nargs=2, metavar=("H", "W"),
                   help="Also test a temporary fixed-shape OpenCV graph and flat-color controls")
    args = p.parse_args()
    if min(args.threads, args.repeats) < 1:
        p.error("threads and repeats must be positive")
    if args.fixed_opencv and any(d < 32 or d > 2048 or d % 32 for d in args.fixed_opencv):
        p.error("fixed dimensions must be multiples of 32 within 32..2048")
    verify(args.model, SHA)
    metadata = json.loads((args.photos / "sources.json").read_text(encoding="utf-8-sig"))
    catalog = {s["name"]: s for s in metadata}
    for name in args.names:
        info = catalog[name]
        if info.get("split", "dev") != "dev" or not info["license"] or name != Path(name).name:
            raise ValueError(f"Not a licensed development sample: {name}")
        verify(args.photos / (name + ".jpg"), info["sha256"])
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        source=WEIGHT, sha256=SHA, threads=args.threads, repeats=args.repeats,
        platform=platform.platform(), python=platform.python_version(),
        opencv=cv2.__version__, onnxruntime=ort.__version__, numpy=np.__version__,
        pillow=pillow_version, provider="CPU", load={}, samples=[],
    )
    runners = {}
    for engine in ("opencv", "ort"):
        start = perf_counter()
        try:
            runners[engine] = load_backend(engine, args.model, args.threads)
            report["load"][engine] = dict(ms=round((perf_counter() - start) * 1000, 3))
        except (RuntimeError, ValueError, cv2.error) as exc:
            report["load"][engine] = dict(error=str(exc))
    if args.fixed_opencv:
        with tempfile.TemporaryDirectory(dir=args.out) as local:
            path = Path(local) / "static.onnx"
            runners["opencv_fixed"] = fixed_opencv(args, path)
            report["load"]["opencv_fixed"] = dict(
                shape=args.fixed_opencv, optimization="ORT_ENABLE_BASIC",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    print(json.dumps(report["load"]), flush=True)
    complete = bool(runners)
    for name in args.names:
        dims, tensor = prepare(args.photos / (name + ".jpg"))
        item = {k: catalog[name][k] for k in ("name", "author", "source", "license", "sha256")}
        item.update(source_wh=dims, input_shape=list(tensor.shape))
        outputs = {}
        for engine, run in runners.items():
            try:
                alpha, stats = evaluate(run, tensor, args.repeats)
            except (RuntimeError, ValueError, cv2.error) as exc:
                item[engine] = dict(error=str(exc))
                complete = False
                continue
            outputs[engine] = alpha
            item[engine] = stats
            mask_name = f"{name}-{engine}.png"
            Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).save(args.out / mask_name)
            mapped = cv2.resize(alpha, dims, interpolation=cv2.INTER_LINEAR)
            Image.fromarray(np.rint(mapped.clip(0, 1) * 255).astype(np.uint8)).save(args.out / ("native-" + mask_name))
            del mapped
            print(name, engine, stats, flush=True)
        if "ort" in outputs:
            item["difference_vs_ort"] = {
                engine: compare(outputs["ort"], output)
                for engine, output in outputs.items() if engine != "ort"
            }
        report["samples"].append(item)
    if "opencv_fixed" in runners and "ort" in runners:
        report["constant_controls"] = {}
        for level in (0, 127.5, 128, 255):
            x = np.full((1, 3, *args.fixed_opencv), level / 127.5 - 1, np.float32)
            dynamic = runners["ort"](x)
            fixed = runners["opencv_fixed"](x)
            report["constant_controls"][str(level)] = dict(
                mean_ort=float(dynamic.mean()), mean_fixed=float(fixed.mean()),
                difference=compare(dynamic, fixed),
            )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not complete:
        raise SystemExit("Inference incomplete. Inspect report.json")


if __name__ == "__main__":
    main()
