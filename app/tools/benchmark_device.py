"""Offline, serial CPU and optional OpenCL comparisons on known local photos."""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

# Only these locally supplied samples are processed. The portable build can
# omit the source-tree manifests. tests/test_device_bench.py checks both lists.
SAMPLES = {
    "garden": ("garden.jpg", "花园 · EOS R50", "80f878ba9c15a16d8c3e3457e4eb70d7cdcc5bd5b37779852075365d9ee1063f"),
    "city": ("city.jpg", "城市 · X-T30", "db5275ab15b577804dfe8286c946783f8e364d07d9453f57e03d2bbd9500e442"),
    "3068": ("3068.RAF", "富士 X-T30 · 建筑", "f0353544bc62a6816385de0850e1d37e2f3383892a7eb3928c73e4517fe47ff5"),
    "6645": ("6645.CR3", "佳能 EOS R50 · ISO 32000", "38fc458f2f74d0cfa04afd0ce513b40797080079f0786bedbfc55c39cc28d7d8"),
}
RAW = ("3068", "6645")
REASONS = {
    "missing": "找不到指定样片，请检查安装目录或练习包根目录。",
    "checksum": "样片内容与发行清单不符，已跳过该文件。",
    "startup": "初始化失败，请运行 Diagnose.cmd。",
    "read": "读取照片失败，请核对原片和解码组件。",
    "render": "渲染失败，请检查可用内存与本地组件。",
    "write": "写入或回读失败，请检查输出位置和磁盘空间。",
    "face": "检测器未能完成运行，本次仅使用全局调节。",
    "incomplete": "进程提前结束，未获得完整数据。",
    "timeout": "单张运行超过 15 分钟，已停止该项。",
    "cpu_only": "已选择仅测 CPU。",
    "missing_opencl": "没有可用的 PyOpenCL 组件。",
    "no_gpu": "未发现可用的 OpenCL GPU。",
    "driver": "OpenCL 设备初始化或计算失败。",
    "allocation": "此图超过设备分配预算。",
    "no_call": "未检测到 GPU 完成计算。",
    "unverified": "检测到 OpenCL 运算，但无法核实 GPU 设备类型。",
    "interrupted": "OpenCL 测量中断，已保留 CPU 结果。",
    "previous": "前一项设备测试异常，后续仅测 CPU。",
    "disabled": "已禁用可选 CPU 库。",
    "no_native": "未加载可选 CPU 库，使用标准计算路径。",
}


def _source(key, practice):
    base = Path(practice) / "RAW" if key in RAW else ROOT / "samples" / "photos"
    return base / SAMPLES[key][0]


def _folder(parent=None):
    if parent is None:
        location = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
        base = Path(location) if location else Path.home()
        parent = base / "Silverlay" / "Benchmarks"
    parent = Path(parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(tempfile.mkdtemp(prefix=f"Silverlay-{stamp}-", dir=parent))


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _label(value):
    # Driver errors sometimes contain a user or compiler path. Hardware labels
    # have no path separators. Never persist exception text or command lines.
    value = " ".join(str(value or "").split())
    if any(c in value for c in ("/", "\\", ":", "<", ">")):
        return ""
    return value[:128]


def _peak_mib():
    """Process high-water resident set or peak working set, including imports."""
    try:
        if os.name == "nt":
            import ctypes as ct
            from ctypes import wintypes as wt
            class Counters(ct.Structure):
                _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("peak", ct.c_size_t),
                            ("other", ct.c_size_t * 7)]
            kernel = ct.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = wt.HANDLE
            get_info = ct.WinDLL("psapi").GetProcessMemoryInfo
            get_info.argtypes = [wt.HANDLE, ct.POINTER(Counters), wt.DWORD]
            get_info.restype = wt.BOOL
            data = Counters()
            data.cb = ct.sizeof(data)
            if not get_info(kernel.GetCurrentProcess(), ct.byref(data), data.cb):
                return None
            size = data.peak / 2**20
        else:
            import resource
            size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            size /= 2**20 if sys.platform == "darwin" else 1024
        return round(size, 1) if size > 0 else None
    except (ImportError, AttributeError, OSError, ValueError):
        return None


def _measure(call, *args, **kwargs):
    start = perf_counter()
    result = call(*args, **kwargs)
    return result, round((perf_counter() - start) * 1000, 3)


def _difference(first, second):
    """All RGB channels. Avoid another full-size floating-point frame."""
    import numpy as np
    if first.shape != second.shape or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Unexpected render dimensions")
    count = first.size
    total = 0.
    peak = changed = over_one = 0
    for start in range(0, len(first), 96):
        a, b = first[start:start+96], second[start:start+96]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Non-finite render")
        delta = np.abs(a - b)
        total += float(delta.sum(dtype=np.float64))
        peak = max(peak, float(delta.max()))
        q = np.abs(np.rint(a * 255.) - np.rint(b * 255.))
        changed += int(np.count_nonzero(q))
        over_one += int(np.count_nonzero(q > 1))
    return dict(samples=int(count), mean_abs_255=round(total * 255 / count, 8),
                max_abs_255=round(peak * 255, 7), changed_u8=changed, over_one_u8=over_one)


def _check_frame(rgb, doc):
    import numpy as np
    if (rgb.shape != doc.rgb.shape
            or not all(np.isfinite(rgb[y:y+128]).all() for y in range(0, doc.height, 128))
            or not 0.01 < float(rgb[::24, ::24].std()) < .5):
        raise ValueError("Invalid render")


def _recipe(key, has_face):
    patch = dict(exposure=.12, highlights=-15., shadows=11., contrast=4., vibrance=7.,
                 temperature=-2., texture=7., sharpness=11.)
    if has_face:
        patch.update(skin_smooth=22., eye_detail=15., skin_tone=4.)
    if key in RAW:
        patch.update(lens_distortion=80., lens_tca=85., lens_vignette=40.)
    if key == "6645":
        patch.update(denoise_luma=66., denoise_chroma=84.4, texture=2., sharpness=6.)
    return patch


def _encode(path, rgb):
    """Time the production encoder and a durable flush on an already rendered frame."""
    from qingying import photo_io
    with path.open("xb") as stream:
        photo_io.encode(stream, ".jpg", rgb, None, 8, 94, "srgb", lambda: None)
        stream.flush()
        os.fsync(stream.fileno())


def _readback(folder, doc):
    from PIL import Image
    from qingying import engine
    path = folder / "full.jpg"
    with Image.open(path) as image:
        if image.size != (doc.width, doc.height) or image.info.get("icc_profile") != engine.SRGB_ICC:
            raise ValueError("Output dimensions or profile mismatch")
        image.draft("RGB", (650, 650))
        image.load()
        image.thumbnail((660, 660), Image.Resampling.LANCZOS)
        if image.convert("L").getextrema()[1] < 16:
            raise ValueError("Invalid encoded output")
        with (folder / "view.jpg").open("xb") as out:
            image.save(out, "JPEG", quality=91, icc_profile=engine.SRGB_ICC)
    return {"bytes": path.stat().st_size, "sha256": engine.hash_file(path),
            "profile": "sRGB", "quality": 94, "depth": 8}


def _device(gpu):
    """A populated device name alone is not evidence of GPU computation."""
    try:
        import pyopencl as cl
        device = gpu._CTX.devices[0]
        kind = int(device.type)
        if not (kind & int(cl.device_type.GPU)) or kind & int(cl.device_type.CPU):
            return None
        return dict(name=_label(device.name), vendor=_label(device.vendor),
                    driver=_label(device.driver_version), memory_mib=round(device.global_mem_size / 2**20))
    except Exception:
        return None


def _fallback_reason(status):
    message = " ".join([str(status.get("unavailable") or ""), *status.get("fallbacks", [])]).lower()
    if "no module" in message or "dll load failed" in message:
        return "missing_opencl"
    if "no opencl gpu" in message or "platform_not_found" in message:
        return "no_gpu"
    if "memoryerror" in message or "allocation" in message:
        return "allocation"
    return "driver" if message else "no_call"


def _route(calls, device, status):
    if calls <= 0:
        return "fallback", _fallback_reason(status)
    if not device:
        return "unverified", "unverified"
    if status.get("fallbacks") or status.get("unavailable"):
        return "mixed", _fallback_reason(status)
    return "opencl", ""


def _compare_opencl(cpu, frames, patch, state):
    from qingying import engine, gpu
    os.environ["QINGYING_GPU"] = "1"
    gpu.retry()
    report = {"stages": {}}
    # First request includes driver discovery/build when required. Keep it
    # separate from the repeat so the latter measures an initialized device.
    for name, size in (("first", "quick"), ("quick", "quick"), ("preview", "preview"), ("full", "full")):
        before = gpu.STATUS["calls"]
        reply, ms = _measure(engine.render, frames[size], patch, portrait_state=state)
        calls = gpu.STATUS["calls"] - before
        device = _device(gpu) if calls else None
        route, reason = _route(calls, device, gpu.STATUS)
        _check_frame(reply, frames[size])
        delta = _difference(cpu[size], reply)
        del reply
        stage = dict(route=route, reason=reason, ms=ms, calls=calls, difference=delta)
        report["stages"][name] = stage
        if device and calls:
            report["device"] = device
        if route in ("fallback", "unverified"):
            break
    report["peak_mib"] = _peak_mib()
    return report


def _worker(key, folder, practice, cpu_only, no_native):
    os.environ["QINGYING_GPU"] = "0"
    if no_native:
        os.environ["SILVERLAY_NATIVE"] = "0"
    source = _source(key, practice)
    row = dict(key=key, sample=SAMPLES[key][0], status="error")
    stage = "startup"
    try:
        from qingying.windows_compat import ensure_native_openmp, using_wine
        row.update(wine=using_wine(), serial_libraw=ensure_native_openmp())
        from main import configure_threads
        configure_threads()
        import cv2
        import numpy as np
        from qingying import batch, engine, gpu, pixels
        native = pixels.status()
        if native["available"]:
            row["native"] = {k: native[k] for k in ("available", "abi", "sha256", "max_workers")}
        else:
            row["native"] = dict(available=False, reason="disabled" if os.environ.get("SILVERLAY_NATIVE") == "0" else "no_native")
        row["environment"] = dict(opencv=cv2.__version__, numpy=np.__version__, cv_threads=cv2.getNumThreads(),
                                  omp_threads=int(os.environ["OMP_NUM_THREADS"]) if os.environ["OMP_NUM_THREADS"].isdigit() else None)
        if not source.is_file():
            return {**row, "reason": "missing"}
        stage = "read"
        timings = row["cpu_ms"] = {}
        doc, timings["decode"] = _measure(engine.load_document, source)
        if doc.source_hash != SAMPLES[key][2]:
            return {**row, "reason": "checksum"}
        row["sha256"] = doc.source_hash
        row["size"] = [doc.width, doc.height]
        if key in RAW:
            preview, timings["proxy"] = _measure(engine.load_proxy, source, 1800)
            if preview.source_hash != doc.source_hash:
                return {**row, "reason": "checksum"}
            row["raw"] = dict(method=preview.metadata.get("raw_proxy_method", "half_size"),
                              libraw=doc.metadata.get("raw_engine"))
        else:
            preview, timings["proxy"] = _measure(engine.prepare_preview, doc, 1800)
        quick, timings["quick_input"] = _measure(engine.prepare_preview, preview, 960)
        frames = dict(quick=quick, preview=preview, full=doc)
        row["dimensions"] = {k: [v.width, v.height] for k, v in frames.items()}
        state = {}
        if key not in RAW:
            start = perf_counter()
            try:
                faces = batch._detect(doc)
            except (ImportError, RuntimeError, OSError, ValueError):
                row["warning"] = "face"
                faces = []
            timings["detect"] = round((perf_counter()-start)*1000, 3)
            row["faces"] = len(faces)
            if faces:
                state["face"] = faces[0]
            # Neither CC0 landscape is expected to contain a face.
        stage = "render"
        patch = row["edits"] = _recipe(key, bool(state))
        cpu = {}
        warmup, timings["first"] = _measure(engine.render, quick, patch, portrait_state=state)
        _check_frame(warmup, quick)
        del warmup
        for name, view in frames.items():
            cpu[name], timings[name] = _measure(engine.render, view, patch, portrait_state=state)
            _check_frame(cpu[name], view)
        if gpu.STATUS["calls"]:
            raise RuntimeError("Unexpected OpenCL call on CPU baseline")
        stage = "write"
        _, timings["write"] = _measure(_encode, folder / "full.jpg", cpu["full"])
        row["output"], timings["readback"] = _measure(_readback, folder, doc)
        stage = "read"
        if engine.hash_file(source) != doc.source_hash:
            return {**row, "reason": "checksum"}
        row["peak_mib"] = _peak_mib()
        row["status"] = "ok"
        # A broken device driver must not destroy the completed CPU measurement.
        stage = "write"
        _save(folder / "cpu.json", row)
        if not cpu_only:
            stage = "opencl"
            row["opencl"] = _compare_opencl(cpu, frames, patch, state)
        return row
    except Exception:
        if stage == "opencl":
            return {**row, "opencl": {"reason": "interrupted"}}
        return {**row, "status": "error", "reason": stage}
    finally:
        if "qingying.portrait" in sys.modules:
            from qingying.portrait import close_models
            close_models()


def _run_sample(key, folder, practice, cpu_only, no_native):
    case = folder / key
    case.mkdir()
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()),
           "--worker", key, "--out", str(case)]
    if practice:
        cmd.append(str(practice))
    if cpu_only:
        cmd.append("--cpu-only")
    if no_native:
        cmd.append("--no-native")
    reason = "incomplete"
    started = perf_counter()
    try:
        process = subprocess.run(cmd, timeout=900, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if process.returncode == 0:
            result = json.loads((case / "result.json").read_text("utf8"))
            result["wall_s"] = round(perf_counter()-started, 3)
            return result
    except subprocess.TimeoutExpired:
        reason = "timeout"
    except (ValueError, OSError):
        pass
    try:
        saved = json.loads((case / "cpu.json").read_text("utf8"))
        if not cpu_only:
            saved["opencl"] = {"reason": "interrupted"}
        return {**saved, "warning": reason, "wall_s": round(perf_counter()-started, 3)}
    except (ValueError, OSError):
        return {"key": key, "sample": SAMPLES[key][0], "status": "error", "reason": reason}


def _cpu_label():
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return _label(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text("utf8").splitlines():
                if line.startswith("model name"):
                    return _label(line.partition(":")[2])
    except (OSError, UnicodeError, ImportError):
        pass
    return _label(platform.machine())


def _gpu_state(row):
    gpu = row.get("opencl", {})
    stages = tuple(gpu.get("stages", {}).values())
    if not stages:
        return gpu.get("reason", "cpu_only")
    if all(s["route"] == "opencl" for s in stages):
        return "opencl"
    if any(s["route"] in ("mixed", "opencl") for s in stages):
        return "mixed"
    if any(s["route"] == "unverified" for s in stages):
        return "unverified"
    return "fallback"


def _summary(report):
    rows = [i for i in report["photos"] if i["status"] == "ok"]
    modes = {_gpu_state(i) for i in rows}
    if not rows:
        return "没有可用结果"
    if modes == {"opencl"}:
        return "GPU 完成 OpenCL 运算"
    if {"opencl", "mixed"} & modes:
        return "部分运算使用 GPU"
    if modes & {"interrupted", "previous"}:
        return "OpenCL 中断 · CPU 结果已保留"
    if "unverified" in modes:
        return "OpenCL 设备未核实"
    if "fallback" in modes:
        return "OpenCL 回退 CPU"
    return "仅测 CPU"


def _gpu_table(row):
    gpu = row.get("opencl", {})
    if not gpu.get("stages"):
        return "<p>" + REASONS[gpu.get("reason", "cpu_only")] + "</p>"
    device = gpu.get("device")
    if device:
        hardware = f'{device["name"]} · {device["memory_mib"]:,} MiB · 驱动 {device["driver"]}'
    else:
        hardware = "未确认 GPU 运算"
    lines = []
    titles = {"first": "首次请求", "quick": "快速预览", "preview": "清晰预览", "full": "原尺寸"}
    labels = {"fallback": "回退 CPU", "mixed": "混合", "opencl": "OpenCL", "unverified": "未核实"}
    reasons = []
    for stage, result in gpu["stages"].items():
        diff = result["difference"]
        if result["reason"]:
            reasons.append(REASONS[result["reason"]])
        if diff["over_one_u8"]:
            reasons.append("检测到超过 1 级的差异，请复核画面。")
        lines.append(f'<tr><th>{titles[stage]}</th><td>{labels[result["route"]]}</td>'
                     f'<td>{result["ms"]:.2f}</td><td>{result["calls"]}</td>'
                     f'<td>{diff["mean_abs_255"]:.6f}</td><td>{diff["max_abs_255"]:.5f}</td>'
                     f'<td>{diff["over_one_u8"]:,}</td></tr>')
    return (f'<p>{escape(hardware)}</p><div class="scroll"><table>'
            '<thead><tr><th>阶段</th><th>路径</th><th>毫秒</th><th>调用</th><th>平均差</th>'
            '<th>最大差</th><th>超一级</th></tr></thead><tbody>' + "".join(lines) +
            '</tbody></table></div><p>' + " ".join(dict.fromkeys(reasons)) + '</p>')


def _number(value):
    return f"{value:,.2f}" if value is not None else "—"


def _html(report):
    rows = report["photos"]
    successes = [item for item in rows if item["status"] == "ok"]
    machine = report["machine"]
    started = report["started"].replace("T", " ")
    system = machine["system"] + (" · Wine 兼容层" if any(r.get("wine") for r in rows) else "")
    intro = " · ".join((system, machine["cpu"], f'{machine["logical_cpus"]} 逻辑处理器',
                        "Python " + machine["python"]))
    lines = ["""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Silverlay · 本机实测</title>
<style>
:root{color-scheme:dark;--blue:#afc1ff;--muted:#b5b9c5;--line:#393c45}
*{box-sizing:border-box}body{margin:auto;padding:23px clamp(13px,3vw,36px) 52px;
max-width:1360px;color:#eef0f6;background:#151619;font:15px/1.64 "Segoe UI","Microsoft YaHei UI",sans-serif}
header,.line{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;justify-content:space-between}
header{padding-bottom:15px;border-bottom:1px solid var(--line)}
header b{color:var(--blue);font-size:20px}a{color:var(--blue);text-underline-offset:.27em}
h1,h2,h3{font-weight:570;line-height:1.38}h1{font-size:clamp(23px,3.2vw,32px);margin:25px 0 7px}h2{font-size:20px;margin:30px 0 10px}
h3{font-size:17px;margin:0}p,small{color:var(--muted);margin:.45em 0}p{max-width:95ch}
.scroll{overflow-x:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:right;font-size:14px}
th{font-weight:500}th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:1px}thead{color:var(--muted)}.hot{color:var(--blue)}
article{display:grid;grid-template-columns:minmax(160px,27%) minmax(0,1fr);gap:22px;padding:20px 0;border-top:1px solid var(--line)}
article div{min-width:0}img{width:100%;height:auto;display:block;border-radius:4px}summary{cursor:pointer;color:var(--blue)}
footer{border-top:1px solid var(--line);padding-top:12px}details{padding:6px 0}
@media(max-width:900px){article{grid-template-columns:1fr;gap:12px}article a img{max-width:430px}th,td{font-size:13px;padding:7px}header{gap:6px}
th:first-child{position:sticky;left:0;background:#151619}.scroll::before{content:"左右滑动查看完整表格";color:var(--muted);font-size:12px}}
</style></head><body>""",
        f'<header><div><b>Silverlay</b>　{escape(report["version"])} · 设备实测</div>'
        f'<small>{escape(started)}</small><a href="report.json">查看测量数据</a></header>',
        f'<h1>{len(successes)} / {len(rows)} 张完成　{_summary(report)}</h1>',
        f'<p>{escape(intro)}</p>',
        f'<p>串行运行共用 {report["wall_s"]:.2f} 秒，含启动独立进程和复核。下表为未启用 OpenCL 时的单次实测，时间单位为毫秒。</p>',
        '<h2>CPU 基线</h2><div class="scroll"><table><thead><tr><th>样片</th>'
        '<th>原片解码</th><th>预览准备</th><th>人脸定位</th><th>首次 960</th><th>再次 960</th>'
        '<th>清晰预览</th><th>原尺寸</th><th>编码写盘</th><th>回读</th><th>峰值 MiB</th></tr></thead><tbody>']
    for item in rows:
        if item["status"] != "ok":
            lines.append(f'<tr><th>{item["sample"]}</th><td colspan="10">{REASONS[item["reason"]]}</td></tr>')
            continue
        t = item["cpu_ms"]
        values = [t["decode"], t["proxy"] + t["quick_input"], t.get("detect"), t["first"], t["quick"],
                  t["preview"], t["full"], t["write"], t["readback"], item.get("peak_mib")]
        lines.append(f'<tr><th>{item["sample"]}</th>' + "".join(f"<td>{_number(v)}</td>" for v in values) + "</tr>")
    lines.append('</tbody></table></div><h2>成片与 OpenCL 对照</h2>'
                 '<p>点击照片查看 CPU 输出的原尺寸 JPEG。驱动报告 GPU 且引擎确实完成运算时才记录 GPU 路径。'
                 '平均差和最大差以 8 位刻度表示，超一级统计量化后相差超过 1 的颜色通道数。</p>')
    for item in successes:
        key = item["key"]
        width, height = item["size"]
        preview = item["dimensions"]["preview"]
        native = "本地 CPU 库可用" if item["native"]["available"] else REASONS[item["native"]["reason"]]
        face = f' · {item["faces"]} 张人脸' if "faces" in item else ""
        lines.append(f'<article><a href="{key}/full.jpg"><img alt="{item["sample"]}" src="{key}/view.jpg"></a>'
                     f'<div><div class="line"><h3>{SAMPLES[key][1]}</h3><small>{width} × {height}{face}</small></div>'
                     f'<p>{native}　清晰预览 {preview[0]} × {preview[1]}</p>')
        if item.get("warning"):
            lines.append(f'<p class="hot">{REASONS[item["warning"]]}</p>')
        lines.append(_gpu_table(item))
        lines.append('</div></article>')
    lines.append("""<footer>
<details open><summary>测量范围</summary>
<p>原片解码含原始文件校验。RAW 预览从同一文件另行显影，JPEG 预览从已解码图像缩小。预览准备包含 960 像素输入的生成。只对 JPEG 样片测人脸检测，含首次模型初始化。清晰预览长边上限为 1800，不放大较小照片。</p>
<p>渲染使用固定编辑参数，包含适用的镜头和降噪计算，不含界面绘制、解码与写盘。编码写盘从已完成的 CPU 图像开始，包含 sRGB 转码、JPEG 质量 94、刷新和系统同步。回读包含文件校验、缩图解码及小图写出。</p>
<p>OpenCL 首次请求使用 960 预览，可能包含编译和设备发现。若回退，在首个没有 GPU 调用的阶段停止追加测量。调用数指完成的引擎操作，其他环节仍可能由 CPU 处理。内部模型、数据及驱动缓存可以复用，不能把两行耗时直接解释为整机加速比。</p>
<p>峰值为本图 CPU 阶段结束时的进程累计工作集或驻留集，包含保留的对照数据。显存、功耗及其他进程均未测量。无测量值显示为横线。</p></details>
<p>仅在本机生成。报告内链接对应本次的成片与小图。再次运行会新建目录。</p></footer></body></html>""")
    return "\n".join(lines)


def _benchmark(opts, folder):
    from qingying import __version__
    keys = [k for k in SAMPLES if k not in RAW or opts.practice]
    started = perf_counter()
    report = dict(format="silverlay-device-benchmark", schema=1, version=__version__,
                  started=datetime.now().astimezone().isoformat(timespec="seconds"),
                  machine=dict(system=_label(platform.system()), arch=_label(platform.machine()),
                               cpu=_cpu_label(), logical_cpus=os.cpu_count() or 1, python=platform.python_version()),
                  opencl_requested=not opts.cpu_only,
                  native_disabled=opts.no_native or os.environ.get("SILVERLAY_NATIVE") == "0",
                  photos=[])
    interrupted = False
    for n, key in enumerate(keys, 1):
        print(f'[{n}/{len(keys)}] {SAMPLES[key][0]} ...', flush=True)
        row = _run_sample(key, folder, opts.practice, opts.cpu_only or interrupted, opts.no_native)
        if interrupted and row["status"] == "ok":
            row["opencl"] = {"reason": "previous"}
        report["photos"].append(row)
        if _gpu_state(row) == "interrupted":
            interrupted = True
        if row["status"] == "ok":
            t = row["cpu_ms"]
            print(f'  CPU {t["full"]:.1f} ms · JPEG {t["write"]:.1f} ms · {_gpu_state(row)}', flush=True)
        else:
            print("  " + REASONS[row["reason"]], flush=True)
    report["wall_s"] = round(perf_counter()-started, 3)
    report["gpu_exercised"] = any(_gpu_state(r) in ("opencl", "mixed") for r in report["photos"])
    report["pixel_review_advised"] = any(
        s["difference"]["over_one_u8"] > 0 for row in report["photos"]
        for s in row.get("opencl", {}).get("stages", {}).values())
    report["complete"] = all(r["status"] == "ok" and not r.get("warning")
                             and _gpu_state(r) not in ("interrupted", "previous") for r in report["photos"])
    _save(folder / "report.json", report)
    with (folder / "index.html").open("x", encoding="utf8") as out:
        out.write(_html(report))
    print(_summary(report), flush=True)
    if report["pixel_review_advised"]:
        print("部分颜色通道相差超过 1 级，请查看报告。", flush=True)
    print("报告已保存", folder / "index.html", flush=True)
    return 0 if report["complete"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Silverlay 本机设备验收，默认使用随包的两张风景照片。")
    parser.add_argument("practice", nargs="?", type=Path, help="可选的练习包根目录，追加两张 RAW")
    parser.add_argument("--out", type=Path, help="新建结果目录的父目录")
    parser.add_argument("--cpu-only", action="store_true", help="关闭本次 OpenCL 对照")
    parser.add_argument("--no-native", action="store_true", help="关闭本次可选 CPU 库")
    parser.add_argument("--worker", choices=SAMPLES, help=argparse.SUPPRESS)
    opts = parser.parse_args(argv)
    try:
        if opts.practice:
            opts.practice = opts.practice.expanduser().resolve()
        if opts.worker:
            if not opts.out or (opts.worker in RAW and not opts.practice):
                return 2
            result = _worker(opts.worker, opts.out, opts.practice, opts.cpu_only, opts.no_native)
            _save(opts.out / "result.json", result)
            return 0
        return _benchmark(opts, _folder(opts.out))
    except (OSError, RuntimeError):
        print("无法访问本次测试目录，请检查路径、权限与磁盘空间。", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
