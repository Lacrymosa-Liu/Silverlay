"""Offline benchmark contracts. A GPU and local native library are optional."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from tools import benchmark_device as bench


def test_fixed_inputs_match_released_files_and_practice_manifest(tmp_path):
    credits = json.loads((bench.ROOT / "samples/credits.json").read_text("utf8"))
    raws = json.loads((bench.ROOT / "docs/raw-sources.json").read_text("utf8"))
    assert {k for k in bench.SAMPLES if k not in bench.RAW} == {"garden", "city"}
    for key, (name, _, digest) in bench.SAMPLES.items():
        source = bench._source(key, tmp_path)
        if key in bench.RAW:
            assert source == tmp_path / "RAW" / name
            assert raws[key]["file"] == name and raws[key]["sha256"] == digest
        else:
            assert source.parent == bench.ROOT / "samples" / "photos"
            assert credits[name]["sha256"] == digest
            assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_unique_output_and_exclusive_creation(tmp_path):
    parent = tmp_path / "本机 验收 & 对照"
    a, b = bench._folder(parent), bench._folder(parent)
    assert a.parent == b.parent == parent and a != b
    f = a / "report.json"
    bench._save(f, {"ok": True})
    with pytest.raises(FileExistsError):
        bench._save(f, {"ok": False})
    assert json.loads(f.read_text("utf8")) == {"ok": True}
    output = a / "full.jpg"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        bench._encode(output, np.ones((12, 12, 3), "f4"))
    assert output.read_bytes() == b"existing"


def test_differences_are_all_rgb_samples_and_use_unrounded_maximum():
    a = np.zeros((195, 17, 3), "f4")
    b = a.copy()
    b[-1, 4, 0] = 5. / 255.
    b[100, 3, 1] = 1. / 255.
    b[10, 2, 2] = .25 / 255.
    measured = bench._difference(a, b)
    assert measured["samples"] == a.size
    assert measured["mean_abs_255"] == pytest.approx(6.25/a.size, abs=1.e-8)
    assert measured["max_abs_255"] == pytest.approx(5.)
    assert measured["over_one_u8"] == 1 and measured["changed_u8"] == 2
    b[-1, 5, 2] = np.nan
    with pytest.raises(ValueError):
        bench._difference(a, b)
    with pytest.raises(ValueError):
        bench._difference(a, b[:10])


@pytest.mark.parametrize("calls,device,status,route", [
    (0, {"name":"GPU"}, {}, "fallback"),
    (3, None, {}, "unverified"),
    (1, {"name":"GPU"}, {"fallbacks":["allocation failed"]}, "mixed"),
    (3, {"name":"GPU"}, {}, "opencl"),
])
def test_name_or_call_count_alone_never_proves_gpu(calls, device, status, route):
    assert bench._route(calls, device, status)[0] == route


def test_cpu_opencl_device_is_not_reported_as_a_gpu(monkeypatch):
    cl = SimpleNamespace(device_type=SimpleNamespace(GPU=4, CPU=2))
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    test = SimpleNamespace(type=2, name="CPU OpenCL", vendor="Reference", driver_version="1",
                           global_mem_size=4 * 1024**3)
    gpu = SimpleNamespace(_CTX=SimpleNamespace(devices=[test]))
    assert bench._device(gpu) is None
    test.type = 6
    assert bench._device(gpu) is None
    test.type = 4
    result = bench._device(gpu)
    assert result["memory_mib"] == 4096
    test.driver_version = r"C:\Users\Photographer\private"
    assert not bench._device(gpu)["driver"]


@pytest.mark.parametrize("working", [True, False])
def test_timed_device_request_uses_counter_delta_and_stops_on_cpu_fallback(monkeypatch, working):
    from qingying import engine, gpu
    x = np.random.default_rng(830).random((74, 98, 3), dtype=np.float32)
    doc = engine.Document("fixture", x)
    status = dict(calls=11, device="stale", fallbacks=[], unavailable=None)
    monkeypatch.setenv("QINGYING_GPU", "0")
    monkeypatch.setattr(gpu, "STATUS", status)
    monkeypatch.setattr(bench, "_device", lambda _: {"name": "test GPU"})

    def render(frame, params, portrait_state):
        assert gpu.enabled() and frame is doc
        if working:
            status["calls"] += 3
        else:
            status["fallbacks"].append("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR")
        return frame.rgb.copy()
    monkeypatch.setattr(engine, "render", render)
    frames = dict(quick=doc, preview=doc, full=doc)
    result = bench._compare_opencl({k: x for k in frames}, frames, {}, {})
    if working:
        assert list(result["stages"]) == ["first", "quick", "preview", "full"]
        assert all(v["route"] == "opencl" and v["calls"] == 3 for v in result["stages"].values())
    else:
        assert list(result["stages"]) == ["first"] and "device" not in result
        assert result["stages"]["first"]["reason"] == "no_gpu"
        assert result["stages"]["first"]["calls"] == 0
    assert all(v["difference"]["changed_u8"] == 0 for v in result["stages"].values())


def test_interrupted_device_keeps_completed_cpu_record(monkeypatch, tmp_path):
    def stop(command, **options):
        assert "-I" in command and "-B" in command
        path = Path(command[command.index("--out") + 1])
        bench._save(path / "cpu.json", {"status":"ok", "key":"garden", "cpu_ms":{"full":345.}})
        raise subprocess.TimeoutExpired(command, 900)
    monkeypatch.setattr(bench.subprocess, "run", stop)
    result = bench._run_sample("garden", tmp_path, None, False, False)
    assert result["status"] == "ok" and result["cpu_ms"]["full"] == 345.
    assert result["warning"] == "timeout" and bench._gpu_state(result) == "interrupted"


def test_default_and_explicit_practice_routes_have_no_directory_disclosure(monkeypatch, tmp_path):
    requested = []
    def sample(key, folder, practice, cpu_only, no_native):
        requested.append((key, practice, cpu_only, no_native))
        return {"key":key, "sample":bench.SAMPLES[key][0], "status":"error", "reason":"missing"}
    monkeypatch.setattr(bench, "_run_sample", sample)
    first, second = bench._folder(tmp_path), bench._folder(tmp_path)
    args = argparse.Namespace(practice=None,cpu_only=True,no_native=True)
    assert bench._benchmark(args, first) == 1
    assert requested == [("garden", None, True, True), ("city", None, True, True)]
    requested.clear()
    args.practice = tmp_path / "练习 & 路径"
    assert bench._benchmark(args, second) == 1
    assert [entry[0] for entry in requested] == list(bench.SAMPLES)
    for folder in (first, second):
        for path in (folder/"report.json", folder/"index.html"):
            text = path.read_text("utf8")
            assert str(tmp_path) not in text and "练习 & 路径" not in text
            assert str(bench.ROOT) not in text and "file://" not in text


def test_isolated_landscape_cpu_render_without_native_library(tmp_path):
    # One bundled sample only. The child owns its threads and model lifetime.
    item = bench._run_sample("garden", tmp_path, None, True, True)
    assert item["status"] == "ok" and item["native"]["available"] is False
    assert "opencl" not in item and item["faces"] == 0
    assert not item.get("warning")
    assert item["size"] == [1600,1067]
    assert all(item["cpu_ms"][stage] > 0 for stage in ("decode","detect","quick","full","write"))
    path = tmp_path / "garden/full.jpg"
    with Image.open(path) as output:
        assert output.size == tuple(item["size"]) and output.info.get("icc_profile")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["output"]["sha256"]
    assert str(tmp_path) not in json.dumps(item, ensure_ascii=False)
