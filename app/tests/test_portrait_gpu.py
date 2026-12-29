"""Face-relative lighting fields must remain usable without an OpenCL GPU."""
import numpy as np
import pytest

from qingying import gpu, portrait_gpu
from qingying.portrait_precision import _Layout


def _sample(size=280):
    points = np.random.default_rng(11).uniform(20., size-20., (478, 2)).astype(np.float32)
    layout = _Layout(points, (size, size + 1), size * .66)
    specs = ((points[50], .107, .081), (layout.centres((123, 352), .09), .128, .089))
    reference = (layout.field(*specs[0]), layout.pair((123, 352), .128, .089, .09))
    return layout, specs, reference


@pytest.mark.parametrize("reason", ["disabled", "small", "budget"])
def test_cpu_paths_skip_device_initialization(monkeypatch, reason):
    monkeypatch.setenv("QINGYING_GPU", "0" if reason == "disabled" else "1")
    monkeypatch.setattr(gpu, "STATUS", dict(unavailable=None))
    monkeypatch.setattr(gpu, "_init", lambda: pytest.fail("Unnecessary device setup"))
    if reason == "budget":
        monkeypatch.setattr(portrait_gpu, "_BUDGET", 1024)
    layout, specs, expected = _sample(96 if reason == "small" else 280)
    np.testing.assert_array_equal(layout.fields(*specs), expected)


def test_build_failure_is_local_to_the_program_and_context(monkeypatch):
    monkeypatch.setenv("QINGYING_GPU", "1")
    monkeypatch.setattr(gpu, "STATUS", dict(unavailable=None, memory_bytes=2**30,
                                            max_allocation_bytes=2**28, fallbacks=[]))
    monkeypatch.setattr(gpu, "_init", lambda: None)
    monkeypatch.setattr(gpu, "_CTX", object())
    monkeypatch.setattr(portrait_gpu, "_context", None)
    monkeypatch.setattr(portrait_gpu, "_kernel", None)
    calls = []

    def reject(ctx):
        calls.append(ctx)
        raise RuntimeError("Unsupported portrait program")

    monkeypatch.setattr(portrait_gpu, "_compile", reject)
    layout, specs, expected = _sample()
    for _ in range(2):
        np.testing.assert_array_equal(layout.fields(*specs), expected)
    assert calls == [gpu._CTX] and gpu.enabled() and gpu.STATUS["fallbacks"]
    monkeypatch.setattr(gpu, "_CTX", object())
    np.testing.assert_array_equal(layout.fields(*specs), expected)
    assert len(calls) == 2


def test_opencl_fields_when_available():
    if not gpu.enabled():
        pytest.skip("GPU disabled")
    try:
        with gpu._LOCK:
            gpu._init()
    except Exception as error:
        pytest.skip(f"No OpenCL GPU: {error}")
    layout, specs, expected = _sample()
    result = portrait_gpu.fields(layout, specs)
    assert result is not None, gpu.STATUS["fallbacks"]
    np.testing.assert_allclose(result, expected, atol=4.e-7, rtol=1.e-6)
