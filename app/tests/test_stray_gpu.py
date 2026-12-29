"""Check optional OpenCL detection and its exact CPU fallback."""

import numpy as np
import pytest

from qingying import gpu, stray_gpu, stray_lines


def _scene():
    y, x = np.indices((437, 519), np.float32)
    dark = np.exp(-.5*((x - 7.1 - .63*y)/.84)**2)
    light = np.exp(-.5*((y - 426.2 + .72*x)/.74)**2)
    gray = 124. + x*.016 + light*22. - dark*35.
    domain = (x < 475) & ((x + 3*y) % 37 != 0)
    gray.flags.writeable = domain.flags.writeable = False
    return gray, domain


def _equal(before, after):
    assert before is not None and after is not None
    for a, b in zip(before, after, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()


def test_rejected_build_is_remembered_per_context(monkeypatch):
    first, second = object(), object()
    attempts = []

    class Program:
        def __init__(self, ctx, source):
            attempts.append(ctx)

        def build(self):
            if attempts[-1] is first:
                raise RuntimeError("driver rejected program")
            return self

    monkeypatch.setattr(stray_gpu, "_CONTEXT", None)
    monkeypatch.setattr(stray_gpu, "_PROGRAM", None)
    cl = type("FakeCL", (), {"Program": Program})
    with pytest.raises(RuntimeError, match="driver rejected"):
        stray_gpu._program(cl, first)
    assert stray_gpu._program(cl, first) is None
    compiled = stray_gpu._program(cl, second)
    assert compiled is not None and stray_gpu._program(cl, second) is compiled
    assert attempts == [first, second]


def test_opencl_error_preserves_cpu_result_and_skips_small_searches(monkeypatch):
    gray, domain = _scene()
    errors = []

    def fail(*_):
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(stray_gpu, "_select", fail)
    monkeypatch.setattr(gpu, "failed", errors.append)
    monkeypatch.setattr(gpu, "enabled", lambda: False)
    expected = stray_lines._peaks(gray, domain)
    monkeypatch.setattr(gpu, "enabled", lambda: True)
    stray_lines._peaks(gray[:112], domain[:112])
    assert not errors
    _equal(expected, stray_lines._peaks(gray, domain))
    assert len(errors) == 1 and str(errors[0]) == "device unavailable"


@pytest.mark.parametrize("fine_sign", [None, -1., 1.])
def test_opencl_reproduces_ordered_cpu_peaks(monkeypatch, fine_sign):
    if not gpu.enabled():
        pytest.skip("OpenCL disabled")
    pytest.importorskip("pyopencl")
    try:
        with gpu._LOCK:
            gpu._init()
    except Exception as error:
        pytest.skip(f"No usable OpenCL device: {error}")
    gray, domain = _scene()
    with monkeypatch.context() as patch:
        patch.setenv("QINGYING_GPU", "0")
        expected = stray_lines._peaks(gray, domain, fine_sign)
    for _ in range(2):
        calls = gpu.STATUS["calls"]
        result = stray_lines._peaks(gray, domain, fine_sign)
        assert gpu.STATUS["calls"] == calls + 1, gpu.STATUS["fallbacks"]
        assert gpu.STATUS["last_operation"] == "hair_ridges"
        _equal(expected, result)
