"""OpenCL interior hair kernels are optional and share the normal GPU switch."""
import numpy as np
import pytest

from qingying import gpu, hair_colour as hair, hair_gpu


def _scene():
    y, x = np.indices((256, 293), dtype=np.float32)
    theta = .41*np.sin(.035*x+.012*y)
    field = np.sin(theta), np.cos(theta), np.full_like(y, .72)
    tone = 38. + 7.*np.cos(x*.86 + 3.*theta) + 1.1*np.sin(y*.82)
    tone += 19.*np.exp(-.45*(y - 86. - .21*x)**2)
    matte = np.float32((x > 7) & (x < 278) & (y > 5))
    matte[112:144, 43] = 0.
    return tone, matte, field


def test_disabled_small_and_failed_device_use_cpu(monkeypatch):
    tone, _, (tx, ty, _) = _scene()
    errors = []
    monkeypatch.setattr(gpu, "failed", errors.append)
    monkeypatch.setattr(gpu, "enabled", lambda: False)
    expected = hair._line_support(tone, tx, ty)

    def reject(*args):
        raise RuntimeError("test build failure")

    monkeypatch.setattr(hair_gpu, "_run", reject)
    monkeypatch.setattr(gpu, "enabled", lambda: True)
    assert hair_gpu.line_support(tone[:23], tx[:23], ty[:23]) is None
    assert hair_gpu.line_support(tone, tx[:-1], ty) is None
    assert hair_gpu.line_support(tone.astype(np.float64), tx, ty) is None
    assert not errors
    np.testing.assert_array_equal(hair._line_support(tone, tx, ty), expected)
    assert len(errors) == 1


def test_new_hair_passes_on_actual_opencl(monkeypatch):
    if not gpu.enabled():
        pytest.skip("OpenCL disabled")
    pytest.importorskip("pyopencl")
    try:
        with gpu._LOCK:
            gpu._init()
    except Exception as error:
        pytest.skip(f"No OpenCL GPU: {error}")
    tone, mask, field = _scene()
    tx, ty, _ = field
    image = np.dstack((tone*.01, tone*.008, tone*.006))
    params = {"hair_silk": 85., "hair_strand": 72., "hair_lustre": 34.}

    def run():
        lines = hair._line_support(np.sin(tone), tx, ty)
        lock = hair._lock_relief(tone, mask, 1.25, field, disorder=mask)
        profile = hair._follow_profile(field, mask, 1.22, (np.sin(tone), np.cos(tone)), 40.*mask)
        result = hair._tile(image, mask, None, None, params, 1.1)
        return lines, lock, profile, result

    with monkeypatch.context() as patch:
        patch.setenv("QINGYING_GPU", "0")
        baseline = run()
    names = []
    original = hair_gpu._run

    def record(name, *args):
        data = original(name, *args)
        if data is not None:
            names.append(name)
        return data

    monkeypatch.setattr(hair_gpu, "_run", record)
    lines, lock, profile, result = run()
    assert set(names) == {"hair_lines", "hair_profiles", "hair_relief"}, gpu.STATUS
    np.testing.assert_allclose(lines, baseline[0], atol=2.e-5)
    # At half bins, rounding of a normalized tangent can move one donor
    # by a single 1/32-pixel interpolation step. Check the actual RGB too.
    for current, reference in ((lock, baseline[1]), (profile, baseline[2])):
        assert np.mean(abs(current - reference)) < 2.e-5
    np.testing.assert_allclose(result, baseline[3], atol=1./1024.)
    np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
