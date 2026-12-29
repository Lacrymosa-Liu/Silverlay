"""Verified DNG white balance when the generic camera XYZ table is unavailable."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import rawpy
import tifffile

from qingying import engine, raw_balance as wb
from tests.test_raw_balance import camera


def profile(tmp_path, *, slot=0, fault="", scales=True):
    """Small real TIFF directory with independent active colour transform."""
    raw = camera("canon")
    matrix = raw.rgb_xyz_matrix.astype(float)
    response = matrix @ wb._XYZ
    transform = np.linalg.inv(response / response.sum(axis=1, keepdims=True))
    raw.color_matrix = np.column_stack((transform, np.zeros(3)))
    raw.rgb_xyz_matrix = np.zeros((4, 3))
    gains = np.array(raw.camera_whitebalance[:3], float)
    neutral = gains[1] / gains

    def rational(code, values):
        terms = [(int(round(v * 1e6)), 1_000_000) for v in np.ravel(values)]
        if fault == "denominator" and code == 50728:
            terms[0] = (1, 0)
        return code, "2I" if len(terms) == 3 else "2i", len(terms), sum(terms, ()), False

    if fault == "neutral":
        neutral[0] *= 1.2
    if fault == "transform":
        raw.color_matrix[0, :2] += [.05, -.05]  # Same white, different primaries.
    if fault == "fourth":
        raw.color_matrix[2, 3] = .1
    if fault == "daylight":
        raw.daylight_whitebalance[0] *= 1.15
    if fault == "gain":
        raw.camera_whitebalance[3] *= 1.1
    tags = [(50706, "B", 4, bytes([1, 4, 0, 0]), False)]
    if fault != "missing":
        tags.append(rational(50728, neutral))
    if scales:
        balance = np.array([1.08, 1., .95])
        calibration = np.array([[1., .04, -.04], [0., .95, .05], [.01, -.01, 1.]])
        matrix = np.linalg.solve(calibration, matrix / balance[:, None])
        tags.extend([rational(50727, balance), rational(50723 + slot, calibration),
                     (50931, "s", 0, "camera", False),
                     (50932, "s", 0, "other" if fault == "signature" else "camera", False)])
    for i in range(2):
        illuminant = 21 if i == slot or fault == "duplicate" else 17
        tags.append((50778 + i, "H", 1, 17 if fault == "absent" else illuminant, False))
        tags.append(rational(50721 + i, matrix if i == slot else np.eye(3)))
    path = tmp_path / "双光源.DNG"
    tifffile.imwrite(path, np.zeros((8, 8), "u2"), metadata=None, extratags=tags)
    return path, raw


@pytest.mark.parametrize("slot,scales", [(0, True), (1, True), (0, False), (1, False)])
def test_embedded_d65_matches_known_profile_and_leaves_as_shot_unchanged(tmp_path, slot, scales):
    path, raw = profile(tmp_path, slot=slot, scales=scales)
    assert not wb.calibration(raw)
    info = {"raw": True, **wb.dng_calibration(path, raw)}
    reference = {"raw": True, **wb.calibration(camera("canon"))}
    assert info["camera_wb_kelvin"] == reference["camera_wb_kelvin"]
    assert wb.settings(info, 0) == {"use_camera_wb": True}
    for k in (2000, 2850, 5000, 6504, 12000):
        np.testing.assert_allclose(wb.settings(info, k)["user_wb"],
                                   wb.settings(reference, k)["user_wb"], atol=2e-5)


@pytest.mark.parametrize("fault", ["absent", "duplicate", "signature", "neutral", "missing", "denominator",
                                  "daylight", "gain", "transform", "fourth"])
def test_mismatched_dng_and_camera_do_not_enable_kelvin(tmp_path, fault):
    path, raw = profile(tmp_path, fault=fault)
    assert wb.dng_calibration(path, raw) == {}


def test_bad_ifd_is_optional_and_the_image_plane_is_never_read(tmp_path, monkeypatch):
    path, raw = profile(tmp_path)
    monkeypatch.setattr(tifffile.TiffPage, "asarray", lambda *a, **kw: pytest.fail("Extra decode"))
    assert wb.dng_calibration(path, raw)
    path.write_bytes(b"incomplete")
    assert wb.dng_calibration(path, raw) == {}


def test_verified_dng_runs_sensor_development_only_on_request(tmp_path, monkeypatch):
    path, raw = profile(tmp_path)
    raw.sizes = SimpleNamespace(width=64, height=48, raw_width=64, raw_height=48,
                                iwidth=64, iheight=48, flip=0)
    calls = []

    def develop(**kwargs):
        calls.append(kwargs)
        return np.full((48, 64, 3), 32000, "u2")

    raw.postprocess = develop
    monkeypatch.setattr(rawpy, "imread", lambda p: nullcontext(raw))
    doc = engine.load_document(path)
    assert len(calls) == 1 and calls[0]["use_camera_wb"] and "user_wb" not in calls[0]
    assert wb.available(doc)
    engine.render(doc, {"raw_kelvin": 5000})
    assert len(calls) == 2 and not calls[1]["use_camera_wb"]
    assert calls[1]["user_wb"] == wb.settings(doc.metadata, 5000)["user_wb"]

    raw.rgb_xyz_matrix = camera("canon").rgb_xyz_matrix
    monkeypatch.setattr(wb, "dng_calibration", lambda *a: pytest.fail("Replaced trusted camera"))
    assert wb.available(engine.load_document(path))
