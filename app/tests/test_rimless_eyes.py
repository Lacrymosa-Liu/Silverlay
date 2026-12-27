"""Independent specification for the optional reflective nose-bridge fallback."""
from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from qingying import analysis, eye_makeup
from tests.test_portrait_guardrails import _eyes


def _rimless(omit=(), roll=0.):
    # A standard 332 x 210 eye plate with no continuous upper or lower rims.
    image = np.full((210, 332, 3), (.68, .56, .47), np.float32)
    lines = {
        "centre": ((151, 60), (181, 62)),
        "left": ((128, 59), (147, 60)),
        "right": ((181, 62), (201, 63)),
        "pad_a": ((147, 71), (145, 88)),
        "pad_b": ((183, 72), (186, 89)),
    }
    for k, (a, b) in lines.items():
        if k not in omit:
            ink = (.39, .33, .29) if k.startswith("pad") else (.96, .91, .79)
            cv2.line(image, a, b, ink, 2)
    _, face = _eyes("bridge", roll)
    if roll:
        transform = cv2.getRotationMatrix2D((166., 76.), roll, 1.)
        image = cv2.warpAffine(image, transform, (332, 210), borderMode=cv2.BORDER_REPLICATE)
    return image, face


@pytest.mark.parametrize("roll", [-13., 0., 11.])
def test_rimless_reflections_suppress_eye_paint_and_shape(roll):
    rgb, face = _rimless(roll=roll)
    original = rgb.copy()
    with patch.object(eye_makeup, "_rimless_risk", return_value=0.):
        without = eye_makeup.eye_safety(rgb, face)
    assert without["eye_geometry_ok"] and without["eye_frame_risk"] < .45
    result = eye_makeup.eye_safety(rgb, face)
    assert result["eye_frame_risk"] > .69 and not result["eye_geometry_ok"]
    assert result["eye_visibility_left"] == result["eye_visibility_right"] == 0.
    proposal = {"eye_liner": 52., "eye_brighten": 45., "lower_lid_light": 23., "skin_smooth": 24.}
    analysis._protect_gaze(proposal, result)
    assert proposal == {"eye_liner": 0., "eye_brighten": 0., "lower_lid_light": 0., "skin_smooth": 24.}
    assert np.array_equal(original, rgb)


@pytest.mark.parametrize("missing", ["centre", "left", "right", "pad_a", "pad_b"])
def test_the_bridge_both_glints_and_both_pads_must_agree(missing):
    rgb, face = _rimless(omit=(missing,))
    assert eye_makeup._rimless_risk(rgb, 145.) == 0.
    assert eye_makeup.eye_safety(rgb, face)["eye_geometry_ok"]


def test_insufficient_resolution_and_unpaired_reflections_are_safe():
    rgb, _ = _rimless()
    assert eye_makeup._rimless_risk(rgb, 44.) == 0.
    shifted, _ = _rimless(omit=("pad_a", "pad_b"))
    for x in [146, 183]:
        cv2.line(shifted, (x, 104), (x, 125), (.30, .29, .26), 2)
    assert eye_makeup._rimless_risk(shifted, 145.) == 0.


def test_existing_single_eye_veto_is_not_strengthened(monkeypatch):
    rgb, face = _rimless()
    monkeypatch.setattr(eye_makeup, "_frame_risk", lambda *args: .54)
    with patch.object(eye_makeup, "_rimless_risk", side_effect=AssertionError("redundant check")):
        result = eye_makeup.eye_safety(rgb, face)
    assert result["eye_frame_risk"] == .54 and not result["eye_geometry_ok"]


@pytest.mark.parametrize("kind", ["upper", "lower"])
def test_existing_paired_frame_path_never_needs_a_fallback(kind):
    rgb, face = _eyes(kind)
    with patch.object(eye_makeup, "_rimless_risk", side_effect=AssertionError("redundant check")):
        assert eye_makeup.eye_safety(rgb, face)["eye_frame_risk"] > .69
