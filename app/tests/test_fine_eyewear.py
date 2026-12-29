"""Paired optical evidence must protect weak frames without vetoing makeup."""
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from qingying import analysis, eye_makeup
from tests.test_portrait_guardrails import _eyes


def _plate(kind, roll=0., *, omit=()):
    image, face = _eyes("bridge", roll)
    image[:] = (.64, .52, .48)
    if "bridge" not in omit:
        y = 33 if kind == "high" else 73
        cv2.line(image, (139, y), (193, y), (.32, .35, .44), 2)
    for name, center in (("left", 93), ("right", 239)):
        if name in omit:
            continue
        if kind == "sides":
            start, end = ((0, 71), (33, 75)) if name == "left" else ((299, 73), (331, 77))
            cv2.line(image, start, end, (.41, .39, .46), 2)
        else:
            x = np.arange(-41., 42.)
            y = 144. - .008 * x**2
            path = np.rint(np.column_stack((center+x, y))).astype(np.int32)
            cv2.polylines(image, [path], False, (.77, .61, .53), 2)
    if roll:
        m = cv2.getRotationMatrix2D((166., 76.), roll, 1.)
        image = cv2.warpAffine(image, m, (332, 210), borderMode=cv2.BORDER_REPLICATE)
    return image, face


@pytest.mark.parametrize("angle", (-13., 0., 10.))
@pytest.mark.parametrize("kind", ("high", "sides"))
def test_high_bridge_or_temple_pair_adds_protection(kind, angle):
    image, face = _plate(kind, angle)
    with patch.object(eye_makeup, "_fine_frame_risk", return_value=0.):
        assert eye_makeup.eye_safety(image, face)["eye_geometry_ok"]
    safety = eye_makeup.eye_safety(image, face)
    assert not safety["eye_geometry_ok"] and safety["eye_frame_risk"] > .69
    assert safety["eye_visibility_left"] == safety["eye_visibility_right"] == 0.
    proposal = dict(eye_liner=55., eye_iris=39., brow_define=21., skin_even=35., lip_tint=66.)
    analysis._protect_gaze(proposal, safety)
    assert 0. < proposal.pop("brow_define") < 21.
    assert proposal == dict(eye_liner=0., eye_iris=0., skin_even=35., lip_tint=66.)


@pytest.mark.parametrize("kind", ("high", "sides"))
@pytest.mark.parametrize("missing", ("left", "right", "bridge"))
def test_no_fine_frame_veto_on_missing_structure(kind, missing):
    image, face = _plate(kind, omit=(missing,))
    assert eye_makeup.eye_safety(image, face)["eye_geometry_ok"]


def test_lashes_glints_and_uneven_cheek_lines_do_not_support_a_bridge():
    image, face = _eyes("eyelid")
    cv2.line(image, (135, 75), (192, 75), (.36, .33, .28), 2)
    for x, y in ((92, 116), (239, 165)):
        cv2.line(image, (x-34, y), (x+34, y), (.79, .66, .59), 2)
        cv2.circle(image, (x, 86), 2, (.97, .98, 1.), -1)
    assert eye_makeup.eye_safety(image, face)["eye_geometry_ok"]


def test_old_rimless_decision_and_insufficient_resolution_take_precedence():
    image, face = _plate("high")
    with patch.object(eye_makeup, "_rimless_risk", return_value=.75):
        with patch.object(eye_makeup, "_fine_frame_risk", side_effect=AssertionError):
            assert eye_makeup.eye_safety(image, face)["eye_frame_risk"] == .75
    assert eye_makeup._fine_frame_risk(np.ones((210, 332), np.float32), 31.) == 0.


@pytest.mark.parametrize("frequency", (.35, .4, .49, .53, .58, .685, .8))
def test_repeated_horizontal_texture_is_not_a_frame(frequency):
    rows = np.arange(210, dtype=np.float32)[:, None, None]
    image, face = _eyes("bridge")
    image[:] += .045 * np.cos(rows * frequency)
    assert eye_makeup.eye_safety(image, face)["eye_geometry_ok"]


def _lenses(factor, left=True, right=True, h=55):
    rgb, face = _eyes("bridge")
    rgb[:] = (.61, .52, .47)
    for x, on in zip((93, 239), (left, right)):
        if on:
            cv2.ellipse(rgb, (x, 77), (62, h), 0., 0., 360., (.23, .18, .15), -1)
    return cv2.GaussianBlur(rgb * factor, (0, 0), 6.), face


@pytest.mark.parametrize("factor", (.25, .62, 1., 1.37))
def test_broad_lenses_without_resolved_edges(factor):
    rgb, face = _lenses(factor)
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    assert eye_makeup._dark_lens_risk(y, 85.) > .7
    assert eye_makeup._dark_lens_risk(y, 26.) == 0.
    assert not eye_makeup.eye_safety(rgb, face)["eye_geometry_ok"]


@pytest.mark.parametrize("case", [dict(left=False), dict(right=False), dict(h=13), dict(h=124)])
def test_no_bilateral_lens_from_lids_or_one_shadow(case):
    rgb, _ = _lenses(.42, **case)
    assert eye_makeup._dark_lens_risk(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 85.) == 0.
