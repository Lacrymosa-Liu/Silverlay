"""Local pattern protection in the full compact spot repair pass."""
import cv2
import numpy as np
import pytest

from qingying import portrait_precision, recipe


def _patch(size):
    # A small cluster on an otherwise clear cheek. Its total area alone
    # cannot trigger the old full-face density guard.
    p = np.full((478, 2), .5, np.float32)
    p[[234, 454], 0] = [.08, .92]
    lab = np.full((size, size, 3), (62., 12., 17.), np.float32)
    radius = round(.005 * size)
    step = round(.022 * size)
    cy = size // 2
    for i in range(-3, 4):
        for j in range(-3, 4):
            cv2.circle(lab, (cy + i*step, cy + j*step), radius, (56., 13., 17.), -1)
    cv2.circle(lab, (cy, cy), radius, (47., 26., 17.), -1)
    cv2.circle(lab, (cy // 2, cy), radius, (56., 13., 17.), -1)
    return cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), {"landmarks": p.tolist()}, cy, step


def _repair(source, face, guard, version=3, skin=None):
    params = recipe.validate_params(dict(skin_blemish=64., skin_dark_spots=43., skin_red_spots=62.,
                                         freckle_guard=guard, skin_algorithm_version=version))
    if skin is None:
        skin = np.ones(source.shape[:2], np.float32)
    matte = np.zeros_like(skin)
    result = portrait_precision.repair_spots(source, skin, face, params, tone=skin, matte=matte)
    return result, matte


@pytest.mark.parametrize("size", [320, 640])
def test_dense_patch_spared_without_using_it_as_a_donor(size):
    rgb, face, c, d = _patch(size)
    old = rgb.copy()
    raw, mid, high = [_repair(rgb, face, g) for g in (0., 50., 100.)]
    strengths = [m[c, c+d] for _, m in (raw, mid, high)]
    assert strengths[0] > strengths[1] > strengths[2]
    assert strengths[2] < strengths[0] * .4
    for out, matte in (mid, high):
        # The conspicuous centre and the isolated peer are both repaired.
        assert matte[c, c] > .25
        assert matte[c, c // 2] > .2
        np.testing.assert_allclose(out[c, [c, c // 2]], raw[0][c, [c, c // 2]], atol=1e-6)
        assert np.max(matte - raw[1]) <= 1e-6
    np.testing.assert_array_equal(rgb, old)


def test_guard_does_not_fill_an_erased_patch_or_change_a_v2_recipe(monkeypatch):
    rgb, face, c, d = _patch(320)
    skin = np.ones(rgb.shape[:2], np.float32)
    skin[:, :c] = 0.
    out, matte = _repair(rgb, face, 96., skin=skin)
    np.testing.assert_array_equal(out[:, :c], rgb[:, :c])
    assert not np.any(matte[:, :c])
    legacy = _repair(rgb, face, 96., version=2)
    off = _repair(rgb, face, 0.)
    monkeypatch.setattr(portrait_precision, "_repeated_marks", lambda *_: False)
    for (out, matte), reference in ((legacy, _repair(rgb, face, 96., version=2)),
                                    (off, _repair(rgb, face, 0.))):
        np.testing.assert_array_equal(out, reference[0])
        np.testing.assert_array_equal(matte, reference[1])
