"""Check actual restoration on known structure, including donor boundaries."""

import cv2
import numpy as np
import pytest

from qingying.hair import apply_hair_cleanup
from qingying.stray_restore import estimate, paint


def _path():
    y, x = np.mgrid[:180, :224].astype(np.float32)
    curve = 112+.26*(y-90)+38*np.sin(4.6*y/180)
    stroke = dict(points=np.column_stack([curve[18:-18:3, 0]/223, y[18:-18:3, 0]/179]).tolist(),
                  radius=4/224, strength=1.)
    line = np.exp(-.5*((x-curve)/1.18)**2)*(y > 18)*(y < 159)
    return y, x, line, {'hair_cleanup': [stroke]}


@pytest.mark.parametrize("angle", [0., np.pi/2, -.93, .35])
@pytest.mark.parametrize("color", [0., 1.])
def test_repeated_structure_keeps_its_phase_across_a_strand(angle, color):
    y, x, line, state = _path()
    phase = (np.cos(angle)*x+np.sin(angle)*y)*.5
    value = .26+.47*(x+y)/404+.11*np.cos(phase)
    clean = value[..., None].astype(np.float32)*np.float32([1., .95, .82])
    damaged = clean+(color-clean)*(.52*line[..., None])
    repaired = apply_hair_cleanup(damaged, state)
    core = line > .4
    before = abs(damaged-clean)[core].mean()
    assert abs(repaired-clean)[core].mean() < min(.038, .25*before)
    np.testing.assert_array_equal(damaged[:, :36], repaired[:, :36])


def test_material_boundary_crosses_without_smoothing_the_edge():
    y, x, line, state = _path()
    step = (y-x*.16 > 75.6).astype(np.float32)
    clean = (.2+step[..., None]*np.float32([.46, .28, .35]))
    damaged = clean*(1.-.75*line[..., None])
    repaired = apply_hair_cleanup(damaged, state)
    assert np.mean(abs(repaired-clean)[line > .4]) < .005
    edge = abs(cv2.Sobel(repaired[..., 0], cv2.CV_32F, 0, 1))
    assert np.percentile(edge[(line > .4) & (abs(y-x*.16-75.6) < 1)], 90) > 1.4


def test_unapproved_pixels_cannot_explain_a_texture_or_fill_a_gap():
    y, x = np.mgrid[:98, :114].astype(np.float32)
    image = np.stack([.45+.12*np.cos(.55*y), .35+x/300, .35+y/240], axis=2)
    mask = abs(x-55) <= 3
    known = (abs(x-55) <= 10) & ~mask & (y >= 12)
    alternate = image.copy()
    alternate[~known] = np.float32([1., 0., 1.])
    a, usable = estimate(image, mask, known, 3., 7)
    b, other = estimate(alternate, mask, known, 3., 7)
    assert usable.mean() > .75
    assert not usable[y[mask] < 6].any()
    np.testing.assert_array_equal(usable, other)
    np.testing.assert_array_equal(a[usable], b[other])


@pytest.mark.parametrize("sign", [-1., 1.])
def test_sharpened_filament_does_not_leave_dotted_rails(sign):
    y, x = np.mgrid[:80, :54]
    image = np.full((*y.shape, 3), .5, np.float32)
    image[:, 27] -= sign*.41
    image[::2, 25] += sign*.17
    image[1::2, 29] += sign*.17
    # Equally strong opposite colour, too far from the filament to be
    # its halo. An unrelated high-contrast line is also inside the stroke.
    image[:, 23] += sign*.20
    image[30:44, 26] += sign*.32
    ink = (abs(x-27) <= 4).astype(np.float32)
    empty = np.zeros_like(ink)
    dark, bright = (ink, empty) if sign > 0 else (empty, ink)
    u, v, delta = paint(image, np.ones_like(x, bool), dark, bright, 4., 100.)
    out = image.copy()
    out[v, u] += delta
    assert np.max(abs(out[6:-6, [25, 27, 29]]-.5)) < .002
    np.testing.assert_array_equal(out[:, 23], image[:, 23])
    np.testing.assert_array_equal(out[30:44, 26], image[30:44, 26])
    np.testing.assert_array_equal(out[ink == 0], image[ink == 0])
