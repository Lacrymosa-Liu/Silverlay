"""Evidence for recovered arcs stays local to the original edit domain."""
from dataclasses import replace

import numpy as np
import pytest
from qingying import stray_auto, stray_detail, stray_lines, stray_skin, stray_tips


@pytest.mark.parametrize("sign", [-1., 1.])
def test_taper_requires_a_lock_and_an_unbroken_ridge(sign):
    y, x = np.indices((220, 330), np.float32)
    center = 110.+.0025*(x-135.)**2
    level = 230. if sign > 0 else 25.
    s = np.arange(60, 211)
    q = np.column_stack((s, center[0, s])).astype(np.float32)
    peak = 30.-.16*(x-60.)
    gray = level-sign*peak*np.exp(-.5*((y-center)/1.1)**2)
    background = np.full(x.shape, 240, np.uint8)
    distance = np.maximum(0., x-40.)
    def measure():
        return stray_tips.tapered(gray, distance, background, 500., q, sign)

    assert measure() is None
    gray[:, :52] = level-sign*140.
    line = measure()
    assert line is not None and line.sign == sign
    assert line.points[:, 0].min() >= 60.
    gray[:, 129:144] = level
    assert measure() is None


def test_two_open_ends_and_a_distinct_crossing_are_required():
    axis = np.arange(50, 251, dtype=np.float32)
    bend = 150.+.002*(axis-150.)**2
    def arc(x, y):
        q = np.column_stack((x, y))
        return stray_lines.Profile(q, stray_lines.normals(q, 4.), 1., 24., 1.,
                                   8., .5, .4, 1., 0., np.ones(len(q), bool))

    main, crossing = arc(axis, bend), arc(bend, axis)
    domain = np.ones((300, 300), bool)
    distance = np.full(domain.shape, 39., np.float32)
    background = np.full(domain.shape, 130, np.uint8)
    background[:, :95] = background[:, 205:] = 242
    background[:95] = 242
    def groups(other):
        return list(stray_auto._crossing_groups([main, other], domain, distance, background, 420.))

    assert len(groups(crossing)) == 1
    assert not groups(replace(crossing, sign=-1.))
    assert not groups(arc(axis, bend+7.))
    domain[150, 150] = False
    assert not groups(crossing)
    domain[150, 150] = True
    background[:, 205:] = 130
    assert not groups(crossing)


def test_oblique_cheek_crossing_keeps_eyes_fringe_and_parallel_lines():
    material = np.ones((250, 250), np.uint8)
    axis = np.arange(80, 201, dtype=np.float32)
    q = np.column_stack((axis, axis*.7+10.))
    seed = np.column_stack((np.full_like(axis, 160.), axis))
    line = stray_lines.Profile(q, stray_lines.normals(q, 4.), 1., 13., .86,
                               3.7, 1., 1., 1., 0., np.ones(len(q), bool))
    window = stray_detail.Window(None, material, np.zeros(2), np.ones(2), 720.,
                                 1, 1., seed, stray_lines.normals(seed, 4.), True)
    y, _ = np.indices(material.shape, np.float32)
    masks = material, np.full_like(y, .33), y/720., None
    eyes = np.float32([[[25., 2.], [28., 2.]]])
    check = stray_skin._cheek_crossing
    assert check(window, line, masks, 720., eyes)
    assert not check(window, line, masks, 720., None)
    assert not check(window, line, masks, 720., eyes+50.)
    assert not check(window, replace(line, sign=-1.), masks, 720., eyes)
    assert not check(replace(window, normals=line.normal), line, masks, 720., eyes)
    material[122, 160] = stray_skin._TEMPLE
    assert not check(window, line, masks, 720., eyes)
