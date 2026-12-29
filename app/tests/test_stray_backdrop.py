"""Structural continuation tests, including invisible parts of the ray."""
import numpy as np
import pytest

from qingying import engine, segmentation, stray_auto, stray_backdrop
from tests.test_stray_auto import face, scene


@pytest.mark.parametrize("sign", [-1, 1])
def test_interrupted_wire_at_frame_edge_is_not_cut_at_search_radius(monkeypatch, sign):
    doc, src, _, stack = scene(kind='none')
    y, x = np.indices(src.shape[:2], np.float32)
    bg = stack[..., 0] > 127
    t = x-471.
    axis = 262.-.28*t+1.55*np.sin(t/12.)
    amp = (.69+.31*np.cos(t/9.))*22.
    z = .63+np.random.default_rng(47).normal(0., .8, y.shape).astype(np.float32)/255.
    src[bg] = (z-sign*amp*np.exp(-.5*((y-axis)/1.1)**2)/255.)[bg, None]
    doc.rgb = engine.srgb_to_linear(src)
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    assert stray_auto.apply(doc, src, face(), 100) is src
    # Confirm this exercises the long-range veto, not the straight-line
    # cutoff or a failure to find the head.
    monkeypatch.setattr(stray_backdrop, 'continues', lambda *a: False)
    failed = stray_auto.apply(doc, src, face(), 100)
    assert np.count_nonzero(abs(failed-src).max(2) > 2/255.) > 400


@pytest.mark.parametrize("angle", [0, 29, 91, 132])
@pytest.mark.parametrize("sign", [-1, 1])
def test_partial_joint_requires_aligned_grid_away_from_the_subject(angle, sign):
    y, x = np.mgrid[-230:231, -230:231].astype(np.float32)
    a = np.deg2rad(angle)
    c, s = np.float32([np.cos(a), np.sin(a)])
    u, v = x*c+y*s, y*c-x*s
    t = np.arange(-16., 17., dtype=np.float32)
    q = np.column_stack((230+c*t, 230+s*t))
    joint = 170.-sign*14.*np.exp(-.5*(v/1.25)**2)*(abs(u) < 55.)
    grid = joint-14.*np.exp(-.5*(((u+12.) % 45.-22.)/1.15)**2)
    bg = np.full(y.shape, 250, np.uint8)
    far = np.full_like(x, 68.)

    def veto(gray, distance=far, backdrop=bg):
        return stray_backdrop.continues(gray, distance, backdrop, 205., q, sign, 14.)

    assert veto(grid)
    assert not veto(joint)
    assert not veto(grid, distance=far*.1)
    assert not veto(grid, backdrop=bg//2)


@pytest.mark.parametrize('sign', [-1, 1])
def test_taut_end_at_a_junction_requires_two_crossing_arms(sign):
    y, x = np.mgrid[-190:191, -190:191].astype(np.float32)
    t = np.arange(-110., 26., dtype=np.float32)
    q = np.column_stack((t+190., 190.+.14*np.maximum(0., t)))
    distance = 115.+x
    bg = np.full(x.shape, 245, np.uint8)
    # The supporting bar intersects at 120 degrees. The last 25 px
    # of the cable change direction, where a global line fit would fail.
    bar = sign*17.*np.exp(-.5*((x*.866+y*.5)/1.2)**2)
    cable = 155.-sign*18.*np.exp(-.5*(y-.14*np.maximum(0., x))**2)

    def veto(gray, points=q):
        return stray_backdrop._junction(gray, distance, bg, points, sign, 18.)

    assert veto(cable-bar)
    assert veto(cable-bar, q[::-1])
    assert not veto(cable-bar*(y > 0))
    curved = q.copy()
    curved[:, 1] += 7.*np.sin(t/18.)
    assert not veto(cable-bar, curved)
