"""Independent checks for the face-local exterior flyaway control."""
from concurrent.futures import ThreadPoolExecutor
import threading

import cv2
import numpy as np
import pytest
from qingying import engine, segmentation, stray_auto
from qingying.portrait import _OVAL


def face():
    points = np.full((478, 2), (.50, .55), np.float32)
    t = np.arange(len(_OVAL))*2.*np.pi/len(_OVAL)
    points[_OVAL] = np.column_stack((.50+.175*np.sin(t), .55-.19*np.cos(t)))
    points[[33, 133, 263, 362], 0] = [.39, .46, .61, .54]
    points[[33, 133, 263, 362], 1] = .495
    return {'landmarks': points.tolist(), 'bbox': [.325, .36, .35, .38]}


def scene(bright=False, kind='arc', access=False, shoulder=False, sigma=1.18, contrast=.125):
    w = h = 640
    y, x = np.indices((h, w), np.float32)
    base = .13 if bright else .82
    z = np.full((h, w), base, np.float32)
    core = ((x-320)**2/151**2+(y-272)**2/161**2 < 1)
    if shoulder:
        core |= ((x > 414) & (x < 470) & (y > 233) & (y < 555))
    person = (x-320)**2/115**2+(y-352)**2/122**2 < 1
    z[core], z[person] = .1, .55
    stack = np.zeros((h, w, 6), np.uint8)
    stack[..., 0] = 255
    stack[core] = [0,255,0,0,0,0]
    stack[person] = [0,0,0,255,0,0]
    if access:
        stack[:, 474:562] = [0,0,0,0,0,255]
    if shoulder:
        start, end = 419, 554
    else:
        start, end = 214, 349
    axis = 479.
    if kind != 'line':
        axis += np.sin((y-start)*(np.pi/(end-start)))*33.
    offset = x-axis
    location = (y >= start) & (y <= end)
    delta = np.exp(-.5*(offset/sigma)**2)
    if kind == 'edge':
        delta = (offset > 0).astype(np.float32)
    if kind == 'none':
        delta[:] = 0
    z += (1. if bright else -1.)*contrast*delta*location
    mask = (abs(offset) < .8) & (y > start+9) & (y < end-9)
    rgb = np.repeat(z[...,None], 3, axis=2)
    doc = engine.Document('', engine.srgb_to_linear(rgb))
    return doc, rgb, mask, stack


@pytest.fixture(autouse=True)
def reset():
    stray_auto.close()
    yield
    stray_auto.close()


def _setup(monkeypatch, **kw):
    doc, src, mask, stack = scene(**kw)
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    return doc, src, mask, stack


@pytest.mark.parametrize('options', [
    {}, {'bright': True}, {'shoulder': True}, {'sigma': 2.4, 'contrast': .06},
    {'sigma': .60, 'contrast': .50},
])
def test_curve_both_polarities_clarity_and_foot_of_ponytail(monkeypatch, options):
    doc, src, mask, stack = _setup(monkeypatch, **options)
    old = src.copy()
    assert stray_auto.inspect(doc, face())['status'] == 'ok'
    assert stray_auto.apply(doc, src, face(), 0) is src
    result = stray_auto.apply(doc, src, face(), 100)
    half = stray_auto.apply(doc, src, face(), 50)
    bg = .13 if options.get('bright') else .82
    before = np.mean(abs(src[mask]-bg))
    assert np.mean(abs(result[mask]-bg)) < .23*before
    assert result.dtype == np.float32 and result is not src
    np.testing.assert_array_equal(result[stack[..., 0] == 0], src[stack[..., 0] == 0])
    np.testing.assert_allclose(half, (src+result)*.5, atol=1e-7)
    np.testing.assert_array_equal(src, old)


@pytest.mark.parametrize('options', [
    {'kind': 'none'}, {'kind': 'line'}, {'kind': 'edge'}, {'access': True},
    {'sigma': 7, 'contrast': .45},
])
def test_preserve_background_structure_ornament_and_thick_bundle(monkeypatch, options):
    doc, src, _, _ = _setup(monkeypatch, **options)
    assert stray_auto.inspect(doc, face())['status'] != 'ok'
    assert stray_auto.apply(doc, src, face(), 100) is src


def test_requires_selected_face_connected_hair_and_trusted_neighbours(monkeypatch):
    doc, src, _, stack = _setup(monkeypatch)
    for broken in (None, {}, {'landmarks': [[.5, .5]]*478}, {'landmarks': [[1., float('nan')]]*478}):
        assert stray_auto.inspect(doc, broken)['status'] == 'no_face'
        assert stray_auto.apply(doc, src, broken, 100) is src
    for others in ([{}], [{'bbox': [.70, .29, .24, .36]}]):
        assert stray_auto.apply(doc, src, face(), 100, others) is src
    stack[:] = [255, 0, 0, 0, 0, 0]
    stack[546:580, 500:544] = [0, 255, 0, 0, 0, 0]
    assert stray_auto.inspect(doc, face())['status'] == 'no_hair'
    assert stray_auto.apply(doc, src, face(), 100) is src


def test_alpha_protects_writes_and_donors(monkeypatch):
    doc, src, mask, _ = _setup(monkeypatch)
    doc.alpha = np.ones(mask.shape, np.float32)
    doc.alpha[257:302, 470:550] = .45
    original = doc.alpha.copy()
    alternate = src.copy()
    alternate[doc.alpha < 1.] = [1., 0., .1]
    a = stray_auto.apply(doc, src, face(), 100)
    b = stray_auto.apply(doc, alternate, face(), 100)
    assert abs(a-src).max() > .05
    np.testing.assert_array_equal(a[doc.alpha < 1.], src[doc.alpha < 1.])
    np.testing.assert_array_equal(a[doc.alpha == 1.], b[doc.alpha == 1.])
    np.testing.assert_array_equal(doc.alpha, original)


def test_reuses_source_only_not_previous_grade_or_neighbourhood(monkeypatch):
    doc, src, _, stack = _setup(monkeypatch)
    doc.source_hash = 'a'*64
    calls = []
    monkeypatch.setattr(segmentation, '_semantic', lambda d: (stack, calls.append(d.path)))
    assert stray_auto.inspect(doc, face())['status'] == 'ok'
    after = stray_auto.apply(doc, src, face(), 100)
    grade = src*.65+np.float32([.1, .09, .06])
    graded = stray_auto.apply(doc, grade, face(), 100)
    np.testing.assert_allclose(graded, after*.65+np.float32([.1, .09, .06]), atol=3e-7)
    assert len(calls) == 1
    blocker = [{'bbox': [.70, .29, .24, .36]}]
    assert stray_auto.apply(doc, src, face(), 100, blocker) is src
    assert len(calls) == 2
    assert stray_auto.inspect(doc, face())['status'] == 'ok'


def test_cancellation_on_miss_and_hit_never_modifies_source(monkeypatch):
    doc, src, _, _ = _setup(monkeypatch)
    doc.source_hash = 'b'*64
    old = src.copy()
    ticks = []

    def cancel():
        ticks.append(None)
        if len(ticks) == 5:
            raise engine.RenderCancelled('stale')

    with pytest.raises(engine.RenderCancelled):
        stray_auto.apply(doc, src, face(), 100, [], cancel)
    assert not stray_auto._pending and not stray_auto._cache
    assert stray_auto.inspect(doc, face())['status'] == 'ok'
    ticks.clear()
    with pytest.raises(engine.RenderCancelled):
        stray_auto.apply(doc, src, face(), 100, [], cancel)
    np.testing.assert_array_equal(src, old)


def test_transient_segmentation_failure_can_retry(monkeypatch):
    doc, src, _, stack = _setup(monkeypatch)
    doc.source_hash = 'c'*64

    def unavailable(_):
        raise RuntimeError('missing model')

    monkeypatch.setattr(segmentation, '_semantic', unavailable)
    assert stray_auto.inspect(doc, face())['status'] == 'unavailable'
    assert stray_auto.apply(doc, src, face(), 100) is src
    assert not stray_auto._cache
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    assert stray_auto.inspect(doc, face())['status'] == 'ok'


def test_concurrent_inspection_does_not_duplicate_detection(monkeypatch):
    doc, src, _, stack = _setup(monkeypatch)
    doc.source_hash = 'd'*64
    ready, release = threading.Event(), threading.Event()
    calls = []

    def semantic(_):
        calls.append(None)
        ready.set()
        assert release.wait(4.)
        return stack, None

    monkeypatch.setattr(segmentation, '_semantic', semantic)
    with ThreadPoolExecutor(max_workers=2) as pool:
        inspector = pool.submit(stray_auto.inspect, doc, face())
        assert ready.wait(4.)
        worker = pool.submit(stray_auto.apply, doc, src, face(), 100)
        release.set()
        assert inspector.result(timeout=10.)['status'] == 'ok'
        assert worker.result(timeout=10.) is not src
    assert calls == [None] and not stray_auto._pending


def test_guide_projection_has_unique_writes_and_consistent_location(monkeypatch):
    doc, src, mask, _ = _setup(monkeypatch)
    doc.source_hash = 'e'*64
    plan = stray_auto._plan(doc, face(), (), lambda: None)
    for width, height in [(320, 320), (543, 544), (1023, 1023), (1600, 1600)]:
        rows = list(stray_auto._project(plan, width, height, lambda: None))
        active = np.concatenate(rows)
        assert len(np.unique(active['t'])) == len(active)
        for name in ('t', 'l', 'r'):
            assert np.all((active[name] >= 0) & (active[name] < width*height))
        where = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        hits = np.zeros((height, width), np.float32)
        hits.flat[active['t']] = active['w']
        assert np.mean(hits[where > 0]) > .73
    preview = engine.prepare_preview(doc, 320)
    small = engine.linear_to_srgb(preview.rgb)
    visible = stray_auto.apply(preview, small, face(), 100)
    assert abs(small-visible).max() > .08


def test_real_engine_binding_and_partial_restore(monkeypatch):
    doc, _, _, _ = _setup(monkeypatch)
    p = {'hair_stray_background': 100}
    state = {'face': face()}
    original = engine.render(doc, {})
    expected = stray_auto.apply(doc, original, face(), 100)
    changed = engine.render(doc, p, portrait_state=state)
    assert np.max(abs(changed-original)) > .08
    np.testing.assert_array_equal(changed, expected)
    state['hair_restore'] = [{'target': 'stray', 'points': [[512/639, 282/639]], 'radius': .043, 'strength': 1.}]
    recovered = engine.render(doc, p, portrait_state=state)
    np.testing.assert_array_equal(recovered[280:285, 510:514], original[280:285, 510:514])
    assert abs(recovered-original).max() > .08


def test_intersecting_tail_requires_same_orientation_and_polarity():
    # A seed at one end of a crossing can justify an already measured
    # continuation. Neither a perpendicular line nor another polarity can.
    trace = np.array([[x, 30., 0., 1., 15., .5, 1.] for x in range(22, 54)], np.float32)
    anchor = np.array([[x, 29.5, 0., 1., 15., .5, 1.] for x in range(60, 94)], np.float32)
    assert stray_auto._connected_tail(trace, anchor, 9.)
    assert not stray_auto._connected_tail(trace, anchor, 5.)
    anchor[:, 6] *= -1
    assert not stray_auto._connected_tail(trace, anchor, 9.)
    anchor[:, 6] = 1
    anchor[:, 2:4] = (1., 0.)
    assert not stray_auto._connected_tail(trace, anchor, 9.)


def test_hidden_opening_is_unsafe_without_an_open_flank(monkeypatch):
    doc, src, mask, _ = _setup(monkeypatch)
    baseline = stray_auto.apply(doc, src, face(), 100)
    y, x = np.indices(mask.shape, np.float32)
    axis = 479.+33.*np.sin((y-214)*(np.pi/135))
    enclosed = src.copy()
    enclosed[abs(x-axis) > 13] = .08
    doc.rgb = engine.srgb_to_linear(enclosed)
    quiet = stray_auto.apply(doc, enclosed, face(), 100)
    assert np.mean(abs(quiet[mask]-enclosed[mask])) < .4*np.mean(abs(baseline[mask]-src[mask]))


def test_multiface_needs_all_remembered_locations(monkeypatch):
    doc, src, _, _ = _setup(monkeypatch)
    selected = {**face(), 'face_count': 2}
    assert stray_auto.inspect(doc, selected)['status'] == 'overlap'
    assert stray_auto.apply(doc, src, selected, 100) is src
    distant = {'bbox': [.025, .12, .1, .15]}
    assert stray_auto.inspect(doc, selected, [distant])['status'] == 'ok'
    assert stray_auto.apply(doc, src, selected, 100, [distant]) is not src
