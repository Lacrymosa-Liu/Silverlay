"""Fine tips on a shoulder outside the ordinary face-local work area."""
import cv2
import numpy as np
import pytest

from qingying import engine, hand_masks, segmentation, stray_lines, stray_shoulder, stray_skin, stray_textile
from tests.test_hair_masks import _face


def _scene(monkeypatch, mode):
    face = _face(cx=.5, cy=.33, size=.28)
    face.update(face_count=1, bbox=[.36, .19, .28, .28])
    h, w = 1144, 1600
    y, x = np.indices((h, w), np.float32)
    stack = np.zeros((h, w, 6), np.uint8)
    stack[..., 0] = 255
    scalp = (x > 590) & (x < 1020) & (y < 268) & (y > 165)
    lock = (x > 131) & (x < 286) & (y >= 198) & (y < 760)
    cloth = (x >= 80) & (x < 395) & (y >= 760)
    stack[scalp | lock] = [0, 255, 0, 0, 0, 0]
    stack[cloth] = [0, 0, 0, 0, 255, 0]
    clean = np.full((h, w, 3), .41, np.float32)
    clean[scalp | lock] = [.66, .47, .30] if mode != 'dark' else [.13, .1, .07]
    clean[cloth] = [.125, .134, .18]
    t = y-762.

    def line(c, n, slope):
        across = x-c-slope*t-.0019*t**2
        return ((t >= 0.) & (t < n))*np.exp(-.5*(across/.98)**2)

    a = line(163., 67, .18)
    b = line(196., 62, -.76 if mode == 'cross' else .06)
    tip = line(185., 22, .1)
    delta = a+b+tip
    if mode == 'one':
        delta = a
    if mode == 'short':
        delta = a+tip
    if mode == 'stripe':
        delta = sum(line(i, 69, .18) for i in (152., 171., 190., 209., 228.))
    if mode == 'accessory':
        stack[:, 188:213] = [0, 0, 0, 0, 0, 255]
    if mode == 'barrier':
        stack[:, 188:191] = [0, 0, 0, 0, 0, 255]
    image = clean+delta[..., None]*.135
    doc = engine.Document('', engine.srgb_to_linear(image))
    if mode == 'alpha':
        doc.alpha = np.ones((h, w), np.float32)
        doc.alpha[756:, 189:214] = .5
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    hand = np.float32([[.08, .60], [.16, .60], [.16, .78], [.08, .78]])
    monkeypatch.setattr(hand_masks, 'detect', lambda _: [hand] if mode == 'hand' else [])
    return face, clean, (a, b, tip), image, doc


@pytest.mark.parametrize('mode', ['pair', 'cross', 'one', 'short', 'stripe', 'dark',
                                  'accessory', 'barrier', 'alpha', 'hand'])
def test_native_shoulder_render_needs_two_independent_roots(monkeypatch, mode):
    face, clean, lines, image, doc = _scene(monkeypatch, mode)
    out = engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})
    if mode not in ('pair', 'cross'):
        np.testing.assert_allclose(out, image, atol=2e-5)
        return
    for line in lines:
        core = line > .55
        assert np.mean(abs(out[core]-clean[core])) < .012
    # Include the round brush cap beyond the abrupt synthetic endpoints.
    far = cv2.dilate(np.maximum.reduce(lines), np.ones((11, 11), np.uint8)) < .55
    np.testing.assert_allclose(out[far], image[far], atol=2e-5)
    # A second projection at the preview size must use the same source.
    small = engine.prepare_preview(doc, 800)
    preview = engine.render(small, {})
    edited = engine.render(small, {'hair_stray_face': 65}, portrait_state={'face': face})
    assert np.max(abs(edited-preview)) > .025
    np.testing.assert_array_equal(edited[:, 125:], preview[:, 125:])


def test_neighbour_protection_applies_outside_the_main_view(monkeypatch):
    face, _, _, image, doc = _scene(monkeypatch, 'pair')
    other = _face(cx=.12, cy=.69, size=.16)
    face.update(face_count=2)
    np.testing.assert_array_equal(stray_skin.apply(doc, image, face, 100, [other]), image)
    np.testing.assert_array_equal(stray_skin.apply(doc, image, face, 100), image)


@pytest.mark.parametrize('case', ['pair', 'single', 'stripe', 'barrier', 'remote', 'wide',
                                  'dark', 'tint', 'dim', 'lace'])
def test_narrow_pair_requires_two_scales_matching_tint_and_clear_banks(case):
    y, x = np.indices((202, 244), np.float32)
    t = y-38.
    cloth = t >= -1.
    distance = np.maximum(0., t)/590.
    if case == 'remote':
        distance += .09
    if case == 'barrier':
        cloth[:, 108:112] = False
    if case == 'lace':
        cloth[70:110, 112:] = False

    def arm(center):
        d = x-center-.18*t+.0017*t*t
        sigma = 1.8 if case == 'wide' else .75
        return np.exp(-.5*(d/sigma)**2)*((t >= 0.) & (t < 105.))

    grain = np.random.default_rng(118).normal(0., 7., x.shape).astype(np.float32)
    rgb = np.float32([45., 53., 76.])+grain[..., None]
    first = arm(84.)
    if case == 'stripe':
        first = sum(arm(i) for i in (45., 84., 123., 162., 201.))
    colour = np.float32([78., 76., 66.])
    rgb += colour*first[..., None]
    if case not in ('single', 'stripe'):
        tints = {'tint': [99., 50., 36.], 'dim': [19., 19., 19.], 'dark': [-35., -31., -25.]}
        rgb += np.float32(tints.get(case, colour))*arm(129.)[..., None]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    paths = list(stray_shoulder.paired(rgb/255., gray, cloth, distance, 590.))
    if case != 'pair':
        assert not paths
        return
    assert len(paths) == 2
    for line, confirmed in paths:
        assert confirmed and len(line.points) > 96 and line.grain > 3.4
        assert .6 < line.sigma < 1. and line.contrast > 50.


@pytest.mark.parametrize('case', ['bright', 'neutral', 'faint', 'broad', 'short', 'tint', 'step'])
def test_only_persistent_garment_colour_on_both_sides_supplies_a_corridor(case):
    y, x = np.indices((127, 116), np.float32)
    colour = [50., 50., 50.] if case == 'neutral' else [42., 48., 77.]
    rgb = np.full(x.shape+(3,), colour, np.float32)
    if case == 'tint':
        rgb[x > 49.] = [71., 52., 27.]
    if case == 'step':
        rgb[x > 49.] += 61.
    rgb += np.exp(-.5*((x-49.)/.86)**2)[..., None]*(11. if case == 'faint' else 70.)
    q = np.column_stack((np.full(94, 49.), np.arange(14., 108.))).astype(np.float32)
    if case == 'short':
        q = q[:24]
    path = stray_skin._Path(q, np.ones(len(q), np.float32), 3.2 if case == 'broad' else 2.5,
                            -1., stray_skin._CLOTH)
    evidence = stray_shoulder.cloth_evidence(rgb/255., path)
    if case == 'bright':
        np.testing.assert_allclose(evidence, 1.)
    else:
        assert evidence is None


@pytest.mark.parametrize('case', ['open', 'interrupted', 'weak', 'wrong-material'])
def test_exposed_tip_needs_one_continuous_usable_run_after_all_guards(case):
    points = np.column_stack((np.arange(10, 100), np.full(90, 20))).astype(np.float32)
    material = np.full((40, 120), stray_skin._CLOTH, np.uint8)
    weight = np.ones(len(points), np.float32)
    if case == 'interrupted':
        weight[::20] = 0.
    if case == 'weak':
        weight[14:] = .16
    if case == 'wrong-material':
        material[:, ::14] = 0
    path = stray_skin._Path(points, weight, 2.5, -1., stray_skin._CLOTH)
    assert stray_skin._exposed_tip(path, material) == (case == 'open')


@pytest.mark.parametrize('angle', [0., .7, 1.6, 2.9])
@pytest.mark.parametrize('case', ['fold', 'open', 'barrier', 'tint', 'weak', 'brief', 'long'])
def test_opposite_tip_must_end_cleanly_without_using_the_fold_as_ink(angle, case):
    y, x = np.indices((211, 269), np.float32)
    c, s = np.float32([np.cos(angle), np.sin(angle)])
    along = (x-118)*c+(y-106)*s
    across = -(x-118)*s+(y-106)*c
    t = np.arange(-65., 1., dtype=np.float32)
    q = np.column_stack((118.+t*c, 106.+t*s))
    cloth = np.ones(x.shape, bool)
    if case == 'barrier':
        cloth[(along > 11.) & (along < 16.)] = False
    rgb = np.full(x.shape+(3,), [42., 46., 70.], np.float32)
    if case != 'open':
        rgb[(along > 1.) & (along < 15.) & (across > 1.)] += 57.
    end = {'long': 79., 'brief': 22.}.get(case, 47.)
    peak = np.exp(-.5*(across/.83)**2)*((along > -69.) & (along < end))
    rgb += np.float32([81., 78., 82.])*peak[..., None]
    if case == 'tint':
        rgb[along > 14., 2] -= peak[along > 14.]*63.
    if case == 'weak':
        rgb[along > 14.] -= peak[along > 14., None]*57.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    line = stray_textile.compact(gray, q, -1., paired=True)
    assert line is not None
    tip = stray_shoulder._far_tip(rgb/255., gray, cloth, line, np.ones(3))
    if case != 'fold':
        assert tip is None
        return
    assert tip is not None and len(tip.points) > 23
    i, j = np.rint(tip.points).astype(int).T
    assert along[j, i].min() > 17. and along[j, i].max() > 44.
    assert abs(across[j, i]).max() < 1.2


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('case', ['clear', 'step', 'brief', 'turn'])
def test_cut_near_a_grazing_fold_or_before_an_abrupt_turn(reverse, case):
    y, x = np.indices((123, 210), np.float32)
    t = np.arange(20., 180., dtype=np.float32)
    q = np.column_stack((t, np.full_like(t, 51.)))
    gray = 48.+70.*np.exp(-.5*((y-51.)/.78)**2)
    if case == 'turn':
        q[120:, 0] = 140.
        q[120:, 1] += np.arange(40)
    if case in ('step', 'brief'):
        gray[(x > 131.) & (x < (135. if case == 'brief' else 200.)) & (y > 52.)] += 49.
    if reverse:
        q = q[::-1]
    draw = stray_shoulder._before_fold(gray, x/595., q)
    if case in ('step', 'turn'):
        assert 114. <= draw[-1, 0] <= 135.
    else:
        assert len(draw) == len(q)
    assert draw[0, 0] == 20.


@pytest.mark.parametrize('angle', [0., .65, 1.23, 2.2])
def test_protect_a_chromatic_lock_without_rejecting_an_isolated_highlight(angle):
    y, x = np.indices((199, 213), np.float32)
    axis = (y-97.)*np.cos(angle)-(x-114.)*np.sin(angle)
    cloth = np.full((*x.shape, 3), .17, np.float32)
    cloth += (.15*np.exp(-.5*(axis/1.1)**2))[..., None]
    assert stray_shoulder.locks(cloth) is None
    cloth[abs(axis) < 4.] = [.26, .14, .085]
    clearance = stray_shoulder.locks(cloth)
    assert clearance is not None and clearance[97, 114] < 6.
    assert clearance[abs(axis) > 52.].min() > 12.


@pytest.mark.parametrize('case', ['valid', 'short', 'step', 'tinted', 'dim', 'wide',
                                  'remote', 'barrier', 'pure'])
def test_tip_extension_needs_an_unbroken_narrow_peak_in_a_mixed_band(case):
    y, x = np.indices((128, 138), np.float32)
    t = np.arange(46, 104, dtype=np.float32)
    q = np.column_stack((np.full_like(t, 61.), t))
    aperture = y >= (42 if case == 'short' else 25)
    delta = aperture*np.exp(-.5*((x-61.)/1.1)**2)
    level = np.full(x.shape+(3,), .153, np.float32)
    if case == 'step':
        level[(x > 61) & (y < 46)] += .13
    image = level+.11*delta[..., None]
    root = y < 46
    if case == 'tinted':
        image[root, 2] = level[root, 2]
    if case == 'dim':
        image[root] = level[root]+.01*delta[root, None]
    if case == 'wide':
        image[root] = level[root]+.11*np.exp(-.5*((x[root, None]-61.)/3.5)**2)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)*255.
    allowed = y >= 26
    solid = allowed if case == 'pure' else ~root
    distance = np.maximum(0., y-46)/795.
    if case == 'barrier':
        allowed[40] = False
    if case == 'remote':
        distance += .045
    for seed in (q, q[::-1]):
        line = stray_lines.Profile(seed, stray_lines.normals(seed, 2.4), -1., 27., 1.,
                                   14., 1., 1., 1., 0., np.ones(len(t), bool))
        full = stray_shoulder.extend(line, image, gray, solid, distance, allowed, 795.)
        if case == 'valid':
            assert full is not None and 26 <= full.points[-1, 1] < 30
            assert len(full.points) == len(full.reliable) == len(full.normal)
            np.testing.assert_allclose(full.points[:, 0], 61., atol=.05)
        else:
            assert full is None
