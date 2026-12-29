"""Short, rooted strands need independent evidence on a garment."""
import cv2
import numpy as np
import pytest

from qingying import engine, stray_lines, stray_textile
from tests.test_stray_skin import _scene


@pytest.mark.parametrize('sign', [1., -1.])
@pytest.mark.parametrize('mode', ['rooted', 'detached', 'trim', 'thread', 'accessory', 'alpha'])
def test_render_short_rooted_tip_only(monkeypatch, sign, mode):
    _, face, _, clean, _, stack = _scene(monkeypatch, 'cloth')
    y, x = np.indices(clean.shape[:2], np.float32)
    t = y-(664 if mode == 'detached' else 632)
    across = x-203.
    if mode != 'trim':
        across -= .012*(t-7.)**2
    delta = ((t >= 0.) & (t < 23.))*np.exp(-.5*(across/.86)**2)
    core = (t > 6) & (t < 18) & (delta > .6)
    color = [1., .05, 1.] if mode == 'thread' else [1., 1., 1.]
    image = clean-sign*.09*delta[..., None]*np.float32(color)
    doc = engine.Document('', engine.srgb_to_linear(image))
    if mode == 'accessory':
        stack[640:645, 185:220] = [0, 0, 0, 0, 0, 255]
    if mode == 'alpha':
        doc.alpha = np.ones(core.shape, np.float32)
        doc.alpha[641:644] = .8
    out = engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})
    if mode == 'rooted':
        assert np.mean(abs(out[core]-clean[core])) < .004
        np.testing.assert_allclose(out[abs(across) > 5.], image[abs(across) > 5.], atol=2e-5)
    else:
        np.testing.assert_allclose(out, image, atol=2e-5)


@pytest.mark.parametrize('sign', [1., -1.])
def test_two_close_filaments_differ_from_a_repeating_weave(sign):
    y, x = np.indices((130, 100), np.float32)
    axis = 41.+.003*(y-60.)**2
    track = np.column_stack((axis[21:106, 0], y[21:106, 0]))

    def scene(positions):
        deviation = sum((1.6 if d else 1.)*np.exp(-.5*((x-axis-d)/.93)**2)
                        for d in positions)
        return 128.-sign*16.*deviation

    pair = scene([0., 6.])
    assert stray_lines.profile(pair, track, sign) is None
    profile = stray_textile.compact(pair, track, sign)
    assert profile is not None and .7 < profile.sigma < 1.25
    assert profile.reliable.mean() > .9
    assert stray_textile.compact(scene([-12., -6., 0., 6., 12.]), track, sign) is None
    wide = cv2.GaussianBlur(pair, (15, 15), 2.6)
    assert stray_textile.compact(wide, track, sign) is None


@pytest.mark.parametrize('sign', [1., -1.])
@pytest.mark.parametrize('slope,blur', [(.35, 9.), (.56, 3.5), (.74, 6.)])
def test_render_crossing_recovers_the_different_underlying_tones(monkeypatch, sign, slope, blur):
    _, face, _, clean, _, stack = _scene(monkeypatch, 'cloth')
    y, x = np.indices(clean.shape[:2], np.float32)
    t = y-632.
    axis = x-208.+slope*t-.002*t*t
    active = (t >= 0.) & (t <= 54.)
    stripe = np.exp(-.5*((t-26.-.1*(x-201.))/blur)**2)
    fabric = stack[..., 4] > 0
    noise = np.random.default_rng(221).normal(0., .003, axis.shape).astype(np.float32)
    field = (.81-.47*stripe if sign > 0 else .19+.47*stripe)+noise
    clean[fabric] = field[fabric, None]
    impact = active*.12*np.exp(-.5*(axis/.8)**2)
    image = clean-sign*impact[..., None]
    doc = engine.Document('', engine.srgb_to_linear(image))

    def render():
        return engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})

    core = (impact > .064) & (t > 4.) & (t < 50.)
    out = render()
    for part in (core & (stripe > .7), core & (stripe < .2)):
        assert part.any()
        assert np.mean(abs(out[part]-clean[part])) < .018
    far = active & (abs(axis) > 5.)
    np.testing.assert_allclose(out[far], image[far], atol=2e-5)
    monkeypatch.setattr(stray_textile, 'patterned', lambda *args: ())
    np.testing.assert_allclose(render()[core], image[core], atol=2e-5)


@pytest.mark.parametrize('sign', [1., -1.])
@pytest.mark.parametrize('veto', ['none', 'gap', 'step', 'one_side', 'different_polarity', 'shift'])
def test_join_requires_collinearity_a_crossed_stripe_and_full_permission(sign, veto):
    y, x = np.indices((150, 92), np.float32)
    level = 180. if sign > 0 else 75.
    if veto == 'step':
        shade = (y >= 74.)
    else:
        shade = np.exp(-.5*((y-74.)/6.)**2)
    if veto == 'one_side':
        shade *= x > 46.
    image = level-sign*80.*shade.astype(np.float32)
    domain = np.ones(x.shape, bool)
    if veto == 'gap':
        domain[73] = False

    def arm(start, xx, polarity):
        t = np.arange(26, dtype=np.float32)+start
        q = np.column_stack((np.full_like(t, xx), t))
        return stray_lines.Profile(q, stray_lines.normals(q, 3.), polarity, 20., 1.,
                                   8., 1., 1., 1., 0., np.ones(len(t), bool))

    first = arm(36., 46., sign)
    second = arm(87., 54. if veto == 'shift' else 46.,
                 -sign if veto == 'different_polarity' else sign)
    assert bool(stray_textile._pair(first, second, domain, image, 580.)) == (veto == 'none')


@pytest.mark.parametrize('sign', [-1., 1.])
@pytest.mark.parametrize('offsets,veto', [
    ((0.,), False),
    ((0., 27.), False),
    ((-19., 0., 47.), False),
    ((-33., 0., 29.), True),
    ((0., 22., 46.), True),
    ((-69., -35., 0.), True),
])
def test_parallel_fabric_requires_persistence_and_a_shared_spacing(sign, offsets, veto):
    y, x = np.indices((104, 241), np.float32)
    axis = 123.+.092*y+.0004*(y-42.)**2
    q = np.column_stack((axis[10:90, 0], y[10:90, 0]))
    field = 85.+np.random.default_rng(91).normal(0., .64, x.shape).astype(np.float32)
    for offset in offsets:
        field -= sign*9.*np.exp(-.5*((x-axis-offset)/1.35)**2)
    assert stray_textile.repeated(field, q, sign) is veto
    # An occasional glint on a distant thread is not a parallel stripe.
    field[40:] = 85.-sign*9.*np.exp(-.5*((x-axis)/1.35)**2)[40:]
    assert not stray_textile.repeated(field, q, sign)


@pytest.mark.parametrize('sign', [-1., 1.])
def test_repeated_suit_stripes_touching_hair_cannot_seed_an_extension(monkeypatch, sign):
    _, face, _, clean, _, _ = _scene(monkeypatch, 'cloth')
    y, x = np.indices(clean.shape[:2], np.float32)
    t = y-633.
    active = (t >= 0) & (t < 113)
    axis = 198.-.045*t-.00045*t*t

    def render(offsets):
        tracks = sum(np.exp(-.5*((x-axis-d)/1.13)**2) for d in offsets)
        image = clean-(sign*.069*active*tracks)[..., None]
        doc = engine.Document('', engine.srgb_to_linear(image))
        return image, engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})

    single, out = render([0.])
    assert np.max(abs(single-out)) > .04
    woven, out = render([-58., -30., 0., 28.])
    np.testing.assert_allclose(out, woven, atol=2e-5)


@pytest.mark.parametrize('case', ['alone', 'neighbour', 'darker', 'woven', 'brief', 'strong'])
def test_isolated_bright_tip_must_stand_out_on_light_fabric(case):
    y, x = np.indices((88, 171), np.float32)
    q = np.column_stack((np.arange(19, 154), np.full(135, 44.))).astype(np.float32)
    base = 106. if case == 'darker' else 193.
    gray = np.full_like(y, base)
    gray += (52. if case == 'strong' else 20.)*np.exp(-.5*((y-44.)/.92)**2)
    if case != 'alone':
        gray += 47.*np.exp(-.5*((y-36.-.8*np.sin(x/8.))/1.15)**2)
    if case not in ('alone', 'neighbour'):
        end = 28 if case == 'brief' else 116
        gray += (x < end)*42.*np.exp(-.5*((y-53.)/1.6)**2)
    rgb = np.repeat(gray[..., None], 3, axis=2)/255.
    assert (stray_textile.exposed(rgb, gray, q, -1) is None) == (case == 'woven')
    assert stray_textile.exposed(rgb, gray, q, 1) == slice(None)


@pytest.mark.parametrize('mode', ['smooth', 'cross', 'short', 'rib', 'edge', 'blue'])
def test_specular_weave_accepts_only_an_independent_crossing(mode):
    y, x = np.indices((342, 349), np.float32)
    q = np.column_stack((np.arange(80, 273), np.full(193, 168))).astype(np.float32)
    angle = x-.35*y-.0018*(y-173.)**2
    weave = np.exp(-.5*((angle % 16.-8.)/1.93)**2)
    noise = np.random.default_rng(192).normal(0., 1.8, x.shape).astype(np.float32)
    gray = 9.+noise+weave*(42.+15.*np.cos(.293*y))
    if mode == 'smooth':
        gray = 13.+noise
    if mode == 'edge':
        gray[:, 228:] += 46.
    if mode == 'rib':
        h = np.arange(65, 275, dtype=np.float32)
        q = np.column_stack((.35*h+.0018*(h-173.)**2+104., h))
    else:
        gray += np.exp(-.5*((y-168.)/.9)**2)*66.
    rgb = np.repeat(gray[:, :, None], 3, axis=2)/255.
    if mode == 'blue':
        rgb[:, :, 2] += .085
    if mode == 'short':
        q = q[45:86]
    assert bool(stray_textile._embellished(rgb, q)) == (mode not in ('smooth', 'blue'))
    part = stray_textile.exposed(rgb, gray, q, -1)
    if mode in ('short', 'rib'):
        assert part is None
    elif mode == 'edge':
        assert q[part][0, 0] == 80 and 217 < q[part][-1, 0] <= 228
    else:
        np.testing.assert_array_equal(q[part], q)
