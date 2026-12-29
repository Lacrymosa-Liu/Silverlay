"""A short dark pair can be meaningful even without a long body anchor."""
import numpy as np
import pytest

from qingying import engine, stray_lines, stray_skin, stray_tangle
from tests.test_stray_skin import _scene


@pytest.mark.parametrize('case', ['pair', 'lone', 'opposite', 'barrier', 'parallel',
                                   'tint', 'remote', 'wide', 'alpha'])
def test_unanchored_arms_need_independent_support_and_a_skin_corridor(monkeypatch, case):
    _, face, _, clean, _, stack = _scene(monkeypatch)
    y, x = np.indices(clean.shape[:2], np.float32)
    t = y-572.
    base = 338. if case == 'remote' else 278.
    slope = 0. if case == 'parallel' else .27
    a = x-base-.001*t*t
    b = x-base-10.-slope*t
    if case == 'parallel':
        a = x-base
    r = 2.6 if case == 'wide' else .79
    first = ((t >= 0) & (t < 73))*np.exp(-.5*(a/r)**2)
    second = ((t >= 3) & (t < 49))*np.exp(-.5*(b/r)**2)
    if case == 'lone':
        second *= 0
    elif case == 'opposite':
        second *= -1
    elif case == 'barrier':
        stack[x == 285] = [0, 0, 0, 0, 0, 255]
    shade = np.float32([.04, .15, .19] if case == 'tint' else [.14]*3)
    image = clean-.12*first[..., None]-shade*second[..., None]
    doc = engine.Document('', engine.srgb_to_linear(image))
    if case == 'alpha':
        doc.alpha = np.float32(x > 289)
    out = stray_skin.apply(doc, image, face, 100)
    if case != 'pair':
        # An arm hidden by alpha cannot support its opaque neighbour.
        np.testing.assert_array_equal(out, image)
        return
    assert np.abs(out[first > .78]-clean[first > .78]).mean() < .03
    assert np.abs(out[second > .78]-clean[second > .78]).mean() < .035
    outside = (abs(a) > 5) & (abs(b) > 5)
    np.testing.assert_array_equal(out[outside], image[outside])


@pytest.mark.parametrize('case', ['gap', 'barrier', 'one-end', 'weak', 'too-long', 'clear'])
def test_pair_can_span_only_a_short_supported_shadow(case):
    t = np.arange(44, 144, dtype=np.float32)
    q = np.column_stack((np.full_like(t, 45.), t))
    reliable = np.ones(len(t), bool)
    body = np.ones((180, 100), bool)
    if case != 'clear':
        body[77:105, 42:51] = False
    if case == 'one-end':
        body[:100] = False
    if case == 'too-long':
        body[64:122] = False
    shadow = ~body
    if case == 'barrier':
        shadow[91, 47] = False
    if case == 'weak':
        reliable[40:59] = False
    line = stray_lines.Profile(q, stray_lines.normals(q, 3.), 1., 19., 1.58,
                               5.2, .9, .7, 2., 0., reliable)
    result = stray_tangle.bridge(line, body, shadow, 380., 5.)
    if case == 'gap':
        np.testing.assert_array_equal(t[result], np.arange(77, 105))
    else:
        assert result is None


@pytest.mark.parametrize('case', ['mole', 'fold', 'strand', 'bright'])
def test_a_compact_mark_has_relief_on_every_axis_and_only_tapers_its_neighbour(case):
    y, x = np.indices((220, 209), np.float32)
    t = np.arange(38, 177, dtype=np.float32)
    q = np.column_stack((t, np.full_like(t, 106.)))
    r = 3.8 if case == 'fold' else 1.
    gray = 178.-38.*np.exp(-.5*((y-106.)/r)**2)
    if case in ('mole', 'bright'):
        gray += (94 if case == 'bright' else -94)*np.exp(-.5*((y-109.)**2+(x-86.)**2)/16)
    p = stray_skin._Path(q, np.ones(len(q), np.float32), 2.1, 1., stray_skin._BODY)
    material = np.full(gray.shape, stray_skin._BODY, np.uint8)
    before = material.copy()
    out = stray_skin._additional([(p, None)], (), material, gray, 560.)
    assert len(out) == 1 and out[0] is p
    if case == 'mole':
        assert np.all(p.strength[abs(t-86.) < 5] == 0)
        assert np.any((p.strength > 0) & (p.strength < 1))
    else:
        np.testing.assert_array_equal(p.strength, 1.)
    np.testing.assert_array_equal(p.strength[abs(t-86.) > 20], 1.)
    np.testing.assert_array_equal(material, before)


@pytest.mark.parametrize('length,rate', [(.35, .078), (.53, .10)])
@pytest.mark.parametrize('flip', [False, True])
def test_an_interior_span_can_locate_a_hook_but_cannot_authorize_it_alone(length, rate, flip):
    t = np.linspace(0., 1., 185, dtype=np.float32)
    angle = np.cumsum(.5*rate*(1.-np.tanh(13.*(t-length))))
    q = np.cumsum(np.column_stack((np.cos(angle), np.sin(angle))), axis=0)
    q = q-q.min(0)+20
    w, h = np.rint(q.max(0)+20).astype(int)
    y, x = np.indices((h, w), np.float32)
    distance = np.full_like(x, 100.)
    for u, v in q:
        distance = np.minimum(distance, (x-u)**2+(y-v)**2)
    gray = 170.-42.*np.exp(-.5*distance/.85**2)
    if flip:
        gray = np.ascontiguousarray(gray[::-1, ::-1])
    rgb = np.repeat(gray[..., None], 3, axis=2)/255.
    body = np.ones_like(gray, bool)
    ordinary = list(stray_lines.measured_traces(gray, body, 20.))
    assert not any(len(p) > 115 and sign == 1. for p, sign, _ in ordinary)
    curves = stray_lines.measured_traces(gray, body, 20., bends=True)
    hook = max((p for p, sign, _ in curves if sign == 1.), key=len)
    assert len(hook) > 125
    assert stray_tangle._measure(rgb, gray, hook, .3, .6, .1) is not None
    assert not list(stray_tangle.pairs(rgb, gray, body, ~body, .3+x/500.,
                                       .6+y/500., np.full_like(x, .1), 500.))


def test_abrupt_junction_is_not_a_smooth_return():
    angle = np.linspace(0., 3., 76, dtype=np.float32)
    assert stray_tangle._hook(np.column_stack((np.sin(angle), np.cos(angle))))
    angle[21:38] += 1.1
    assert not stray_tangle._hook(np.column_stack((np.sin(angle), np.cos(angle))))


@pytest.mark.parametrize('case', ['x', 'flip', 'low', 'missing', 'edge', 't', 'block',
                                   'width', 'weak', 'remote', 'parallel'])
def test_four_arms_must_continue_past_a_low_contrast_intersection(case):
    t = np.arange(-35, 36, dtype=np.float32)
    a = np.column_stack((70+t, 75+.5*t))
    b = np.column_stack((70-.5*t, 75+t))
    if case == 'parallel':
        b = np.column_stack((70+t, 75+.64*t))
    if case == 'edge':
        b[:, 1] += 93
    if case == 't':
        b = b[32:]
    if case == 'flip':
        b = b[::-1]
    body = np.ones((217, 160), bool)
    if case == 'block':
        body[75, 70] = False

    def arm(q, first):
        reliable = np.ones(len(q), bool)
        if case == 'missing' and first:
            reliable[:34] = False
        peak = 3. if case == 'low' and first else 8.
        sigma = .75 if case == 'width' and first else 1.65
        profile = stray_lines.Profile(q, stray_lines.normals(q, 3.), 1., peak, sigma,
                                      3. if case == 'weak' else 3.85, .9, 1., .7, 0., reliable)
        return stray_tangle._Run(profile, .22 if case == 'remote' else .11, .6, False, True)

    u, v = arm(a, True), arm(b, False)
    for left, right in ((u, v), (v, u)):
        assert bool(stray_tangle._crossing(left, right, 450., body)) == (case in ('x', 'flip'))


@pytest.mark.parametrize('case', ['x', 't', 'fold', 'parallel', 'one', 'veto'])
def test_weak_pair_detection_with_grain_and_an_oblique_gradient(case):
    y, x = np.indices((230, 240), np.float32)
    u, v = x-120., y-106.
    a, b = .64*u+.768*v, .64*v-.768*u
    first = (abs(a) < 53)*np.exp(-.5*(b/1.25)**2)
    second = (abs(b) < 44)*np.exp(-.5*(a/1.25)**2)
    if case == 't':
        second[b < 3] = 0
    if case == 'one':
        second[:] = 0.
    if case == 'fold':
        second = (abs(b) < 46)*np.exp(-.5*(a/4.)**2)
    if case == 'parallel':
        second = (abs(a) < 53)*np.exp(-.5*((b+16.)/1.25)**2)
    noise = np.random.default_rng(5).normal(scale=.35, size=u.shape).astype(np.float32)
    gray = 154.+u*.018+v*.005-6.5*(first+second)+noise
    rgb = np.repeat(gray[..., None], 3, axis=2)/255.
    body = np.ones_like(x, bool)
    if case == 'veto':
        body[np.hypot(u, v) < 10] = False
    paths = list(stray_tangle.pairs(rgb, gray, body, np.zeros_like(body), u/465.-.63,
                                    v/465.+1.01, np.full_like(x, .11), 465.))
    if case == 'x':
        assert len(paths) == 2 and all(p.contrast < 7. for p in paths)
        assert min(len(p.points) for p in paths) > 70
    else:
        assert not paths


@pytest.mark.parametrize('case', ['arm', 'lone', 'barrier', 'tiny', 'parallel',
                                   'wide', 'tinted', 'remote', 'bright', 'jewel'])
def test_direct_arm_needs_two_scale_support_and_cannot_cut_a_link(case):
    y, x = np.indices((229, 277), np.float32)
    body = np.ones_like(y, bool)
    t = np.arange(61., 187., dtype=np.float32)
    q = np.column_stack((np.full_like(t, 128.), t))
    r = np.column_stack((88.+.14*(t-120.), t))

    def profile(p):
        return stray_lines.Profile(p, stray_lines.normals(p, 2.35), 1., 24., .95,
                                   6., .9, 1., 2., 0., np.ones(len(p), bool))

    seeds = [profile(q), profile(r)]
    a, b = x-132., y-130.
    if case == 'remote':
        a -= 13.
    if case == 'barrier':
        body[:, 130] = False
    if case == 'lone':
        seeds = seeds[:1]
    slope = .995 if case == 'parallel' else .6
    co = np.sqrt(1.-slope*slope)
    along, off = a*co-b*slope, a*slope+b*co
    first = (abs(y-125) < 63)*np.exp(-.5*((x-128.)/.95)**2)
    second = (abs(y-125) < 63)*np.exp(-.5*((x-88.-.14*(y-120.))/.95)**2)
    length = 10 if case == 'tiny' else 48
    sigma = 2. if case == 'wide' else .95
    short = ((along >= 0) & (along < length))*np.exp(-.5*(off/sigma)**2)
    if case == 'bright':
        short = -short
    channels = np.float32([1.1, .75, .1] if case == 'tinted' else [1., 1., 1.])
    rgb = np.float32([180., 142., 114.])-24*(first+second)[..., None]
    rgb -= np.float32(22.*short[..., None]*channels)
    if case == 'jewel':
        metal = abs(x-162) < 17
        rgb[metal & (abs(y-84) < 5)] = 52.
        rgb[metal & (abs(y-84) < 2) & (np.mod(x, 6) < 4)] = 248.
    gray = rgb @ np.float32([.299, .587, .114])
    arms = list(stray_tangle.branches(rgb/255., gray, body, seeds, 460.))
    if case == 'arm':
        assert len(arms) == 1
        arm = arms[0]
        assert len(arm.points) == len(arm.reliable) == len(arm.normal) > 36
        ix, iy = np.rint(arm.points).astype(int).T
        assert np.median(abs(off[iy, ix])) < .65
    else:
        assert not arms
