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
