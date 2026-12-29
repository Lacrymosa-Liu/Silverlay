"""Specular links can cross real flyaways without semantic accessory pixels."""
import cv2
import numpy as np
import pytest

from qingying import engine, stray_skin
from tests.test_stray_skin import _scene


@pytest.mark.parametrize('material', [stray_skin._BODY, stray_skin._CLOTH])
@pytest.mark.parametrize('case', ['links', 'backlight', 'saturated', 'shadow', 'dots', 'off'])
def test_only_clustered_neutral_peaks_over_a_substantial_shadow_block_the_brush(material, case):
    y, x = np.indices((183, 241), np.float32)
    tone = np.full_like(x, .56)
    edge = x-120.-.45*(y-95.)
    if case not in ('backlight', 'dots'):
        tone[abs(edge) <= 5.] = .22
    elif case == 'backlight':
        tone[abs(abs(edge)-2.) < .48] = .41
    if case == 'links':
        tone[(abs(edge) < 1.7) & ((y % 10) < 6)] = .92
    elif case == 'dots':
        tone[94, 120] = 1.
    elif case == 'backlight':
        tone[abs(edge) < .87] = .99
    rgb = np.repeat(tone[..., None], 3, axis=-1)
    if case == 'saturated':
        rgb[abs(edge) < 1.7] = [1., .92, .13]
    elif case == 'off':
        rgb[12:15, 214:228] = [1., .92, .89]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)*255.
    labels = np.full(x.shape, material, np.uint8)
    labels[:, :15] = 0
    pts = np.column_stack((np.arange(55, 190, dtype=np.float32), np.full(135, 95., np.float32)))
    p = stray_skin._Path(pts, np.ones(len(pts), np.float32), 2.5, 1, material)
    original = labels.copy()
    stray_skin._shield_glints(rgb, gray, labels, (p,), 500.)
    if case == 'links':
        assert not labels[95, 120] and not p.strength[65]
        assert p.strength[0] == p.strength[-1] == 1.
        assert np.count_nonzero((p.strength > 0.) & (p.strength < 1.)) >= 8
        np.testing.assert_array_equal(labels[abs(edge) > 26], original[abs(edge) > 26])
    else:
        np.testing.assert_array_equal(labels, original)
        np.testing.assert_array_equal(p.strength, 1.)


@pytest.mark.parametrize('side', [-1., 1.])
def test_automatic_skin_repair_preserves_link_and_distant_strand(monkeypatch, side):
    _, face, image, clean, core, stack = _scene(monkeypatch, 'shoulder', amplitude=46.)
    y, x = np.indices(core.shape, np.float32)
    distance = y-677.+side*.18*(x-307.)
    chain = (abs(distance) < 4.) & (stack[..., 2] > 0)
    image[chain] = [.25, .19, .13]
    image[chain & (abs(distance) < 1.1) & (x % 7 < 5)] = [.99, .97, .92]
    doc = engine.Document('', engine.srgb_to_linear(image))
    out = engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})
    np.testing.assert_allclose(out[chain], image[chain], atol=2e-5)
    for far in (core & (distance < -18.), core & (distance > 18.)):
        assert np.mean(abs(out[far]-clean[far])) < .35*np.mean(abs(image[far]-clean[far]))


@pytest.mark.parametrize('case', ['bridges', 'outside', 'flat', 'dots', 'pair', 'colour', 'dull',
                                  'coloured-fabric'])
def test_dark_garment_requires_separated_highlights_and_a_metallic_bridge(case):
    y, x = np.indices((136, 218), np.float32)
    rgb = np.full(x.shape+(3,), .09, np.float32)
    edge = x-100.-.25*(y-68.)
    chain = abs(edge) < 1.7
    if case != 'dots':
        rgb[chain] = [.49, .38, .25]
    hits = (y % 16 < 4)
    if case == 'pair':
        hits &= (y >= 48) & (y < 70)
    if case == 'flat':
        hits[:] = True
    colour = {'colour': [.97, .18, .97], 'dull': [.56, .49, .45]}
    rgb[chain & hits] = colour.get(case, [.98, .84, .66])
    labels = np.full(x.shape, stray_skin._CLOTH, np.uint8)
    if case == 'outside':
        labels[hits & chain] = 0
    original = labels.copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)*255.
    q = np.column_stack((np.arange(40, 161), np.full(121, 68))).astype(np.float32)
    p = stray_skin._Path(q, np.ones(len(q), np.float32), 2.5, -1, stray_skin._CLOTH)
    stable = None
    if case == 'coloured-fabric':
        stable = np.uint8(abs(y-68.) <= 4.)
        p = stray_skin._Path(q, p.strength, 2.5, -1, stray_skin._CLOTH,
                            fabric=np.ones(len(q), np.float32))
    stray_skin._shield_glints(rgb, gray, labels, (p,), 600., stable)
    if case in ('bridges', 'outside', 'coloured-fabric'):
        assert not labels[68, 100] and not p.strength[60]
        assert p.strength[40] == p.strength[80] == 1.
        np.testing.assert_array_equal(labels[abs(edge) > 12], original[abs(edge) > 12])
    else:
        np.testing.assert_array_equal(labels, original)
        np.testing.assert_array_equal(p.strength, 1.)
