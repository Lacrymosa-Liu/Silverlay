"""Fine tips on a shoulder outside the ordinary face-local work area."""
import cv2
import numpy as np
import pytest

from qingying import engine, hand_masks, segmentation, stray_shoulder, stray_skin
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
