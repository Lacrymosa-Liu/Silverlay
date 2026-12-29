"""Person-side flyaway repair through the source analysis and render pipeline."""

import cv2
import numpy as np
import pytest

from qingying import engine, hair_masks, hand_masks, segmentation, stray_skin
from tests.test_hair_masks import _face


def _scene(monkeypatch, part='forehead', sign=1, sigma=1., amplitude=28., halo=False):
    face = _face(cx=.5, cy=.35, size=.4)
    face.update(face_count=1, bbox=[.30, .15, .40, .40])
    h, w = 960, 760
    y, x = np.mgrid[:h, :w].astype(np.float32)
    stack = np.zeros((h, w, 6), np.uint8)
    stack[..., 0] = 255
    head = ((x-380)/193)**2+((y-268)/227)**2 < 1.
    skin = (((x-380)/153)**2+((y-309)/211)**2 < 1.) | (
        (y >= 87) & (y < 235) & (abs(x-380) < 94))
    neck = (y >= 495) & (y <= 770) & (abs(x-380) < 145)
    stack[head | ((x > 177) & (x < 235) & (y > 280) & (y < 664))] = [0, 255, 0, 0, 0, 0]
    stack[skin] = [0, 0, 0, 255, 0, 0]
    stack[neck] = [0, 0, 255, 0, 0, 0]
    stack[(y >= 630) & (x < 235) & (x > 55)] = [0, 0, 0, 0, 255, 0]
    background = .54 + .02*x/w + .04*y/h
    clean = background[..., None]*np.float32([1., .85, .78])
    clean[stack[..., 1] > 0] = [.14, .08, .06]
    clean[stack[..., 4] > 0] = [.23, .24, .27]
    if part == 'forehead':
        along, off = y-101., x-390.-12.*np.sin((y-101.)/30.)
        length = 107.
    elif part == 'cheek':
        along, off = x-246., y-351.-.6*(x-246.)-5.*np.sin((x-246.)/18.)
        length = 71.
    elif part == 'neck':
        along, off = x-249., y-559.-.45*(x-249.)-7.*np.sin((x-249.)/41.)
        length = 147.
    elif part == 'shoulder':
        along, off = y-613., x-268.-43.*np.sin((y-613.)/56.)
        length = 134.
    elif part == 'cloth':
        along, off = y-639., x-206.+.66*(y-639.)-9.*np.sin((y-639.)/28.)
        length = 130.
    elif part == 'brow':
        along, off = x-253., y-217.-.09*(x-253.)
        length = 92.
    else:
        along, off = x-291., y-151.-.035*(x-291.)
        length = 156.
    active = (along >= 0) & (along < length)
    opacity = np.exp(-.5*(off/sigma)**2)
    if halo:
        opacity -= .23*np.exp(-.5*((abs(off)-2.1)/.52)**2)
    image = clean - (active*opacity*sign*amplitude/255.)[..., None]
    core = (abs(off) < .8) & (along > 10.) & (along < length-10.)
    doc = engine.Document('', engine.srgb_to_linear(image))
    monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    monkeypatch.setattr(hand_masks, 'detect', lambda _: [])
    return doc, face, image, clean, core, stack


@pytest.mark.parametrize('sign', [-1., 1.])
@pytest.mark.parametrize('crossing', [True, False])
@pytest.mark.parametrize('flip', [True, False])
def test_cheek_filament_continuing_into_an_eye_stays_whole(monkeypatch, sign, crossing, flip):
    _, face, _, clean, core, stack = _scene(monkeypatch, 'cheek')
    y, x = np.indices(core.shape, np.float32)
    if flip:
        x = x.shape[1]-1-x
        clean = clean[:, ::-1].copy()
        stack = stack[:, ::-1].copy()
        monkeypatch.setattr(segmentation, '_semantic', lambda _: (stack, None))
    t = y-276.
    off = x-265.-.0009*t**2-.074*t
    alpha = np.exp(-.5*(off/.95)**2)*((y >= (224 if crossing else 312)) & (y < 382))
    image = clean-(sign*.113*alpha)[..., None]
    doc = engine.Document('', engine.srgb_to_linear(image))
    out = engine.render(doc, {'hair_stray_face': 100}, portrait_state={'face': face})
    if crossing:
        np.testing.assert_allclose(out, image, atol=2e-5)
    else:
        trace = (alpha > .55) & (y > 320) & (y < 374)
        assert np.mean(abs(out[trace]-clean[trace])) < .006
        np.testing.assert_allclose(out[y < 307], image[y < 307], atol=2e-5)


@pytest.mark.parametrize('case', [
    {'part': 'forehead'}, {'part': 'forehead', 'sign': -1},
    {'part': 'cheek'}, {'part': 'neck'}, {'part': 'shoulder'},
    {'part': 'cloth'}, {'part': 'cloth', 'sign': -1},
])
def test_on_subject_materials(monkeypatch, case):
    doc, face, image, clean, core, stack = _scene(monkeypatch, **case)
    before = image.copy()
    out = stray_skin.apply(doc, image, face, 100)
    assert np.mean(abs(out[core]-clean[core])) < .3*np.mean(abs(image[core]-clean[core]))
    assert out.dtype == np.float32
    np.testing.assert_array_equal(image, before)
    np.testing.assert_array_equal(out[stack[..., 1] > 0], image[stack[..., 1] > 0])
    protected, status = hair_masks.face_protect_mask(core.shape, face)
    assert status == 'ok'
    np.testing.assert_array_equal(out[protected > 0], image[protected > 0])


@pytest.mark.parametrize('case', [
    {'part': 'brow'}, {'part': 'crease'}, {'part': 'forehead', 'sigma': 6.},
    {'part': 'forehead', 'amplitude': 0.},
])
def test_skip_features_wrinkles_and_broad_locks(monkeypatch, case):
    doc, face, image, *_ = _scene(monkeypatch, **case)
    assert stray_skin.inspect(doc, face)['status'] == 'skip'
    assert stray_skin.apply(doc, image, face, 100) is image


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('spacing', [6., 11., 14.])
def test_preserve_fringe_including_outermost_highlights(monkeypatch, sign, spacing):
    # A low-resolution class map can report reliable skin under wispy bangs.
    # The adjacent ridges are visible in the source even if absent in the map.
    _, face, _, clean, _, _ = _scene(monkeypatch)
    y, x = np.indices(clean.shape[:2], np.float32)
    off = x-389.-11.*np.sin((y-99.)/29.)
    image = clean.copy()
    for i in range(-5, 6):
        distance = off-i*spacing-(y-139.)*.009*i
        strand = (y > 104+i) & (y < 204+i*2)
        impact = (.12+.03*np.cos(i*2))*np.exp(-.5*(distance/.92)**2)
        image -= sign*(strand*impact)[..., None]
    doc = engine.Document('', engine.srgb_to_linear(image))
    result = stray_skin.apply(doc, image, face, 100)
    np.testing.assert_array_equal(result, image)


def test_symmetric_repair_of_bright_peak_and_dark_sharpening_rim(monkeypatch):
    doc, face, image, clean, core, _ = _scene(monkeypatch, sign=-1, sigma=.58,
                                               amplitude=68., halo=True)
    out = stray_skin.apply(doc, image, face, 100)
    rim = (image[..., 0] < clean[..., 0]-.028) & (cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    assert rim.sum() > 40
    assert abs(out[core]-clean[core]).mean() < .02
    assert abs(out[rim]-clean[rim]).mean() < .012


def test_neck_shadow_requires_a_verified_continuation(monkeypatch):
    doc, face, image, clean, core, stack = _scene(monkeypatch, part='neck')
    strip = np.s_[520:677, 310:322]
    stack[strip] = [0, 56, 170, 9, 10, 7]
    gap = np.zeros_like(core)
    gap[strip] = core[strip]
    out = stray_skin.apply(doc, image, face, 100)
    assert abs(out[gap]-clean[gap]).mean() < .025
    # A genuine occluder must break the bridge, regardless of the evidence.
    stack[strip] = [0, 12, 20, 4, 5, 214]
    other = stray_skin.apply(doc, image, face, 100)
    np.testing.assert_array_equal(other[strip], image[strip])


def test_only_connected_garment_tips_are_eligible(monkeypatch):
    doc, face, image, _, _, stack = _scene(monkeypatch, part='cloth')
    stack[260:631, 170:237] = [255, 0, 0, 0, 0, 0]
    assert stray_skin.apply(doc, image, face, 100) is image


@pytest.mark.parametrize("part", ["forehead", "neck"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_short_neighbour_needs_an_independent_matched_anchor(monkeypatch, part, sign):
    _, face, primary, clean, core, stack = _scene(monkeypatch, part, sign)
    y, x = np.indices(core.shape, np.float32)
    if part == "forehead":
        t = y-101.
        across = x-390.-12.*np.sin(t/30.)
    else:
        t = x-249.
        across = y-559.-.45*t-7.*np.sin(t/41.)
    short = (t >= 9.) & (t < 33.)

    def hair(offset):
        return short*np.exp(-.5*((across-offset)/.79)**2)

    near, remote = hair(11.), hair(56.)
    small = (near > .58) & (t > 14.) & (t < 27.)
    assert small.sum() > 10

    def render(image):
        doc = engine.Document('', engine.srgb_to_linear(image))
        return stray_skin.apply(doc, image, face, 100)

    image = primary-sign*.06*(near+remote)[..., None]
    repaired = render(image)
    assert abs(repaired[small]-clean[small]).mean() < .007
    np.testing.assert_array_equal(repaired[remote > .6], image[remote > .6])
    alone = clean-sign*.06*near[..., None]
    np.testing.assert_array_equal(render(alone), alone)
    opposite = primary+sign*.06*near[..., None]
    np.testing.assert_array_equal(render(opposite)[small], opposite[small])
    stack[(across > 6.) & (across < 8.)] = [0, 0, 0, 0, 0, 255]
    guarded = render(image)
    np.testing.assert_array_equal(guarded[small], image[small])
    assert abs(guarded[core]-image[core]).mean() > .03


def test_strength_projection_and_cancellation(monkeypatch):
    doc, face, image, _, _, _ = _scene(monkeypatch)
    doc.source_hash = 'a'*64
    assert stray_skin.apply(doc, image, face, 0) is image
    full = stray_skin.apply(doc, image, face, 100)
    half = stray_skin.apply(doc, image, face, 50)
    np.testing.assert_allclose(half, image+(full-image)*.5, atol=1e-7)
    state = {'face': face, 'people': []}
    actual = engine.render(doc, {'hair_stray_face': 100}, portrait_state=state)
    np.testing.assert_allclose(actual, full, atol=2e-5)
    preview = engine.prepare_preview(doc, 480)
    small = engine.render(preview, {'hair_stray_face': 100}, portrait_state=state)
    baseline = engine.render(preview, {})
    # The renderer downsamples the ungraded image in linear light.
    ideal = engine.linear_to_srgb(cv2.resize(engine.srgb_to_linear(full), small.shape[1::-1],
                                             interpolation=cv2.INTER_AREA))
    use = abs(ideal-baseline).max(axis=2) > .03
    assert use.sum() > 40 and abs(ideal-small)[use].mean() < .01

    def cancel():
        raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        stray_skin.apply(doc, image, face, 70, checkpoint=cancel)
    for strength in [-.1, 101., float('nan'), True]:
        with pytest.raises(ValueError):
            stray_skin.apply(doc, image, face, strength)


def test_cache_cannot_bypass_neighbours_or_opacity(monkeypatch):
    doc, face, image, _, core, _ = _scene(monkeypatch)
    doc.source_hash = 'b'*64
    assert stray_skin.inspect(doc, face)['status'] == 'ok'
    for broken in [None, {}, {**face, 'face_count': 2}, {**face, 'face_count': 0},
                   {**face, 'face_count': True}, {'landmarks': 'bad'}]:
        assert stray_skin.apply(doc, image, broken, 80) is image
    for others in [[{}], [face]]:
        assert stray_skin.apply(doc, image, face, 100, others) is image
    doc.alpha = np.ones(image.shape[:2], np.float32)
    doc.alpha[core] = .6
    guarded = stray_skin.apply(doc, image, face, 100)
    np.testing.assert_array_equal(guarded[core], image[core])


def test_hands_and_missing_hair_veto_the_edit(monkeypatch):
    doc, face, image, _, _, stack = _scene(monkeypatch)
    hand = [[.45, .088], [.56, .088], [.56, .24], [.45, .24]]
    monkeypatch.setattr(hand_masks, 'detect', lambda _: [hand])
    assert stray_skin.apply(doc, image, face, 100) is image
    monkeypatch.setattr(hand_masks, 'detect', lambda _: [])
    stack[stack[..., 1] > 0] = [255, 0, 0, 0, 0, 0]
    assert stray_skin.apply(doc, image, face, 100) is image


def test_unavailable_segmentation_can_retry(monkeypatch):
    doc, face, image, _, _, _ = _scene(monkeypatch)
    doc.source_hash = 'd'*64

    def unavailable(_):
        raise RuntimeError('model unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(segmentation, '_semantic', unavailable)
        assert stray_skin.apply(doc, image, face, 100) is image
    assert stray_skin.inspect(doc, face)['status'] == 'ok'
