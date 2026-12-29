"""Visibility constraints on the photographed face and its final local delta."""
from __future__ import annotations

from hashlib import sha256

import numpy as np
import pytest

from qingying import analysis, engine, face_partition, hand_masks, portrait, segmentation, skin_guard
from tests.test_studio_portrait import _face, _photo


@pytest.fixture
def scene(monkeypatch, request):
    doc, face = _photo(420), _face()
    doc.source_hash = sha256(request.node.name.encode()).hexdigest()
    stack = np.zeros((420, 420, 6), np.uint8)
    stack[..., 3] = 232
    hands = np.zeros(stack.shape[:2], np.float32)
    monkeypatch.setattr(segmentation, "_semantic", lambda *_: (stack, None))
    monkeypatch.setattr(hand_masks, "probability", lambda *_: hands)
    monkeypatch.setattr(hand_masks, "detect", lambda *_: [])
    return doc, face, stack, hands


@pytest.mark.parametrize("cls", [0, 1, 2, 4, 5, "hand"])
def test_face_support_rejects_confident_material_at_native_and_proxy_sizes(scene, cls):
    doc, face, stack, hands = scene
    cover = np.s_[140:280, 110:185]
    if cls == "hand":
        hands[cover] = .88
    else:
        stack[cover] = 0
        stack[..., cls][cover] = 209
    support = face_partition.source_support(doc, face)
    raw = portrait.make_skin_mask(stack.shape[:2], face, precise=True)
    assert raw[cover].max() > .9
    assert np.all(support.select(raw)[cover] == 0)
    for factor in (.5, 1., 2.):
        size = round(420*factor)
        src = np.full((size, size, 3), .47, np.float32)
        dst = np.full_like(src, .63)
        out = face_partition.restrict_features(src, dst, support, lambda: None)
        assert np.all(out[round(210*factor), round(150*factor)] == .47)
        assert np.all(out[round(210*factor), round(240*factor)] == .63)
        assert np.all(src == .47)


def test_uncertainty_is_a_feather_and_unknown_map_is_neutral(scene):
    doc, face, stack, _ = scene
    stack[:] = 0
    stack[:200, :, 1] = np.linspace(40, 178, 420).astype(np.uint8)
    allow = face_partition.source_support(doc, face).visible
    assert np.all(allow[201:] == 1.)
    assert 0 < allow[100, 200] < 1
    assert np.all(np.diff(allow[100]) <= 0) and np.max(-np.diff(allow[100])) < .02


def test_disconnected_skin_cannot_extend_colour_but_two_seeds_can(scene):
    _, face, stack, _ = scene
    _, oval = face_partition._outline(stack.shape[:2], face)
    skin = np.zeros_like(oval, np.float32)
    skin[180:230, 64:178] = 1.
    skin[180:230, 271:370] = 1.
    skin[180:230, 2:53] = 1.
    kept = face_partition.connected_skin(skin, oval, 240.)
    assert kept[196, 70] == kept[196, 356] == 1.
    assert not np.any(kept[:, :60])


def test_shared_oval_is_unclaimed_even_inside_the_primary_mesh(scene):
    doc, _, stack, _ = scene
    a, b = _face(x=.39, width=.46, count=2), _face(x=.66, width=.42, count=2)
    support = face_partition.source_support(doc, a, [a, b, b])
    _, adjacent = face_partition._outline(stack.shape[:2], b)
    common = (support.oval > 0) & (adjacent > 0)
    assert common.sum() > 200 and support.neighbours == 1
    assert not np.any(support.visible[common])
    assert support.visible[208, 122] == 1.


def test_covered_lip_and_sclera_are_unchanged_through_the_renderer(scene):
    doc, face, stack, _ = scene
    y, x = np.ogrid[:420, :420]
    blocked = ((x < 207) & (y < 210)) | (y >= 245)
    stack[blocked] = (0, 221, 0, 0, 0, 0)
    original = engine.render(doc, {})
    settings = dict(skin_algorithm_version=3, skin_guard=97., skin_texture=38.,
                    lip_tint=82., lip_color="rose", skin_smooth=70., eye_brighten=76.,
                    brow_define=85., eye_liner=76., cheek_lines=47., face_fill=50.)
    out = engine.render(doc, settings, portrait_state={"face": face})
    np.testing.assert_array_equal(out[blocked], original[blocked])
    assert np.max(np.abs(out[~blocked]-original[~blocked])) > .025


def test_covered_material_never_drives_the_face_light_meter_or_neutral_reference(scene, monkeypatch):
    from qingying import beauty_marks
    doc, face, stack, _ = scene
    monkeypatch.setattr(beauty_marks, "detect", lambda *_: [])
    doc.rgb[174:] = .95
    stack[174:] = (0, 0, 0, 0, 0, 230)
    state = {"face": face, "people": []}
    raw = analysis._measure(doc, doc, state, False)
    measured = analysis._measure(doc, doc, state, True)
    assert raw[0]["skin"] > .89 and measured[0]["skin"] < .65
    assert raw[1:] == measured[1:]
    assert analysis._measure(doc, doc, state, True)[0] == measured[0]


def test_manual_skin_selection_bypasses_automatic_partition(scene, monkeypatch):
    from qingying import recipe
    doc, face, stack, _ = scene
    stack[:] = (0, 0, 235, 0, 0, 0)
    raw = portrait.make_skin_mask(stack.shape[:2], face, precise=True)
    params = recipe.validate_params(dict(skin_algorithm_version=3, skin_guard=97.))
    monkeypatch.setattr(skin_guard, "_guard_maps", lambda *_: (np.zeros_like(raw),)*3)
    auto, _ = skin_guard.protected_masks(doc, params, face, raw)
    manual, _ = skin_guard.protected_masks(doc, params, face, raw, protect_hair=False)
    assert auto.max() == 0 and manual.max() > .85
