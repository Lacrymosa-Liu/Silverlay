"""Integration invariants for shared source measurements and person-local edits."""
from copy import deepcopy

import cv2
import numpy as np
import pytest

from qingying import (analysis, batch, commercial, hair_colour, hair_part,
                      people, portrait, recipe, segmentation, stray_auto, stray_skin, vision)
from tests.test_studio_portrait import _face, _photo


def test_source_cache_is_shared_bounded_and_returned_by_value(monkeypatch):
    doc = _photo(120)
    doc.source_hash = "7" * 64
    stack = np.zeros((120, 120, 6), np.uint8)
    image = np.zeros((120, 120, 3), np.float32)
    for i in range(6):
        stack[:, i*20:(i+1)*20, i] = 240
        image[:, i*20:(i+1)*20] = (i+1) / 6
    image.flags.writeable = stack.flags.writeable = False
    calls = []
    monkeypatch.setattr(vision.model_runtime, "analysis_image", lambda *_: image)
    monkeypatch.setattr(segmentation, "_semantic", lambda d: (calls.append(1) or
                        (stack, cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))))
    vision.clear()
    a = vision.scene_stats(doc)
    for i, name in enumerate(vision.REGIONS):
        assert a[name + "_coverage"] == pytest.approx(1/6)
        assert a[name + "_median"] == pytest.approx((i+1)/6)
    assert a["skin_area"] == pytest.approx(1/3)
    assert a["fabric_median"] == a["clothing_median"] and a["white_fabric"] == 1
    assert a["bg_area"] == a["background_coverage"]
    a["hair_median"] = -3
    assert commercial.scene_stats(doc)["hair_median"] == pytest.approx(2/6)
    assert len(calls) == 1
    doc.metadata["preview_only"] = True
    vision.scene_stats(doc)
    assert len(calls) == 2
    for i in range(20):
        doc.source_hash = f"{i:064x}"
        vision.scene_stats(doc)
    assert len(vision._cache) <= 16
    vision.clear()
    doc.source_hash = ""
    vision.scene_stats(doc)
    vision.scene_stats(doc)
    assert len(calls) == 24 and not vision._cache


def test_owned_luminance_uses_only_high_confidence_pixels():
    image = np.ones((16, 16, 3), np.float32)
    image[:, :5] = .2
    image[:4, :5] = .4
    valid = np.indices((16, 16))[1] < 5
    _, _, _, luminance = hair_colour._estimate(image, valid, np.zeros((16, 16)))
    assert luminance == pytest.approx((.2, .4))


@pytest.fixture
def inspectors(monkeypatch):
    calls = []

    def colour(doc, face, others):
        calls.append((face, list(others)))
        light = face["bbox"][0] > .5
        return dict(status="ok", person_hair_median=.58 if light else .09,
                    person_hair_p90=.92 if light else .39)

    monkeypatch.setattr(hair_colour, "inspect", colour)
    monkeypatch.setattr(hair_part, "inspect", lambda *_: {"status": "skip"})
    monkeypatch.setattr(stray_skin, "inspect", lambda *_: {"status": "ok", "traces": 3})
    monkeypatch.setattr(stray_auto, "inspect", lambda *_: {"status": "skip"})
    monkeypatch.setattr(commercial, "scene_stats", lambda *_: {"hair_median": .1, "hair_p90": .96})
    return calls


HAIR_ONLY = dict(include_light=False, include_face=False, include_scene=False,
                 include_hair=True, include_detail=False, strength=92)


@pytest.mark.parametrize("intent", [*commercial.INTENTS, "studio", "portrait", "glow", "editorial"])
def test_hair_only_never_falls_back_to_global_or_changes_other_people(inspectors, intent):
    doc = _photo()
    faces = [_face(x=x, width=.24, count=2) for x in (.25, .75)]
    manual = dict(hair_smooth=23, hair_dye="tea", hair_dye_amount=25, hair_part_fill=41,
                  hair_volume_left=-20, skin_smooth=30)
    p, state, report = batch.auto_pair(doc, manual, {}, faces, intent=intent, **HAIR_ONLY)
    assert len(inspectors) == 1 and inspectors[0][1] == faces[1:]
    assert state["people"][0]["params"] == {} and state["people"][0]["face"] == faces[1]
    assert not set(recipe.HAIR_RANGES).intersection(report["patch"])
    assert set(report["patch"]) == {"hair_stray_face", "hair_silk", "hair_strand", "hair_lustre"}
    assert all(p[k] == v for k, v in manual.items())
    assert report["measurements"]["person_hair_p90"] == .39
    assert p["hair_silk"] > 55
    # The same ownership context must survive a recipe round trip.
    assert recipe.validate_portrait_state(state) == state


def test_group_remeasures_each_sitter_and_keeps_active_selection(inspectors):
    left, right = [_face(x=x, width=.24, count=2) for x in (.25, .75)]
    s = {"face": right, "strokes": []}
    before = deepcopy(s)
    p, state, r = batch.auto_pair(_photo(), {}, s, [left, right], all_people=True,
                                  intent="cover", **HAIR_ONLY)
    assert s == before and state["face"] == right
    assert len(inspectors) == 2
    assert r["measurements"]["person_hair_p90"] == .92
    assert r["other_people"][0]["measurements"]["person_hair_p90"] == .39
    rows = people.ordered_people(p, state)
    assert rows[0]["params"]["hair_lustre"] > rows[1]["params"]["hair_lustre"] > 0
    assert rows[0]["params"]["hair_silk"] > rows[1]["params"]["hair_silk"] > 0


def test_skip_ambiguous_absent_disabled_and_zero(inspectors):
    doc = _photo()
    face = _face(count=2)
    for state, opts in [({}, {}), ({"face": face}, {}), ({"face": _face()}, {"include_hair": False}),
                        ({"face": _face()}, {"strength": 0})]:
        r = analysis.analyze_document(doc, state, intent="cover", **(HAIR_ONLY | opts))
        assert not r["patch"]
    assert not inspectors
    assert not analysis.analyze_document(doc, {"face": _face()}, intent="balance", **HAIR_ONLY)["patch"]
    r = analysis.analyze_document(doc, {"face": face}, intent="cover", **HAIR_ONLY)
    assert r["measurements"]["hair_unassigned_people"] and r["warnings"]


def test_one_inspector_can_fail_without_disabling_the_others(inspectors, monkeypatch):
    def unavailable(*args):
        raise cv2.error("missing operator")
    monkeypatch.setattr(stray_skin, "inspect", unavailable)
    r = analysis.analyze_document(_photo(), {"face": _face()}, intent="cover", **HAIR_ONLY)
    assert r["patch"]["hair_silk"] and "hair_stray_face" not in r["patch"]
    assert r["measurements"]["hair_stray_face_failed"] and r["warnings"]


def test_face_region_needs_a_confident_core_and_two_independent_views(monkeypatch):
    stack = np.zeros((400, 400, 6), np.uint8)
    stack[30:90, 20:70, 3] = 149
    stack[110:180, 210:265, 3] = 230
    monkeypatch.setattr(segmentation, "_semantic", lambda *_: (stack, None))
    hints = vision.face_regions(None)
    assert hints == [(210/400, 110/400, 55/400, 70/400)]
    face = _face(x=.59, y=.36, width=.14)
    calls = []
    def locate(box):
        calls.append(box)
        return [face]
    faces = []
    portrait._recover_regions(faces, hints, 1000, 1000, locate, lambda *_: True)
    assert faces == [face] and len(set(calls)) == 2
    portrait._recover_regions(faces, hints, 1000, 1000, locate, lambda *_: True)
    assert len(calls) == 2

    for bad in (dict(face, _crop_edge=True), _face(x=.2, y=.2, width=.14)):
        found = []
        calls.clear()
        def mismatch(box):
            calls.append(box)
            return [face if len(calls) == 1 else bad]
        portrait._recover_regions(found, hints * 4, 1000, 1000, mismatch,
                                  lambda a, b: abs(a["bbox"][0] - b["bbox"][0]) < .1)
        assert not found and len(calls) <= 6


def test_hair_toggle_keeps_face_protection_and_scene_decisions(inspectors):
    doc = _photo(380)
    faces = [_face(x=x, width=.28, count=2) for x in (.25, .75)]
    opts = dict(intent="cover", include_scene=False, include_face=True, include_light=True,
                shape=0, strength=92, look="per_photo")
    _, off, a = batch.auto_pair(doc, {}, None, faces, include_hair=False, **opts)
    _, on, b = batch.auto_pair(doc, {}, None, faces, include_hair=True, **opts)
    assert off == on and on["people"][0]["params"] == {}
    assert a["patch"] == {k: v for k, v in b["patch"].items() if not k.startswith("hair_")}


def test_adaptive_preset_does_not_copy_unavailable_repairs(inspectors):
    from qingying import sync
    preset = sync.make_preset("Cover", {"hair_part_fill": 86, "hair_silk": 100,
                              "hair_dye": "maple", "hair_dye_amount": 35},
                              ["skin", "hair_cleanup", "hair_colour"],
                              strategy={"intent": "cover", "include_hair": True})
    p, _, _ = sync.apply_preset({"hair_part_fill": 9}, None, preset, [_face()], doc=_photo())
    assert p["hair_part_fill"] == 9
    assert 0 < p["hair_silk"] < 100
    assert p["hair_dye"] == "maple" and p["hair_dye_amount"] == 35


@pytest.mark.parametrize("polarity", [None, -1, 1])
def test_sparse_traces_keep_full_frame_coordinates(polarity):
    from qingying import stray_lines
    y, x = np.indices((210, 310), dtype=np.float32)
    gray = 110 + (polarity or 1) * -48 * np.exp(-((y - .07*x - 99)**2))
    mask = (x > 78) & (x < 236) & (y > 85) & (y < 143)
    expanded = mask.copy()
    expanded[6, 6] = expanded[-7, -7] = True
    local = stray_lines._peaks(gray, mask, polarity)
    full = stray_lines._peaks(gray, expanded, polarity)
    assert local and len(local[0]) > 90
    for a, b in zip(local, full):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_invalid_segmentation_preserves_exposure_and_manual_hair(monkeypatch):
    def invalid(*_):
        raise ValueError("invalid six-channel confidence stack")
    monkeypatch.setattr(segmentation, "_semantic", invalid)
    p, _, r = batch.auto_pair(_photo(), {"hair_smooth": 27}, None, [_face()],
                              intent="cover", include_light=True, include_hair=True,
                              include_face=False, include_scene=True)
    assert p["hair_smooth"] == 27 and "exposure" in r["patch"]
    assert not any(k.startswith("hair_") for k in r["patch"])
    assert any("分割不可用" in msg for msg in r["warnings"])
