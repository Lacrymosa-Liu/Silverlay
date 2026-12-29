"""Synthetic checks for the opt-in local vision comparison."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from tests import vision_benchmark as vision


def test_only_credited_development_cases_are_selectable(tmp_path):
    path = tmp_path / "cases.json"
    row = dict(source="studio", author="tester", license="QA", sha256="1"*64)
    path.write_text(json.dumps([dict(row, id="a", split="dev", file="a.jpg"),
                                dict(row, id="b", split="blind", file="b.jpg", sha256="2"*64)]))
    expected = [("a", tmp_path / "a.jpg", row["sha256"])]
    assert vision.cases(path) == expected
    with pytest.raises(ValueError):
        vision.cases(path, ["b"])
    source = dict(row, name="a")
    path.write_text(json.dumps([source]))
    assert vision.cases(path, dev_sources=True) == expected
    for bad in (dict(name="../x"), dict(split="blind"), dict(split="holdout"),
                dict(author=""), dict(license=""), dict(sha256="changed")):
        path.write_text(json.dumps([source | bad]))
        with pytest.raises(ValueError):
            vision.cases(path, dev_sources=True)
    path.write_text(json.dumps([source, dict(source, name="other")]))
    with pytest.raises(ValueError):
        vision.cases(path, dev_sources=True)


def test_per_detection_order_and_ambiguous_hair(monkeypatch):
    stack = np.zeros((20, 100, 6), np.uint8)
    stack[..., 1] = 235
    stack[0, 0] = [0, 0, 0, 0, 0, 220]
    monkeypatch.setattr(vision.segmentation, "_semantic", lambda doc: (stack, None))
    right, left = dict(bbox=[.55, .3, .2, .4]), dict(bbox=[.25, .3, .2, .4])
    size, zones = vision._zones(None, [right, left])
    assert size == (100, 20) and zones["accessory"][0, 0]
    a, b = zones["head_hair0"], zones["head_hair1"]
    assert a[6, 65] and b[6, 35] and not a[6, 50] and not b[6, 50]
    assert not (a & b).any()
    params = dict(hair_gloss=8, hair_silk=73)
    state = dict(face=right, people=[dict(face=left, params=dict(hair_silk=17))])
    assert vision._controls(params, state, [right, left]) == dict(
        by_detection=[dict(hair_silk=73), dict(hair_silk=17)], global_hair=dict(hair_gloss=8))
    assert vision._controls(params, dict(face=right), [right, left])["by_detection"][1] is None


def test_render_size_ownership_keeps_only_unambiguous_opaque_cores(monkeypatch):
    doc = SimpleNamespace(height=1, width=6, alpha=np.array([[1, 1, 1, 1, .9, 1]]))
    frame = SimpleNamespace(slices=lambda shape, rect: rect)
    faces = ["first", "second", "missing"]

    def support(target, face, others):
        assert target is doc and others == [f for f in faces if f != face]
        if face != "missing":
            start = 0 if face == "first" else 2
            return SimpleNamespace(frame=frame, rect=np.s_[0:1, start:start+4])

    monkeypatch.setattr(vision.hair_colour, "_support", support)
    monkeypatch.setattr(vision.hair_colour, "_maps",
                        lambda data, size: (np.array([[230, 229, 255, 255]], np.uint8), None))
    regions = vision._owned_regions(doc, faces)
    a = np.zeros((1, 6, 3), np.uint8)
    b = a.copy()
    b[0, :5] = 200
    before = {i: a[area][mask] for i, (area, mask) in regions.items()}
    first, second, missing = vision._owned_stats(before, b, regions, len(faces))
    assert first == dict(pixels=2, changed=2, peak=200, mae=200)
    assert second == dict(pixels=1, changed=0, peak=0, mae=0)
    assert missing is None


@pytest.mark.parametrize("intent,full,edge", [("natural", False, 80), ("cover", True, 0)])
def test_pairs_start_clean_and_read_back_real_pixels(intent, full, edge, tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGB", (96, 84), (100, 91, 62)).save(source)
    digest = sha256(source.read_bytes()).hexdigest()
    case = ("sample", source, digest)
    monkeypatch.setattr(vision.batch, "_detect", lambda doc: [])
    monkeypatch.setattr(vision.commercial, "scene_stats", lambda doc: dict(background_coverage=1.))
    monkeypatch.setattr(vision, "_zones", lambda doc, faces: ((32, 28), {"background": np.ones((28, 32), bool)}))

    def toggle(doc, params, state, faces, **options):
        assert params == {} and state is None and faces == []
        params["exposure"] = .5 if options["include_hair"] else 0.
        return params, {"face": None}, {}

    monkeypatch.setattr(vision.batch, "auto_pair", toggle)
    kwargs = dict(intent=intent, full=full, edge=edge, scope="both", strengths=[50, 92])
    with pytest.raises(ValueError, match="Source changed"):
        vision.compare(("sample", source, "0"*64), tmp_path, **kwargs)
    result = vision.compare(case, tmp_path, **kwargs)
    assert result == json.loads((tmp_path / "sample" / "result.json").read_text(encoding="utf-8"))
    assert result["size"] == ([80, 70] if edge else [96, 84])
    assert result["faces"] == 0 and len(result["directions"]) == 4
    for label, pair in result["directions"].items():
        off, on = pair["off"]["options"], pair["on"]["options"]
        assert on == dict(off, include_hair=True) and not off["include_hair"]
        assert on["intent"] == intent and on["shape"] == (74 if full else 0)
        assert on["all_people"] == ("_all_" in label) and on["strength"] == int(label.split("_")[-1])
        assert pair["off"]["rgb_sha256"] == result["original_rgb_sha256"]
        assert pair["toggle"]["background"]["changed"] == 32*28
    assert sha256(source.read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        vision.compare(case, tmp_path, **kwargs)


def test_fit_light_compares_visible_cores_after_resizing_each_output():
    before = np.full((40, 920, 3), 100, np.uint8)
    after = before.copy()
    after[:, :230] = 140
    after[:, 460::2] = 120
    after[:, 461::2] = 80
    regions = {i: (np.s_[:, i*460:i*460+460], np.ones((40, 460), bool)) for i in (0, 1)}
    stats = vision._fit_stats(vision._fit_light(before, regions), vision._fit_light(after, regions), 3)
    assert stats[0]["above_3_percent"] == 50.
    assert stats[1]["mean_abs_l"] == 0.
    assert stats[2] is None
