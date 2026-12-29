"""The offline portrait matrix must keep its split and comparisons honest."""
import json
from hashlib import sha256

import numpy as np
from PIL import Image
import pytest

from tests import portrait_benchmark as bench


def _row(name, split, **extra):
    return dict(id=name, file=name+".jpg", split=split, sha256=sha256(name.encode()).hexdigest(),
                source="local", author="studio", license="internal") | extra


def test_split_validation_precedes_image_access(tmp_path):
    manifest = tmp_path / "sources.json"
    a, b = _row("a", "dev"), _row("b", "blind")
    manifest.write_text(json.dumps([a, b]))
    assert bench.cases(manifest, "dev") == [("a", tmp_path / "a.jpg", a["sha256"])]
    assert bench.cases(manifest, "blind") == [("b", tmp_path / "b.jpg", b["sha256"])]
    for change in [dict(sha256=a["sha256"]), dict(id="A"), dict(id="../b"), dict(license=""),
                   dict(split="test"), dict(file="../outside.jpg")]:
        manifest.write_text(json.dumps([a, b | change]))
        with pytest.raises(ValueError):
            bench.cases(manifest, "blind")


def test_directions_isolate_the_portrait_and_keep_strength_independent():
    for k in ["moderate", "auto", "strong", "surface", "m_pop", "men_slate", "adaptive", "f_soft"]:
        opts = bench.options(k)
        assert opts["include_face"] and opts["all_people"]
        assert not any(opts["include_"+j] for j in ("hair", "light", "scene", "detail"))
    assert bench.options("m_pop")["subject"] == "m_pop"
    assert bench.options("men_slate")["look"] == "men_slate"
    assert bench.options("auto")["look"] != bench.options("auto_look")["look"]
    assert bench.options("surface")["shape"] == 0 and bench.options("surface")["makeup"] == "none"
    with pytest.raises(ValueError):
        bench.options("unlisted")


def test_comparison_uses_exact_pixels_and_unsigned_differences():
    rgb = np.random.default_rng(7).integers(0, 256, (480, 900, 3), dtype=np.uint8)
    face = dict(bbox=[.2, .2, .6, .6], landmarks=[[.5, .5]]*478)
    crops = bench._samples(rgb, [face])
    assert np.array_equal(crops["eye0"], rgb[164:316, 310:590])
    assert max(crops["frame"].shape) == 420
    a = np.array([[[255, 0, 1], [0, 0, 0]]], np.uint8)
    b = np.array([[[0, 0, 1], [2, 1, 0]]], np.uint8)
    assert bench._stats(a, b, {"hair": np.array([[True, True]])}) == {
        "hair": dict(pixels=2, mae=43.0, changed=1, peak=255)}


def test_native_evidence_preserves_input_and_cannot_overwrite(tmp_path, monkeypatch):
    # No private samples or model download needed in CI. Keep the real PNG
    # export, readback, empty-face path and original treatment name.
    src = tmp_path / "source.png"
    Image.new("RGB", (91, 80), (161, 87, 65)).save(src)
    digest = sha256(src.read_bytes()).hexdigest()
    monkeypatch.setattr(bench.batch, "_detect", lambda doc: [])
    monkeypatch.setattr(bench, "_zones", lambda doc, faces: ((60, 50), {}))
    with pytest.raises(ValueError, match="Source changed"):
        bench.compare(("test", src, "0"*64), tmp_path, ["auto"])
    case = ("test", src, digest)
    report = bench.compare(case, tmp_path, ["original"], edge=0, keep=True)
    assert report["native_export"] and report["size"] == [91, 80] and report["faces"] == 0
    assert report == json.loads((tmp_path / "test" / "result.json").read_text(encoding="utf-8"))
    assert (tmp_path / "test" / "original.png").exists()
    assert (tmp_path / "test" / "treatment-original.png").exists()
    assert sha256(src.read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        bench.compare(case, tmp_path, ["auto"])


def test_desktop_series_varies_only_shape_and_measures_rendered_spans():
    from types import SimpleNamespace
    from tests.test_personal_fit import mesh

    series = [bench.options("cover_"+key) for key in ("low", "normal", "high")]
    assert [p.pop("shape") for p in series] == [25, 74, 98]
    assert series[0] == series[1] == series[2]
    assert series[0]["intent"] == "cover" and series[0]["strength"] == 92
    face, _ = mesh()
    doc = SimpleNamespace(width=512, height=512)
    state = dict(face=face, people=[])
    params, edits = bench._shape_only(dict(eye_size=50, skin_smooth=37), state)
    assert params == {"eye_size": 50} and edits == state
    sample, = bench.measured(doc, params, edits, [face])
    assert sample["residual_px"] < .01
    # The actual finite-difference fold bound can attenuate the nominal 10%.
    assert 8. < sample["delta_pct"]["eyes"] <= 10.1
    assert sample["delta_pct"]["jaw"] == pytest.approx(0, abs=.01)
    assert sample["p95_px"] > 0
    plain, = bench.measured(doc, {}, edits, [face])
    assert plain["p95_px"] == 0. and all(v == 0 for v in plain["delta_pct"].values())


def test_iris_metric_separates_aspect_change_from_rotation_and_uniform_growth():
    points = np.zeros((478, 2))
    points[469:473] = ((10, 0), (0, -5), (-10, 0), (0, 5))
    spun = points @ np.array([[0., 1.12], [-1.12, 0.]]) + (17., 20.)
    assert bench._iris_strain(points, spun) == 0.
    assert bench._iris_strain(points, spun * [1.07, 1.]) == pytest.approx(7.)
    assert bench._iris_strain(points*.05, spun) is None


def test_surface_observations_isolate_primary_sitter_and_covered_features():
    from tests import portrait_surface_probe as probe
    from tests.test_visible_portrait import _face, _mask

    params = dict(jaw_width=-22., eye_size=42., body_brighten=29., skin_texture=37.,
                  skin_algorithm_version=3, lip_color="rose", exposure=1., skin_detail=93.)
    state = {"people": [{"params": {"skin_smooth": 85.}}]}
    kept, others = probe.active_surface(params, state)
    assert kept == dict(skin_texture=37., lip_color="rose", skin_detail=93., skin_algorithm_version=3)
    assert others["people"][0]["params"] == {} and state["people"][0]["params"]
    stack, face = _mask("lower"), _face()
    source = np.full(stack.shape[:2]+(3,), 125, np.uint8)
    edited = source.copy()
    edited[stack[..., 5] > 182, 1] += 9
    report = probe.observe(source, edited, stack, face, [])
    covered = report["areas"]["accessories"]
    assert covered["changed"] == covered["pixels"] > 0 and covered["peak"] == 9
    assert report["areas"]["face"]["changed"] == 0
    assert report["bands"]["fine_ratio"] is None


@pytest.mark.parametrize("level", [25, 50, 74, 100])
def test_review_strength_is_distinct_from_dragging_only_shape(level):
    opts = bench.options("linked_" + str(level))
    assert opts["intent"] == "cover"
    assert opts["shape"] == opts["strength"] == opts["makeup_strength"] == level
    assert bench.options("cover_normal")["strength"] == 92
    assert bench.options("cover_normal")["shape"] == 74


def test_native_cheek_measure_distinguishes_inverted_detail_and_handles_empty_patches():
    from tests.portrait_surface_probe import _relief

    y, x = np.indices((264, 368), np.float32)
    wave = 16.*np.sin(.9*x)*np.sin(.75*y)
    ref = np.repeat(np.rint(120.+wave)[..., None], 3, axis=2).astype(np.uint8)
    valid = np.ones(x.shape, bool)
    same = _relief(ref, ref.copy(), valid, 460.)
    assert same["samples"] > 4000 and same["ratio"] == same["similarity"] == 1.
    reversed_relief = _relief(ref, 240-ref, valid, 460.)
    assert .97 < reversed_relief["ratio"] < 1.03
    assert reversed_relief["similarity"] < -.97
    shifted = _relief(ref, np.roll(ref, 7, axis=0), valid, 460.)
    assert shifted["similarity"] < .65
    uniform = np.full_like(ref, 120)
    assert _relief(uniform, ref, valid, 460.).keys() == {"samples"}
    assert not _relief(ref, ref, valid & False, 460.)
    assert not _relief(ref, ref, valid, 80.)


def test_source_guide_selects_only_the_clear_cheek_at_export_resolution():
    from tests import portrait_surface_probe as probe
    from tests.test_visible_portrait import _face, _mask

    face = _face()
    shape = (1751, 1883)
    windows = probe.cheek_windows(shape, face)
    assert set(windows) == {"cheek_left", "cheek_right"}
    rng = np.random.default_rng(54)
    frame = rng.integers(85, 170, (*shape, 3), dtype=np.uint8)
    crops = {key: frame[rect] for key, rect in windows.items()}
    assert all(p.shape == (266, 390, 3) for p in crops.values())
    stack = np.zeros_like(_mask("lower"))
    middle = stack.shape[1]//2
    stack[:, :middle, 3] = 245
    stack[:, middle:, 1] = 242
    data = probe.cheek_relief(shape, face, stack, windows, crops, crops)
    assert data["cheek_left"]["similarity"] == 1.
    assert not data["cheek_right"]


@pytest.mark.parametrize("angle", [0., .065, -.125])
def test_rigid_motion_allows_rotation_but_still_reports_absolute_drift(angle):
    y, x = np.indices((81, 281), np.float64)
    centre = np.array([140., 40.])
    target = np.stack([x, y], axis=-1)
    c, s = np.cos(angle), np.sin(angle)
    field = (target - centre - [3., -4.]) @ np.array([[c, s], [-s, c]]) + centre
    # Marks on a non-square original must be compared in native pixels.
    marks = [[.3, .4], [.4, .6], [.52, .26], [.61, .43], [.7, .33]]
    result = bench.measure_rigid(marks, field / [280., 80.])
    assert result["count"] == len(marks)
    assert result["residual_px"] < .001
    assert result["deformation"]["peak_px"] < .002
    assert result["travel"]["peak_px"] >= 4.99
    if angle == 0.:
        assert result["travel"]["rms_px"] == 5.
    field[..., 0] = (field[..., 0]-140.)/1.08 + 140.
    distorted = bench.measure_rigid(marks, field / [280., 80.])
    assert distorted["deformation"]["rms_px"] > 2.


@pytest.mark.parametrize("sites", [[], [[.1, .1]]*3, [[0, 0], [1, 1], [0, 1.01]],
                                   [[0, 0], [1, 1], [.3, np.nan]], [[.2], [.4], [.9]]])
def test_reject_missing_duplicate_or_outside_object_coordinates(sites):
    with pytest.raises(ValueError):
        bench.measure_rigid(sites, np.zeros((6, 9, 2)))


def test_rigid_sites_use_actual_export_even_if_detection_fails(tmp_path, monkeypatch):
    src = tmp_path / "source.png"
    Image.new("RGB", (102, 88), (161, 87, 65)).save(src)
    digest = sha256(src.read_bytes()).hexdigest()
    monkeypatch.setattr(bench.batch, "_detect", lambda doc: [])
    monkeypatch.setattr(bench, "_zones", lambda doc, faces: ((60, 50), {}))
    marks = [[.1, .3], [.4, .2], [.6, .2], [.9, .3]]
    report = bench.compare(("sample", src, digest), tmp_path, ["auto"],
                           edge=0, rigid_sites=marks)
    item = report["directions"]["auto"]
    assert item["rigid"]["travel"]["peak_px"] < .001
    assert item["measured"] == []
    with Image.open(tmp_path / "sample" / "rigid.png") as strip:
        assert strip.size == (204, 88)
