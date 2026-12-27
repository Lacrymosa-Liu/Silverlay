"""Skin warm/cool tone, body-skin sync, coral lips and lip brightening.

Synthetic, non-private data only. The segmentation model itself is replaced by
a deterministic fake so these tests check our selection/compositing logic, not
MediaPipe's accuracy (which needs real photos and human review).
"""
import json

import cv2
import numpy as np
import pytest

from qingying import body_skin, engine
from qingying.engine import Document, render
from qingying.portrait_features import apply_features
from qingying.recipe import load_recipe, save_recipe, validate_params
from qingying.skin_tone import apply_skin_tone
from tests.test_portrait_features import synthetic_face


def _lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1).astype(np.float32)), cv2.COLOR_RGB2Lab)


@pytest.fixture
def photo():
    rng = np.random.default_rng(7)
    return (rng.random((240, 240, 3), dtype=np.float32) * .04 + np.array([.62, .46, .38], np.float32)).astype(np.float32)


@pytest.fixture
def mask():
    m = np.zeros((240, 240), np.float32)
    m[70:180, 65:175] = 1
    return m


# ---- skin tone -------------------------------------------------------------

def test_zero_tone_is_exact_identity_and_no_mutation(photo, mask):
    before = photo.copy()
    out = apply_skin_tone(photo, mask, 0)
    np.testing.assert_array_equal(out, before)
    np.testing.assert_array_equal(photo, before)


def test_zero_weight_is_exact_identity(photo):
    out = apply_skin_tone(photo, np.zeros(photo.shape[:2], np.float32), 80)
    np.testing.assert_array_equal(out, photo)


@pytest.mark.parametrize("tone,sign", [(70, 1), (-70, -1)])
def test_tone_direction_only_inside_mask(photo, mask, tone, sign):
    out = apply_skin_tone(photo, mask, tone)
    inside = mask > 0
    np.testing.assert_array_equal(out[~inside], photo[~inside])
    db = _lab(out)[..., 2][inside].mean() - _lab(photo)[..., 2][inside].mean()
    assert sign * db > 2.0
    # Luminance is preserved (offset, not a paint-over).
    dl = abs(_lab(out)[..., 0][inside].mean() - _lab(photo)[..., 0][inside].mean())
    assert dl < 1.0


def test_tone_keeps_relative_differences(mask):
    """Two different skin tones stay different: no convergence to one colour."""
    img = np.zeros((240, 240, 3), np.float32)
    img[:, :120] = [.70, .55, .48]
    img[:, 120:] = [.50, .36, .28]
    out = apply_skin_tone(img, mask, 80)
    a, b = _lab(out[100:150, 80:110]).mean((0, 1)), _lab(out[100:150, 130:160]).mean((0, 1))
    a0, b0 = _lab(img[100:150, 80:110]).mean((0, 1)), _lab(img[100:150, 130:160]).mean((0, 1))
    assert np.linalg.norm(a - b) > 0.8 * np.linalg.norm(a0 - b0)


@pytest.mark.parametrize("tone", [101, -101, float("nan")])
def test_tone_rejects_invalid(photo, mask, tone):
    with pytest.raises(ValueError):
        apply_skin_tone(photo, mask, tone)


# ---- lips ------------------------------------------------------------------

def test_lip_brighten_raises_lip_luminance_only_near_lips(photo, mask):
    face = synthetic_face()
    out = apply_features(photo, mask, face, {"lip_brighten": 100})
    pts = np.asarray(face["landmarks"]) * [239, 239]
    lips = np.zeros(photo.shape[:2], np.uint8)
    cv2.fillPoly(lips, [np.round(pts[[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]]).astype(np.int32)], 1)
    lips = lips.astype(bool)
    assert _lab(out)[..., 0][lips].mean() - _lab(photo)[..., 0][lips].mean() > 2.0
    far = np.ones_like(lips); far[120:220, 40:200] = False
    np.testing.assert_array_equal(out[far], photo[far])


def test_coral_is_a_valid_lip_colour_and_unknown_is_rejected():
    assert validate_params({"lip_color": "coral"})["lip_color"] == "coral"
    with pytest.raises(ValueError):
        validate_params({"lip_color": "neon"})


# ---- params / recipe -------------------------------------------------------

def test_new_params_default_to_neutral_and_validate():
    p = validate_params({})
    assert p["skin_tone"] == 0 and p["lip_brighten"] == 0 and p["body_skin_sync"] is False
    for bad in ({"skin_tone": 150}, {"body_skin_sync": 1}, {"lip_brighten": -1}):
        with pytest.raises(ValueError):
            validate_params(bad)


def test_recipe_round_trip_and_old_recipe_defaults(tmp_path):
    src = tmp_path / "photo.png"
    cv2.imwrite(str(src), np.full((32, 32, 3), 128, np.uint8))
    target = tmp_path / "edit.qingying.json"
    params = {"skin_tone": 35.0, "body_skin_sync": True, "lip_brighten": 20.0, "lip_color": "coral"}
    doc = engine.load_document(src)
    save_recipe(target, doc, params, None)
    loaded = load_recipe(target)
    for key, value in params.items():
        assert loaded["params"][key] == value
    # A recipe written before these controls existed still loads, neutrally.
    data = json.loads(target.read_text(encoding="utf-8"))
    for key in params:
        data["params"].pop(key)
    target.write_text(json.dumps(data), encoding="utf-8")
    old = load_recipe(target)["params"]
    assert old["skin_tone"] == 0 and old["body_skin_sync"] is False and old["lip_brighten"] == 0


# ---- body sync -------------------------------------------------------------

def _fake_conf(h, w, people):
    """people: list of (x0, x1) column ranges; each has face-skin top, body-skin
    middle, clothes bottom. Background elsewhere."""
    conf = np.zeros((h, w, 6), np.float32)
    conf[..., body_skin.BACKGROUND] = 1
    for x0, x1 in people:
        conf[:, x0:x1] = 0
        conf[: h // 3, x0:x1, body_skin.FACE_SKIN] = 1
        conf[h // 3: 2 * h // 3, x0:x1, body_skin.BODY_SKIN] = 1
        conf[2 * h // 3:, x0:x1, body_skin.CLOTHES] = 1
    return conf


@pytest.fixture
def two_people(monkeypatch):
    calls = []

    def fake_segment(u8):
        calls.append(u8.shape)
        h, w = u8.shape[:2]
        # Two separated people when called on the full frame; a crop sees one.
        if w > 200:
            return _fake_conf(h, w, [(int(.05 * w), int(.30 * w)), (int(.55 * w), int(.85 * w))])
        return _fake_conf(h, w, [(0, w)])
    monkeypatch.setattr(body_skin, "_segment", fake_segment)
    body_skin._cache.clear()
    yield calls
    body_skin._cache.clear()


def _face_at(cx, cy=.15, size=.08):
    pts = np.full((478, 2), [cx, cy], np.float32)
    pts[152] = [cx, cy + size]; pts[10] = [cx, cy - size]; pts[4] = [cx, cy + size * .3]
    return {"landmarks": pts.tolist(), "bbox": [cx - size, cy - size, 2 * size, 2 * size], "face_count": 2}


def test_body_mask_selects_only_the_person_of_the_selected_face(two_people):
    img = np.full((300, 400, 3), .5, np.float32)
    m = body_skin.body_skin_mask(img, _face_at(.70), (300, 400), None)
    assert m[150, 280] > .5          # selected person's body skin
    assert m[150, 70] == 0           # other person untouched
    assert m[270, 280] < .05         # clothes excluded
    assert m[150, 195] == 0          # background between people excluded


def test_body_mask_complements_face_mask_and_is_cached(two_people):
    img = np.full((300, 400, 3), .5, np.float32)
    face_mask = np.zeros((300, 400), np.float32); face_mask[:160, 220:340] = 1
    face = _face_at(.70)
    m = body_skin.body_skin_mask(img, face, (300, 400), face_mask)
    assert np.all(m + face_mask <= 1 + 1e-6)
    calls = len(two_people)
    body_skin.body_skin_mask(img, face, (150, 200), None)  # other preview size
    assert len(two_people) == calls  # cached: no new inference


def _doc(rgb):
    lin = engine.srgb_to_linear(rgb)
    return Document("synthetic.png", lin, None, "", "synthetic-hash", {"original_width": rgb.shape[1]})


def test_body_sync_without_face_is_explicit_error(photo, mask):
    with pytest.raises(ValueError):
        render(_doc(photo), {"skin_brighten": 30, "body_skin_sync": True}, mask, {"face": None, "strokes": [{"mode": "add", "points": [[.5, .5]], "radius": .1}]})


def test_body_sync_neutral_settings_are_identity_and_never_run_inference(photo, mask, monkeypatch):
    def boom(*_):
        raise AssertionError("segmentation must not run")
    monkeypatch.setattr(body_skin, "_segment", boom)
    state = {"face": synthetic_face()}
    doc = _doc(photo)
    a = render(doc, {"skin_smooth": 40}, mask, state)
    b = render(doc, {"skin_smooth": 40, "body_skin_sync": True}, mask, state)
    np.testing.assert_array_equal(a, b)


def test_body_sync_never_extends_smoothing_to_the_body(photo, mask, two_people):
    """Smoothing uses the face mask only; body pixels change by tone, not texture."""
    state = {"face": _face_at(.5, .2)}
    doc = _doc(photo)
    tone_only = render(doc, {"skin_tone": 60, "body_skin_sync": True}, mask, state)
    with_smooth = render(doc, {"skin_tone": 60, "body_skin_sync": True, "skin_smooth": 80}, mask, state)
    outside_face = mask == 0
    np.testing.assert_allclose(with_smooth[outside_face], tone_only[outside_face], atol=1e-6)


# ---- region-aware grading --------------------------------------------------

def test_region_defaults_are_identity_and_never_segment(photo, monkeypatch):
    def boom(*_):
        raise AssertionError("segmentation must not run")
    monkeypatch.setattr(body_skin, "_segment", boom)
    doc = _doc(photo)
    a = render(doc, {"saturation": -40})
    b = render(doc, {"saturation": -40, "grade_scope": "all", "skin_protect": 0})
    np.testing.assert_array_equal(a, b)


@pytest.fixture
def left_person(monkeypatch):
    """Fake segmentation: left half is a person with skin, right half background."""
    from qingying import regions
    def fake(u8):
        h, w = u8.shape[:2]
        conf = np.zeros((h, w, 6), np.float32); conf[..., body_skin.BACKGROUND] = 1
        conf[:, : w // 2] = 0; conf[:, : w // 2, body_skin.BODY_SKIN] = 1
        return conf
    monkeypatch.setattr(body_skin, "_segment", fake)
    regions._cache.clear()
    yield
    regions._cache.clear()


def test_background_scope_keeps_subject_and_grades_background(photo, left_person):
    doc = _doc(photo)
    plain = render(doc, {})
    graded_all = render(doc, {"saturation": -80})
    graded_bg = render(doc, {"saturation": -80, "grade_scope": "background"})
    np.testing.assert_allclose(graded_bg[:, :100], plain[:, :100], atol=2e-3)      # person untouched
    np.testing.assert_allclose(graded_bg[:, 140:], graded_all[:, 140:], atol=2e-3)  # background graded


def test_skin_protect_reduces_grade_on_skin_only(photo, left_person):
    doc = _doc(photo)
    plain = render(doc, {})
    full = render(doc, {"temperature": -60})
    protected = render(doc, {"temperature": -60, "skin_protect": 100})
    np.testing.assert_allclose(protected[:, :100], plain[:, :100], atol=2e-3)
    np.testing.assert_allclose(protected[:, 140:], full[:, 140:], atol=2e-3)


def test_background_adjustments_only_touch_background(photo, left_person):
    doc = _doc(photo)
    plain = render(doc, {})
    out = render(doc, {"bg_exposure": -1.0, "bg_saturation": -50})
    np.testing.assert_allclose(out[:, :100], plain[:, :100], atol=2e-3)
    assert out[:, 140:].mean() < plain[:, 140:].mean() - .05


def test_grade_scope_validation():
    with pytest.raises(ValueError):
        validate_params({"grade_scope": "face"})
