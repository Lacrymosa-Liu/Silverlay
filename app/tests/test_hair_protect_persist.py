"""Hair strokes keep their eye/brow/lip protection after the selected face changes.

Reproduces Dot's 头发-012 case: 400x800 frame with two faces A/B (centres
x=.25/.75), a stored 2px stroke from (123,184) to (181,184) across A's left eye.
Before the fix, selecting B (or losing the face) made the same stroke write 311
pixels inside A's protected eye area.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import copy
import time

import numpy as np
import pytest

from qingying import engine
from qingying.hair import apply_hair_cleanup
from qingying.hair_fill import apply_hair_fill
from qingying.hair_masks import face_protect_mask, hair_edit_guard, remember_faces
from qingying.recipe import validate_portrait_state
from test_hair_masks import _face

H, W = 400, 800


def _source(seed=3):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), .55, np.float32) + rng.normal(0, .04, (H, W, 3)).astype(np.float32)
    img[180:189, 100:200] = .12  # a dark "strand" running through A's eye row
    return np.clip(img, 0, 1)


def _faces():
    return _face(.25, .5, .2, 1), _face(.75, .5, .2, 2)


STROKE = {"points": [[123 / (W - 1), 184 / (H - 1)], [181 / (W - 1), 184 / (H - 1)]],
          "radius": 2 / W, "strength": 1.0}


def _state(face, protect=None, cleanup=True, fill=False):
    state = {"face": None if face is None else {**face, "bbox": [.1, .3, .3, .4]},
             "hair_cleanup": [dict(STROKE)] if cleanup else []}
    if fill:
        state["hair_fill"] = [{**STROKE, "source": [123 / (W - 1), 120 / (H - 1)]}]
    if protect is not None:
        state["hair_protect"] = protect
    return validate_portrait_state(state)


def _render(state):
    params = {"hair_cleanup_amount": 100, "hair_fill_amount": 100}
    return engine.render(engine.Document("t.png", _source()), params, portrait_state=state)


def _changed(out, base, mask):
    return int(np.count_nonzero(np.any(out != base, axis=2) & (mask > 0)))


def test_switching_or_losing_the_selected_face_keeps_stroke_protection():
    a, b = _faces()
    eye_a, status = face_protect_mask((H, W), a)
    assert status == "ok"
    base = _render(_state(None, cleanup=False))
    # Unguarded the stroke really hits A's eye: the test is not vacuous.
    unguarded = apply_hair_cleanup(_source(), {"hair_cleanup": [STROKE]})
    assert _changed(unguarded, _source(), eye_a) > 100
    protect = remember_faces({"face": a}, [a, b])
    for selected in (a, b, None):
        out = _render(_state(selected, protect))
        assert _changed(out, base, eye_a) == 0, selected is a
        assert np.any(out != base)  # the strand outside protection is still cleaned
    collapsed = {"landmarks": [[.25, .5]] * 478}
    out = _render(_state(collapsed, protect))
    assert _changed(out, base, eye_a) == 0


def test_strokes_without_trustworthy_protection_are_skipped_until_accepted():
    base = _render(_state(None, cleanup=False))
    np.testing.assert_array_equal(_render(_state(None)), base)
    collapsed = {"landmarks": [[.25, .5]] * 478}
    np.testing.assert_array_equal(_render(_state(collapsed)), base)
    np.testing.assert_array_equal(
        _render(_state(None, {"faces": [collapsed], "allow_unprotected": False})), base)
    _, status, allowed = hair_edit_guard((H, W), _state(None))
    assert status == "no_face" and not allowed
    accepted = _render(_state(None, {"faces": [], "allow_unprotected": True}))
    assert np.any(accepted != base)


def test_partial_protection_needs_consent_and_still_protects_good_faces():
    a, _ = _faces()
    collapsed = {"landmarks": [[.75, .5]] * 478}
    eye_a, _ = face_protect_mask((H, W), a)
    base = _render(_state(None, cleanup=False))
    state = _state(a, {"faces": [collapsed], "allow_unprotected": False})
    assert hair_edit_guard((H, W), state)[1:] == ("partial", False)
    np.testing.assert_array_equal(_render(state), base)
    state = _state(a, {"faces": [collapsed], "allow_unprotected": True})
    out = _render(state)
    assert np.any(out != base) and _changed(out, base, eye_a) == 0


def test_hair_fill_never_writes_or_samples_protection():
    a, b = _faces()
    src = _source()
    mask, _ = face_protect_mask((H, W), a)
    record = {**STROKE, "source": [123 / (W - 1), 120 / (H - 1)]}
    unguarded = apply_hair_fill(src, {"hair_fill": [record]})
    assert _changed(unguarded, src, mask) > 100
    out = apply_hair_fill(src, {"hair_fill": [record]}, protected=mask)
    assert _changed(out, src, mask) == 0
    # Donor deep inside A's eye: the destination (outside protection) stays unchanged.
    k = .2 / .3
    donor = [.25 - .08 * k, .5 - .05 * k]
    cx, cy = round(donor[0] * (W - 1)), round(donor[1] * (H - 1))
    assert mask[cy - 6:cy + 7, cx - 6:cx + 7].all()
    dest = {"points": [[40 / (W - 1), 40 / (H - 1)]], "radius": 2 / W, "strength": 1., "source": donor}
    out = apply_hair_fill(src, {"hair_fill": [dest]}, protected=mask)
    np.testing.assert_array_equal(out[36:45, 36:45], src[36:45, 36:45])
    with pytest.raises(ValueError):
        apply_hair_fill(src, {"hair_fill": [record]}, protected=np.zeros((3, 3)))


def test_strand_with_only_remote_donors_is_left_untouched():
    src = np.full((120, 120, 3), .5, np.float32)
    src[59:62, 20:100] = .1
    alpha = np.zeros((120, 120), np.float32)
    alpha[59:62, 20:100] = 1  # the strand itself is opaque ...
    alpha[10, 10:14] = 1      # ... and only four remote donors remain
    stroke = {"points": [[20 / 119, 60 / 119], [99 / 119, 60 / 119]], "radius": 1.5 / 120, "strength": 1.}
    out = apply_hair_cleanup(src, {"hair_cleanup": [stroke]}, alpha)
    np.testing.assert_array_equal(out, src)
    assert np.any(apply_hair_cleanup(src, {"hair_cleanup": [stroke]}, np.ones_like(alpha)) != src)


def test_recipe_validates_hair_protect():
    a, _ = _faces()
    state = validate_portrait_state({"hair_protect": {"faces": [a], "allow_unprotected": False}})
    assert len(state["hair_protect"]["faces"][0]["landmarks"]) == 478
    assert "hair_protect" not in validate_portrait_state({})
    for bad in ({"faces": [a], "allow_unprotected": 1}, {"faces": [{"landmarks": [[2, 2]] * 478}]},
                {"faces": [a] * 17}, {"faces": [{"landmarks": [[.5, .5]] * 478, "bbox": [0, 0, 1, 1]}]},
                {"extra": 1}):
        with pytest.raises(ValueError):
            validate_portrait_state({"hair_protect": bad})


def test_remember_faces_merges_and_deduplicates():
    a, b = _faces()
    first = remember_faces({"face": a}, [a])
    second = remember_faces({"hair_protect": first, "face": b}, [a, b])
    assert len(second["faces"]) == 2 and second["allow_unprotected"] is False
    assert remember_faces({"hair_protect": second}, [], True)["allow_unprotected"] is True
    assert remember_faces({"hair_protect": {**second, "allow_unprotected": True}}, [b])["allow_unprotected"] is True


# --- real window: strokes remember faces, consent is asked once ---------------

@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _window(app, tmp_path):
    from PIL import Image
    from qingying.ui import MainWindow
    path = tmp_path / "plain.png"; Image.new("RGB", (800, 400), (140, 140, 140)).save(path)
    window = MainWindow(); window.error = lambda message: pytest.fail(message); window.show()
    window.open_paths([str(path)])
    _settle(app, window)
    return window


def _settle(app, window):
    deadline = time.monotonic() + 20
    while window.active_job or window.jobs or window.needs_render or window.timer.isActive() or window.refine_timer.isActive():
        app.processEvents(); time.sleep(.005)
        assert time.monotonic() < deadline
    app.processEvents()


def test_window_remembers_all_faces_and_asks_once_without_protection(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    window = _window(app, tmp_path)
    a, b = _faces()
    a = {**a, "bbox": [.1, .3, .3, .4], "face_count": 2}; b = {**b, "bbox": [.6, .3, .3, .4], "face_count": 2}
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kw: asked.append(1) or QMessageBox.StandardButton.No)
    window.faces = [copy.deepcopy(a), copy.deepcopy(b)]; window.portrait["face"] = copy.deepcopy(a)
    window._sync_face_list()
    window._manual_record("hair_cleanup", dict(STROKE)); _settle(app, window)
    assert not asked and len(window.portrait["hair_cleanup"]) == 1
    assert len(window.portrait["hair_protect"]["faces"]) == 2
    window._select_face(2); _settle(app, window)  # B
    assert window.portrait["face"]["landmarks"] == b["landmarks"]
    guard, status, allowed = hair_edit_guard((window.preview.height, window.preview.width), window.portrait)
    assert status == "ok" and allowed
    eye_a, _ = face_protect_mask(guard.shape, a)
    assert np.all(guard[eye_a > 0] > 0)
    # No face at all: declined -> nothing recorded; accepted -> asked only once.
    window._clear_manual(("hair_cleanup",)); _settle(app, window)
    assert "hair_protect" not in window.portrait
    window.faces = []; window.portrait["face"] = None
    window._manual_record("hair_cleanup", dict(STROKE)); _settle(app, window)
    assert asked == [1] and not window.portrait["hair_cleanup"]
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kw: asked.append(1) or QMessageBox.StandardButton.Yes)
    window._manual_record("hair_cleanup", dict(STROKE)); _settle(app, window)
    window._manual_record("hair_cleanup", dict(STROKE)); _settle(app, window)
    assert asked == [1, 1] and len(window.portrait["hair_cleanup"]) == 2
    assert window.portrait["hair_protect"]["allow_unprotected"] is True
    window.saved_signature = window.signature(); window.close()


def test_legacy_strokes_get_pinned_before_the_face_changes(app, tmp_path):
    window = _window(app, tmp_path)
    a, b = _faces()
    a = {**a, "bbox": [.1, .3, .3, .4], "face_count": 2}; b = {**b, "bbox": [.6, .3, .3, .4], "face_count": 2}
    window.faces = [copy.deepcopy(a), copy.deepcopy(b)]
    window.portrait = validate_portrait_state({"face": copy.deepcopy(a), "hair_cleanup": [dict(STROKE)]})
    window._sync_face_list()
    assert "hair_protect" not in window.portrait  # an old project file
    window._select_face(2); _settle(app, window)
    guard, status, allowed = hair_edit_guard((H, W), window.portrait)
    eye_a, _ = face_protect_mask((H, W), a)
    assert allowed and np.all(guard[eye_a > 0] > 0)
    window.saved_signature = window.signature(); window.close()


def test_headless_session_pins_faces_and_reports_skipped_hair(tmp_path):
    from PIL import Image
    from qingying.engine import load_document
    from qingying.mcp_server import EditorSession
    from qingying.recipe import default_params
    path = tmp_path / "s.png"; Image.new("RGB", (W, H), (120, 120, 120)).save(path)
    session = EditorSession()
    session.replace_document(load_document(path), default_params(), validate_portrait_state(None))
    a, b = _faces()
    a = {**a, "bbox": [.1, .3, .3, .4], "face_count": 2}; b = {**b, "bbox": [.6, .3, .3, .4], "face_count": 2}
    session.faces = [copy.deepcopy(a), copy.deepcopy(b)]
    candidate = validate_portrait_state({"face": copy.deepcopy(a), "hair_cleanup": [dict(STROKE)]})
    session.pin_hair_faces(candidate)
    candidate["face"] = copy.deepcopy(b)  # what select_face does after pinning
    session.commit(session.params, candidate)
    assert session.state()["hair_protection"] == {"status": "ok", "applied": True, "allow_unprotected": False}
    guard, _, _ = hair_edit_guard((H, W), session.retouch)
    eye_a, _ = face_protect_mask((H, W), a)
    assert np.all(guard[eye_a > 0] > 0)
    session.faces = []
    bare = validate_portrait_state({"hair_cleanup": [dict(STROKE)]})
    session.pin_hair_faces(bare)
    session.commit(session.params, bare)
    assert session.state()["hair_protection"]["applied"] is False
