"""Hair studio checks. Synthetic cases isolate errors that are hard to see by eye."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from qingying import engine, hair_candidates, hair_fill, hair_finish, hair_geometry, recipe
from qingying.hair import apply_hair_cleanup
from qingying.hair_guided_session import GuidedHairSession
from qingying.hair_masks import face_protect_mask, hair_edit_guard, remember_faces
from test_hair_masks import _face


def _two_lines():
    a = np.full((192, 320, 3), .49, np.float32)
    cv2.line(a, (51, 42), (232, 64), (.12,)*3, 1)
    cv2.line(a, (74, 129), (248, 156), (.91,)*3, 1)
    return a


@pytest.mark.parametrize("polarity,expected", [
    ("dark", ["dark"]), ("bright", ["bright"]), ("both", ["bright", "dark"])])
def test_opposite_polarities_do_not_merge(polarity, expected):
    rgb = _two_lines()
    props = hair_candidates.propose_strokes(rgb, (0, 0, 320, 192), polarity=polarity)
    assert sorted(c["polarity"] for c in props) == expected
    for c in props:
        out = apply_hair_cleanup(rgb, {"hair_cleanup": [c["stroke"]]})
        dark = c["polarity"] == "dark"
        assert np.abs(out-rgb).max() > .2
        assert np.allclose(out[:90] if dark else out[90:], .49, atol=.025)
        assert np.array_equal((out[90:] if dark else out[:90]), (rgb[90:] if dark else rgb[:90]))


def test_shallow_arc_is_not_a_one_sided_edge():
    y, x = np.indices((252, 362), np.float32)
    z = .76-.052*np.exp(-.5*((y-125-14*np.sin(x/55.))/1.48)**2)*((x > 44) & (x < 314))
    z += np.random.default_rng(99).normal(0., .007, z.shape).astype(np.float32)
    z[:, :29] -= .20
    rgb = np.repeat(z[..., None], 3, axis=-1)
    props = hair_candidates.propose_strokes(rgb, (0, 0, 362, 252), polarity="both")
    assert len(props) == 1 and props[0]["polarity"] == "dark"
    assert props[0]["length"] > 240
    after = apply_hair_cleanup(rgb, {"hair_cleanup": [props[0]["stroke"]]})
    np.testing.assert_array_equal(after[:, :35], rgb[:, :35])
    central = np.abs(y-125-14*np.sin(x/55.)) < 1.1
    central &= (x > 60) & (x < 300)
    assert np.mean(after[central]-rgb[central]) > .025


def test_candidate_stays_in_box_and_excludes_transparent_donors():
    rgb = _two_lines()
    a = np.ones(rgb.shape[:2], np.float32)
    a[53, 115] = .4
    props = hair_candidates.propose_strokes(rgb, (0, 0, 320, 192), a, polarity="both")
    assert [p["polarity"] for p in props] == ["bright"]
    with pytest.raises(ValueError):
        hair_candidates.propose_strokes(rgb, (0, 0, 320, 192), a[:172])
    with pytest.raises(ValueError):
        hair_candidates.propose_strokes(rgb, (0, 0, 320, 192), polarity="inverted")


def test_wide_shallow_selection_avoids_remap_dimension_limit():
    rgb = np.full((28, 34000, 3), .8, np.float32)
    rgb[14, 33618:33758] = .13
    props = hair_candidates.propose_strokes(rgb, (0, 0, 34000, 28))
    assert len(props) == 1 and props[0]["length"] > 130


def _dialog(app):
    from qingying.hair_candidate_dialog import HairCandidateDialog
    d = HairCandidateDialog(_two_lines())
    d.show()
    app.processEvents()
    d.detect((0, 0, 320, 192))
    return d


def test_dialog_requires_current_preview_after_strength_box_or_polarity_change():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    d = _dialog(app)
    try:
        assert d.width() <= 1260 and d.height() <= 680
        assert d.items.count() == 1 and not d.chosen()
        d.items.item(0).setCheckState(Qt.CheckState.Checked)
        d.confirm()
        assert not d.selected_strokes
        d.preview()
        assert d.apply_button.isEnabled()
        d.strength.setValue(62)
        assert not d.apply_button.isEnabled() and d._after is None
        d.confirm()
        assert not d.selected_strokes
        d.preview()
        reference = apply_hair_cleanup(d.rgb, {"hair_cleanup": d.chosen()})
        np.testing.assert_array_equal(d._after, reference)
        d.polarity.button(1).click()
        assert not d.chosen() and not d.apply_button.isEnabled()
        assert d.candidates[0]["polarity"] == "bright"
        d.items.item(0).setCheckState(Qt.CheckState.Checked)
        d.preview()
        d.detect((0, 0, 9, 9))
        assert not d.chosen() and d._after is None and not d.apply_button.isEnabled()
        d.detect((0, 0, 320, 192))
        d.items.item(0).setCheckState(Qt.CheckState.Checked)
        d.strength.setValue(78)
        d.mode.button(2).click()
        d.apply_button.click()
        assert d.result() == 1 and d.selected_strokes[0]["strength"] == .78
        np.testing.assert_array_equal(d.rgb, _two_lines())
    finally:
        d.close()


def test_large_transparent_hairline_matches_full_premultiplied_remap(monkeypatch):
    h, w = 901, 1201
    rng = np.random.default_rng(39)
    rgb, alpha = rng.random((h, w, 3), dtype=np.float32), rng.random((h, w), dtype=np.float32)
    guide = {"points": [[.34, .35], [.45, .33], [.57, .36]], "radius": .064}
    points, r = hair_geometry._guide(guide, w, h)
    (x, y, z, v), mx, my, active = hair_geometry._build_inverse_maps(h, w, points, r, 81.)
    full = cv2.remap(np.dstack((rgb*alpha[..., None], alpha)), mx, my,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    calls, original = [], cv2.remap
    def record(a, *args, **kwargs):
        calls.append(a.shape)
        return original(a, *args, **kwargs)
    monkeypatch.setattr(cv2, "remap", record)
    out, a = hair_geometry.apply_hairline(rgb, guide, 81., alpha)
    assert len(calls) == 1 and np.prod(calls[0][:2]) < h*w*.15
    np.testing.assert_array_equal(a[y:v, x:z][active], full[..., 3][active])
    actual = full[..., :3]/np.maximum(full[..., 3:], 1e-8)
    np.testing.assert_array_equal(out[y:v, x:z][active], actual[active])
    np.testing.assert_array_equal(out[v:], rgb[v:])


@pytest.mark.parametrize("ambient,sample", [(.34, .12), (.35, .60)])
def test_wide_part_matches_surroundings_and_keeps_real_donor_texture(ambient, sample):
    h, w = 250, 820
    y = np.arange(h, dtype=np.float32)[:, None, None]
    a = np.zeros((h, w, 3), np.float32)+ambient+.025*np.sin(y*.79)
    a[:, 112:191] += sample-ambient
    a[:, 511:530] = [.81, .67, .52]
    st = {"points": [[520/(w-1), .12], [520/(w-1), .88]],
          "source": [150/(w-1), .12], "radius": 15/w, "strength": 1.}
    out = hair_fill.apply_hair_fill(a, {"hair_fill": [st]})
    assert abs(out[62:178, 520].mean()-ambient) < .06
    assert np.corrcoef(out[62:178, 520, 1], a[62:178, 150, 1])[0, 1] > .99
    np.testing.assert_array_equal(out[:, :503], a[:, :503])
    alt = a.copy()
    alt[32:212, 513:527] = [.07, .03, .02]
    other = hair_fill.apply_hair_fill(alt, {"hair_fill": [st]})
    np.testing.assert_allclose(out[62:178, 520], other[62:178, 520], atol=1e-6)


def test_protected_donor_ring_rgb_cannot_influence_part_light():
    rng = np.random.default_rng(77)
    a = np.zeros((188, 924, 3), np.float32)+.31
    a[:, 52:161] = .1
    a[:, 497:505] = .7
    guard = np.zeros(a.shape[:2], bool)
    guard[:, 517:521] = True
    guard[:, 92:94] = True
    alt = a.copy()
    alt[guard] = rng.random((guard.sum(), 3))
    stroke = {"points": [[501/923, .17], [501/923, .89]],
              "source": [108/923, .17], "radius": 14/924, "strength": 1.}
    s = {"hair_fill": [stroke]}
    b = hair_fill.apply_hair_fill(a, s, protected=guard)
    c = hair_fill.apply_hair_fill(alt, s, protected=guard)
    assert np.max(np.abs(a-b)) > .23
    np.testing.assert_array_equal(b[~guard], c[~guard])


def test_remap_blocks_even_a_minimal_bilinear_corner():
    mask = np.zeros((22, 180), bool)
    mask[12, 88] = True
    x, y = np.float32([[87.+1/32]]), np.float32([[11.+1/32]])
    assert hair_fill._remap_translated(mask, x, y).item() == 1/1024


def _finish(monkeypatch, rgb, mask, params):
    monkeypatch.setattr(hair_finish, "hair_weight", lambda *_: mask)
    doc = SimpleNamespace(height=rgb.shape[0], width=rgb.shape[1])
    return hair_finish.hair_finish(doc, rgb, recipe.validate_params(params), {}, lambda: None)


def test_strip_matches_full_filter_at_every_row_without_backdrop_bleed(monkeypatch):
    h, w = 3697, 152
    y, x = np.indices((h, w), dtype=np.float32)
    hair = .23+.10*np.sin(y/6.7)+.09*np.cos(x/4.2+y/5.52)
    rgb = np.repeat(hair[..., None], 3, axis=-1)
    mask = np.float32((x > 19) & (x < 131))
    mask[:, 20:31] *= np.linspace(.01, .99, 11)
    alt = rgb.copy()
    alt[mask == 0.] = 1.
    p = recipe.validate_params({"hair_gloss": 98, "hair_detail": 85, "hair_smooth": 90,
                                "hair_silver": 86, "hair_depth": 35})
    out = _finish(monkeypatch, rgb, mask, p)
    alternate = _finish(monkeypatch, alt, mask, p)
    full = hair_finish._band(rgb, p, None, max(h, w)/1800., mask)
    expected = rgb+(full-rgb)*mask[..., None]
    np.testing.assert_allclose(out, expected, atol=2e-6)
    np.testing.assert_array_equal(out[mask > 0], alternate[mask > 0])
    np.testing.assert_array_equal(out[mask == 0], rgb[mask == 0])


def test_white_thread_is_reduced_but_one_sided_rim_and_wide_highlight_survive(monkeypatch):
    a = np.full((196, 360, 3), .15, np.float32)
    a[:, 65] = .74
    a[:, 133:174] = .73
    a[:, 272:] = .92
    b = _finish(monkeypatch, a, np.ones(a.shape[:2], np.float32), {"hair_silver": 100})
    assert np.mean(a[:, 65]-b[:, 65]) > .2
    np.testing.assert_array_equal(a[:, 80:], b[:, 80:])


def _faces():
    return [dict(_face(x, .5, .24, i), bbox=[x-.12, .38, .24, .24], face_count=2)
            for i, x in enumerate((.26, .74))]


def test_secondary_person_and_alpha_are_always_protected(monkeypatch):
    one, two = _faces()
    st = recipe.validate_portrait_state({"face": one, "people": [{"face": two, "params": {}}]})
    alpha = np.ones((320, 530), np.float32)
    alpha[:26] = .91
    record = remember_faces(st, [one])
    assert len(record["faces"]) == 2
    union, status, ok = hair_edit_guard(alpha.shape, st)
    assert ok and status == "ok"
    expected, _ = face_protect_mask(alpha.shape, [one, two])
    np.testing.assert_array_equal(union, expected)
    monkeypatch.setattr(hair_finish, "semantic_mask", lambda *a, **kw: np.ones_like(alpha))
    m = hair_finish.hair_weight(SimpleNamespace(alpha=alpha), st)
    assert not np.any(m[expected > 0]) and not np.any(m[:26]) and np.any(m[26:])


@pytest.mark.parametrize("mode", ["new_shape", "other_person", "frame"])
def test_guided_preview_rejects_geometry_from_every_source(mode):
    one, two = _faces()
    params = {"v_face": 36.} if mode == "new_shape" else {}
    state = {"face": one, "people": [{"face": two, "params": {"v_face": 45.} if mode == "other_person" else {}}]}
    if mode == "frame":
        state["frame"] = {"mirror": True}
    doc = engine.Document("sample.png", _two_lines())
    with pytest.raises(ValueError, match="变形"):
        GuidedHairSession(doc, params, state, [one, two])

@pytest.mark.parametrize("case,n", [("continuous", 1), ("empty", 2), ("corner", 2), ("ambiguous", 3)])
def test_short_gap_needs_unique_supported_continuation(case, n):
    plane = np.full((60, 148), 192., np.float32)
    plane[30, 6:140] = 128.
    if case == "empty":
        plane[30, 59:64] = 192.
    def trace(a, b):
        return np.linspace(a, b, 30, dtype=np.float32), 53., 38., 2., .91
    first = trace([6, 30], [58, 30])
    end = [74, 55] if case == "corner" else [132, 30]
    traces = [first, trace([64, 30], end)]
    if case == "ambiguous":
        traces.append(trace([64, 32], [132, 42]))
    rows = list(hair_candidates._close_short_gaps(plane, traces, 4.))
    assert len(rows) == n
    if case == "continuous":
        assert len(rows[0][0]) == 60 and rows[0][1] == 112.


def test_directional_lustre_enhances_sheen_not_uniform_hair_lightening():
    from qingying import hair_colour
    h,w=180,240
    x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    broad=24.+15.*np.exp(-.5*((y-75.)/14.)**2)
    strands=2.1*np.cos(x*1.18)
    before=(broad+strands).astype(np.float32)
    lab=np.stack([before,np.full_like(before,7.),np.full_like(before,4.)],axis=2)
    mask=np.ones((h,w),np.float32)
    hair_colour._flow(lab,mask,1.,{"hair_lustre":75.})
    change=lab[...,0]-before
    assert np.mean(change[62:89,32:-32])>np.mean(change[135:160,32:-32])+1.0
    assert np.mean(change[135:160,32:-32])<1.3
    assert np.max(np.abs(lab[...,1]-7.))==0.


def test_cross_flow_removes_outlying_fibre_not_regular_parallel_hair():
    from qingying import hair_colour
    x,y=np.meshgrid(np.arange(240,dtype=np.float32),np.arange(180,dtype=np.float32))
    clean=32.+3.*np.cos(x*.85)+.6*np.sin(y*.06)
    fibre=20.*np.exp(-.5*((y-70.-.13*(x-120.))/.75)**2)
    original=clean+fibre
    lab=np.stack([original,original*0.+5.,original*0.+5.],axis=-1).astype(np.float32)
    mask=np.ones_like(original)
    hair_colour._flow(lab,mask,1.,{"hair_silk":80.,"hair_strand":90.})
    crossing=(fibre>12.)&(x>20)&(x<220)
    regular=(fibre<.01)&(x>20)&(x<220)
    assert np.mean(abs(lab[...,0][crossing]-clean[crossing]))<.60*np.mean(fibre[crossing])
    assert np.mean(abs(lab[...,0][regular]-clean[regular]))<.25
    np.testing.assert_array_equal(lab[...,1],5.)


def test_cross_flow_rejects_broad_reflection_and_uncertain_edges():
    from qingying import hair_colour
    x,y=np.meshgrid(np.arange(240,dtype=np.float32),np.arange(180,dtype=np.float32))
    clean=32.+3.*np.cos(x*.85)+.6*np.sin(y*.06)
    mask=np.ones_like(clean)
    # A broad actual reflection should not count as a transverse strand.
    broad=clean+24.*np.exp(-.5*((y-85.)/13.)**2)
    tx,ty,local=hair_colour._luma_guide(broad,1.)
    _,confidence=hair_colour._cross_flow(broad,mask,1.,tx,ty,local)
    assert np.max(confidence[70:100,24:-24])<.08
    thin=clean+20.*np.exp(-.5*((y-85.)/.75)**2)
    mask[:85,:]=0.
    tx,ty,local=hair_colour._luma_guide(thin,1.)
    _,confidence=hair_colour._cross_flow(thin,mask,1.,tx,ty,local)
    assert np.max(confidence[80:96,24:-24])==0.
