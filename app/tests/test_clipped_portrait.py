"""A partially cropped head can still contain complete local features."""
import numpy as np
import pytest

from qingying import analysis, batch, face_contact, fit_face, geometry, segmentation
from tests.portrait_benchmark import measure_field
from tests.test_face_adaptive_geometry import _face, _project
from tests.test_studio_portrait import _photo
from tests.test_visible_portrait import _mask, _partial, _signals


def _crop(anchor):
    face = _face()
    xy = np.array(face["landmarks"])
    axis = int(anchor == 152)
    edge = 0. if anchor == 234 else 1.
    xy[:, axis] += edge - xy[anchor, axis]
    face["landmarks"] = xy.clip(0., 1.).tolist()
    return face


@pytest.mark.parametrize("anchor", (152, 234, 454))
def test_local_controls_can_work_without_the_full_jaw(anchor):
    face = _crop(anchor)
    stats = _signals(face, _mask("clear"))
    assert stats["cut_outline"] and not stats["shape_ok"]
    assert fit_face._frame(face, 471, 471) is None
    assert not fit_face.outline_eligible(stats) and "轮廓" in fit_face.caution(stats)
    assert not fit_face.outline(face, 471, 471, "vline", stats, 74)[1]["applied"]
    widths = []
    for amount in (25, 74, 98):
        patch, info = _partial(face, stats, amount)
        assert info["applied"] and info["partial"]
        from qingying.mix_ui import rationale
        assert "预计下颌宽" in " ".join(rationale({"fit": info}))
        assert "chin_length" not in info["predicted_delta_pct"]
        assert set(patch) == {"eye_size", "nose_width", "lip_size", "mouth_width"}
        d, field = _project(face, patch, 471)
        assert info["predicted_delta_pct"]["jaw"] == pytest.approx(d["jaw"], abs=.01)
        assert abs(d["jaw"]) < .01 and d["nose"] < -.5
        assert measure_field(face, field)["iris_strain_pct"] < .2
        widths.append(d["eyes"])
        y, x = np.mgrid[:471, :471]
        on_edge = (x < 2) | (x >= 469) | (y < 2) | (y >= 469)
        np.testing.assert_allclose(field[on_edge, :2] * 470, np.stack((x, y), axis=2)[on_edge], atol=.001)
    assert 0 < widths[0] < widths[1] < widths[2]


def test_incomplete_lip_field_suppressed_even_when_all_corners_are_inside():
    face = _crop(152)
    for index in (0, 17, 61, 291, 13, 14):
        face["landmarks"][index][1] += .105
    stats = _signals(face, _mask("clear"))
    patch, info = _partial(face, stats)
    assert info["partial"] and "eye_size" in patch
    assert "lip_size" not in patch and "mouth_width" not in patch
    reset, info = _partial(face, stats, 0)
    assert reset == dict.fromkeys(patch, 0.) and not info["applied"]


@pytest.mark.parametrize("flags", [
    {"cut_face": True}, {"cut_eyes": True}, {"cut_mouth": True},
    {"hand_unavailable": True}, {"yaw_proxy": .6}, {"roll_proxy": .44},
])
def test_eligibility_stays_strict_when_the_outline_is_missing(flags):
    face = _crop(454)
    stats = _signals(face, _mask("clear"), **flags)
    assert not _partial(face, stats)[1]["applied"]
    assert not _partial(face, _signals(face, _mask("unknown")))[1]["applied"]


def test_crop_does_not_reenable_eye_adjustment_on_a_fringe():
    face = _crop(152)
    stats = _signals(face, _mask("eye"))
    patch, _ = _partial(face, stats)
    assert "nose_width" in patch
    assert all(not k.startswith("eye") for k in patch)


def test_crop_autofit_and_reset_preserve_manual_contour(monkeypatch):
    doc, face = _photo(471), _crop(152)
    doc.source_hash = "e"*64
    stack = _mask("clear")
    stats = _signals(face, stack)
    original = analysis._measure

    def observe(*args):
        result = original(*args)
        result[0].update(stats)
        result[0].update(occluded_features=False, cut_eyes=False, cut_mouth=False, cut_face=False)
        return result

    monkeypatch.setattr(analysis, "_measure", observe)
    monkeypatch.setattr(segmentation, "_semantic", lambda *_: (stack, np.full((471, 471), .45, np.float32)))
    monkeypatch.setattr(face_contact, "inspect", lambda *_: face_contact.measure(face, 471, 471))
    options = dict(intent="cover", subject="f_polished", strength=92., face_preset="vline",
                   include_detail=False, include_light=False, include_scene=False, include_hair=False)
    start = dict(jaw_width=18., chin_width=-12., face_width=4.)
    p, s, report = batch.auto_pair(doc, start, {"face": face}, shape=74, **options)
    assert report["fit"]["partial"] and p["eye_size"] > 5.
    kept, _, _ = batch.auto_pair(doc, p, s, shape=0, **options)
    assert all(kept[k] == p[k] for k in geometry.ALL_FACE_KEYS)
    reset, _, _ = batch.auto_pair(doc, p, s, shape=0, scope="shape", **options)
    assert not reset["eye_size"]
    assert all(p[k] == reset[k] == v for k, v in start.items())


def test_no_local_fit_with_a_feature_anchor_out_of_bounds():
    face = _crop(454)
    for key in (33, 61, 263, 291):
        original = face["landmarks"][key][0]
        face["landmarks"][key][0] = 0.
        stats = _signals(face, _mask("clear"))
        assert not _partial(face, stats)[1]["applied"]
        face["landmarks"][key][0] = original
    face["landmarks"][1][0] = 1.01
    assert not _partial(face, _signals(face, _mask("clear")))[1]["applied"]
