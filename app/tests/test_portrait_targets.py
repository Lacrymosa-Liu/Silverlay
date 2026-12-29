"""Validate actual landmark travel after the entire automatic proposal."""
from __future__ import annotations

import pytest

from qingying import analysis, beauty, face_contact, fit_face, geometry, treatments
from tests.portrait_benchmark import measure_field
from tests.test_face_adaptive_geometry import _face, _project
from tests.test_personal_fit import mesh
from tests.test_studio_portrait import _photo


def _solution(face, profile, level, **extra):
    stats = dict(mesh()[1], fit_direction=profile, **extra)
    treatment = treatments.get(profile)
    form = beauty.resolve("cover", treatment.suggestion)[1]
    return fit_face.fit(face, 472, 472, form, stats, level, treatment.morph)


@pytest.mark.parametrize("profile", [
    "f_polished", "f_soft", "f_glam", "f_business", "f_classic",
    "m_business", "m_pop", "m_defined", "m_classic", "m_fresh", "adaptive",
])
def test_growing_features_without_universal_taper_or_iris_stretch(profile):
    face = _face(.06)
    previous = dict(eyes=0., nose=0.)
    for level in (25, 74, 98):
        patch, info = _solution(face, profile, level)
        assert info["applied"]
        changes, field = _project(face, patch)
        assert previous["eyes"] < changes["eyes"] < 10.2
        assert previous["nose"] > changes["nose"] > -8.2
        assert abs(changes["mouth"]) < 3.1
        if level >= 74:
            assert changes["eyes"] > 2.5 and changes["nose"] < -2.0
        if profile.startswith("m_") or profile == "adaptive":
            assert changes["jaw"] > -2.55 and changes["upper"] > -1.45
        assert measure_field(face, field)["iris_strain_pct"] < 3.5
        previous = changes


def test_original_scale_is_preserved_when_shape_is_disabled():
    face = _face()
    for profile in ("m_pop", "adaptive", "f_polished"):
        patch, info = _solution(face, profile, 0)
        assert not info["applied"]
        assert not geometry.has_geometry(patch, {})


@pytest.mark.parametrize("intent", ["cover", "natural"])
@pytest.mark.parametrize("reliable", [True, False])
def test_auto_surface_cannot_replace_the_photographed_fit(monkeypatch, intent, reliable):
    face, doc = _face(), _photo(440)
    original = analysis._measure

    def measure(*args):
        result = original(*args)
        result[0].update(mesh()[1])
        result[0].update(eye_geometry_ok=reliable, eye_frame_risk=0. if reliable else .93,
                         cut_face=False, cut_mouth=False, cut_eyes=False, occluded_features=False)
        return result

    monkeypatch.setattr(analysis, "_measure", measure)
    monkeypatch.setattr(face_contact, "inspect", lambda *_: {})
    report = analysis.analyze_document(doc, {"face":face}, strength=96., intent=intent, shape=94.,
        subject="f_polished", look="signature", include_light=False, include_scene=False,
        include_hair=False, include_detail=False)
    proposal = report["patch"]
    if reliable:
        assert report["fit"]["applied"]
        assert report["fit"]["predicted_delta_pct"] == fit_face.predicted(face, 440, 440, {}, proposal)
    else:
        assert not report["fit"].get("applied")
        assert not any(proposal.get(k) for k in geometry.ALL_FACE_KEYS)


@pytest.mark.parametrize("profile", ["m_pop", "m_business", "m_defined", "m_classic", "m_fresh"])
def test_horizontal_emphasis_survives_the_solver_without_a_rounder_eye(profile):
    face = _face(.06)
    previous = None
    for level in (50, 74, 100):
        patch, info = _solution(face, profile, level)
        assert info["applied"]
        changes, field = _project(face, patch)
        assert changes["eyes"] > changes["lid"] > 0.
        assert measure_field(face, field)["iris_strain_pct"] < 2.
        if previous:
            assert changes["eyes"] > previous["eyes"] + .50
            assert changes["lid"] > previous["lid"] + .30
        previous = changes
    assert changes["eyes"] > 3.5
    assert changes["lid"] < 5.25


def test_following_a_look_and_neutral_choices_have_separate_eye_targets():
    for shape, direction in (("round", "f_soft"), ("wing", "f_glam"),
                             ("vline", "f_polished"), ("long", "f_business"),
                             ("oval", "f_classic")):
        assert fit_face._eye_targets("auto", shape, .74) == fit_face._eye_targets(direction, shape, .74)
        for key in ("adaptive", "neutral", "original", ""):
            assert fit_face._eye_targets(key, shape, .74) == (1., 1.)
    assert fit_face._eye_targets("m_pop", "vline", .74) != fit_face._eye_targets("f_polished", "vline", .74)


@pytest.mark.parametrize("profile", ["f_glam", "f_soft", "f_polished", "f_business", "f_classic", "m_pop"])
def test_common_range_has_a_smooth_transition_to_an_accessible_high_end(profile):
    # The target interpolates continuously as the slider is dragged.
    def target(gain):
        return [gain*v for v in fit_face._eye_targets(profile, "oval", gain)]

    old = target(0.)
    for step in range(1, 101):
        current = target(step/100)
        for a, b in zip(old, current):
            assert .004 < b-a < .022
        old = current
    assert all(a/b > 1.35 for a, b in zip(target(1.), target(.74)))
