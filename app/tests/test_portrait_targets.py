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
