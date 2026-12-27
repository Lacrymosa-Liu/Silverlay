"""The six grooming choices edit photographed features, never the full grade."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import math

import numpy as np
import pytest

from qingying import analysis, beauty, engine, grooming, people, portrait, recipe


ORDER = ("groom_clear","groom_warm","groom_business","groom_slate","groom_fashion","groom_soft")
LIPS = {"lip_tint","lip_brighten","lip_saturation","lip_lines"}
EYES = {"eye_iris","eye_catchlight","eye_detail","brow_define",*beauty.EYE_KEYS}
NUMERIC = LIPS | EYES | {"blush"}
FACE = dict(eye_visibility_left=1.,eye_visibility_right=1.,eye_darkest=12.,
            lip_red=22.,lip_yellow=15.,lip_luma=44.,lip_density=26.,lip_offset=11.,
            skin=.53,red=11.,yellow=14.,width_proxy=250.,occlusion_hint=.0)


def test_public_catalog_and_distinct_directions():
    assert tuple(grooming.PALETTES)==tuple(grooming.TIPS)==ORDER
    assert len({v.name for v in grooming.PALETTES.values()})==6
    for name,entry in grooming.PALETTES.items():
        assert set(vars(entry))=={f.name for f in fields(beauty.Makeup)}
        assert grooming.TIPS[name] and not entry.rose
    paints=[grooming.patch(k,FACE,1.,standalone=True) for k in ORDER]
    assert len({tuple(sorted(p.items())) for p in paints})==6
    clear,warm,business,slate,fashion,soft=paints
    assert not any(clear[k] for k in LIPS | {"blush"})
    assert slate["brow_tone"]<business["brow_tone"]<clear["brow_tone"]<warm["brow_tone"]
    assert slate["brow_define"]>business["brow_define"]>clear["brow_define"]
    assert max(paints,key=lambda p:p["eye_shadow"]) is fashion
    assert max(paints,key=lambda p:p["blush"]) is soft
    assert max(paints,key=lambda p:p["lip_brighten"]) is soft


@pytest.mark.parametrize("name",ORDER)
def test_standalone_never_changes_grade_shape_manual_lighting_or_side_trims(name):
    p=recipe.validate_params(dict(temperature=8,exposure=.6,skin_smooth=42,skin_texture=19,
        skin_rose=8,nose_light=13,orbital_depth=16,edge_contour=24,face_key=-6,
        jaw_width=-14,eye_size=3,eye_liner_left=-7,brow_tone_right=13,
        lip_color="custom",lip_chroma=26,lip_hue=47,body_tone=9,eye_white=23))
    original=deepcopy(p)
    stats=deepcopy(FACE)
    def apply(key,base):
        paint=grooming.patch(key,stats,.87,standalone=True)
        assert set(paint)==NUMERIC | {"lip_color"}
        assert set(paint)<=set(people.PERSON_KEYS)
        return analysis.apply_suggestion(base,{"patch":paint,"scope":"makeup"})
    direct=apply(name,p)
    assert apply(name,apply("groom_fashion",p))==direct
    assert apply(name,direct)==direct
    assert all(v==direct[k] for k,v in original.items() if k not in NUMERIC | {"lip_color"})
    assert p==original and stats==FACE


@pytest.mark.parametrize("name",ORDER)
def test_zero_does_not_change_selector_and_contour_is_relative(name):
    for standalone in (True,False):
        expected=NUMERIC if standalone else NUMERIC | set(grooming.CONTOUR_KEYS)
        clear=grooming.patch(name,FACE,0,standalone=standalone)
        assert set(clear)==expected and not any(clear.values())
        half=grooming.patch(name,FACE,.5,standalone=standalone)
        full=grooming.patch(name,FACE,1.,standalone=standalone)
        assert set(full)==expected | {"lip_color"}
        for key in expected:
            assert half[key]==pytest.approx(.5*full[key])
        if standalone:
            recipe.validate_params(full)
        else:
            assert all(abs(full[k])<=28 for k in grooming.CONTOUR_KEYS)
    assert grooming.eye_patch(name,.5)==pytest.approx(
        {k:.5*v for k,v in grooming.eye_patch(name,1.).items()})


@pytest.mark.parametrize("risk",[
    dict(eye_visibility_left=0,eye_visibility_right=0),dict(eye_frame_risk=.9),
    dict(cut_eyes=True),dict(hand_eyes=.75)])
def test_spectacles_or_closed_eyes_do_not_suppress_a_visible_mouth(risk):
    for name in ORDER:
        params=grooming.patch(name,{**FACE,**risk},1.)
        assert not any(params[k] for k in EYES | {"orbital_depth"})
        if name!="groom_clear":
            assert params["lip_tint"]>0


def test_occlusion_guards_and_bare_lip_protect_the_right_features():
    for name in ORDER:
        for condition in ("cut_mouth","hand_lips"):
            stats={**FACE,condition:1.}
            p=grooming.patch(name,stats,1.,standalone=True)
            analysis._protect_gaze(p,stats)
            assert "lip_color" not in p and all(not p[k] for k in LIPS)
            assert p["brow_define"]>0
        for condition in ("cut_face","occluded_features"):
            p=grooming.patch(name,{**FACE,condition:True},1.)
            assert not any(v for k,v in p.items() if k!="lip_color")
        mono=grooming.patch(name,{**FACE,"chroma_high":.4,"lip_density":.05},1.)
        assert all(mono[k]==0 for k in ("blush","eye_shadow","brow_tone",*LIPS))
        assert mono["brow_define"]>0


def test_color_shift_and_density_are_adapted_to_the_local_photo():
    def palette(**kw):
        return grooming.patch("groom_warm",{**FACE,**kw},1.,standalone=True)
    mid=palette()
    assert palette(lip_red=11.,lip_yellow=9.)["lip_tint"]<mid["lip_tint"]
    assert palette(lip_luma=55.)["lip_brighten"]<mid["lip_brighten"]
    # A highly pigmented red lip and an intermediate case from the same
    # family of measurements should receive progressively less new colour.
    medium=palette(lip_red=38.,lip_yellow=18.,lip_density=42.,lip_offset=27.)
    rich=palette(lip_red=59.,lip_yellow=30.,lip_density=66.,lip_offset=48.)
    assert rich["lip_tint"]<.18*mid["lip_tint"]<medium["lip_tint"]<mid["lip_tint"]
    assert palette(lip_offset=-2.,lip_luma=8.)["lip_tint"]==0
    assert palette(colour_lighting=1.)["lip_tint"]<.2*mid["lip_tint"]
    assert palette(red=22.)["blush"]<.25*mid["blush"]
    assert palette(brow_contrast=42.,brow_density=.74)["brow_tail"]<.7*mid["brow_tail"]
    assert palette(brow_contrast=42.,brow_density=.74)["brow_define"]<.7*mid["brow_define"]
    soft=grooming.patch("groom_fashion",FACE,1.)
    hard=grooming.patch("groom_fashion",{**FACE,"hard_side_light":1.,"contour_contact":1.},1.)
    assert hard["edge_contour"]==0 and 0<hard["nose_light"]<soft["nose_light"]


def test_local_brow_sampling_is_bounded_and_does_not_consume_a_dark_key_as_hair():
    lab=np.zeros((130,240,3),np.float32)
    lab[:,:120,0]=74
    lab[:,120:,0]=42
    points=np.zeros((478,2),np.float32)
    for start,ids in ((25,portrait._LEFT_BROW),(145,portrait._RIGHT_BROW)):
        for i in range(5):
            points[ids[i]]=(start+15*i,53)
            points[ids[9-i]]=(start+15*i,62)
    measured=grooming.brow_measure(lab,points)
    assert measured=={"brow_density":0.,"brow_contrast":0.}
    lab[53:63,:,0]*=.26
    original=points.copy(),lab.copy()
    measured=grooming.brow_measure(lab,points)
    assert measured["brow_density"]>.90 and measured["brow_contrast"]>32
    np.testing.assert_array_equal(points,original[0])
    np.testing.assert_array_equal(lab,original[1])
    assert not grooming.brow_measure(lab,points-500)
    assert not grooming.brow_measure(lab,points[:10])


@pytest.mark.parametrize("value",[-.01,1.01,True,None,"1",math.nan,math.inf])
def test_strength_validation(value):
    with pytest.raises(ValueError):
        grooming.patch("groom_slate",FACE,value)
    with pytest.raises(ValueError):
        grooming.eye_patch("groom_slate",value)


def test_invalid_palette_is_rejected():
    with pytest.raises(ValueError):
        grooming.patch("other",FACE,.5)


def test_six_requested_palettes_reach_the_same_standalone_measurements():
    for name in ORDER:
        assert beauty.PALETTES[name]==grooming.PALETTES[name]
        assert beauty.eye_patch(name,.72)==grooming.eye_patch(name,.72)
        assert beauty.makeup_patch(name,FACE,72.)==grooming.patch(name,FACE,.72,standalone=True)
        report={"scope":"full","patch":grooming.patch(name,FACE,.72,standalone=True)}
        guarded=analysis.respect_pins({"lip_color":"original"},report)
        assert not (set(guarded["patch"]) & (LIPS | {"lip_color"}))
        assert LIPS<=set(report["patch"])


def test_unlocated_sample_never_receives_grooming_controls():
    doc=engine.Document("unlocated.png",np.full((144,196,3),.28,np.float32))
    for name in ORDER:
        report=analysis.analyze_document(doc,scope="makeup",intent="cover",makeup=name)
        assert report["patch"]=={} and report["warnings"]
        assert not report["measurements"]["portrait_available"]
