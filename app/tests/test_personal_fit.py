"""Measurement, preservation, controller and repeatability checks."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
import pytest

from qingying import (analysis,batch,beauty,commercial,engine,face_contact,fit_face,geometry,
                      people,portrait_meter,recipe,series_match,sync,texture_meter,treatments)
from qingying.mix import Mix
from tests.test_studio_portrait import _face,_photo

ROOT=Path(__file__).resolve().parents[2]


def mesh():
    f=_face()
    for key,xy in {1:(.5,.59),2:(.5,.615),98:(.425,.59),327:(.575,.59),
                   193:(.469,.50),417:(.531,.50)}.items():
        f["landmarks"][key]=list(xy)
    stats=dict(occlusion_hint=0.,shape_ok=True,roll_proxy=0.,yaw_proxy=0.,width_proxy=225.,
               face_ratio=1.31,eye_ratio=.25,jaw_ratio=.86,lower_ratio=.34,nose_ratio=.25,
               mouth_ratio=.433,smile_gap=.09)
    return f,stats


@pytest.mark.parametrize("form",list(beauty.SHAPES))
@pytest.mark.parametrize("amount",[25.,74.,100.])
def test_combined_proportions_stay_bounded_and_one_repeat_is_exact(form,amount):
    face,stats=mesh()
    snapshot=deepcopy(face)
    patch,summary=fit_face.fit(face,452,452,form,stats,amount)
    assert summary["applied"] and face==snapshot
    assert set(patch)==set(beauty.SHAPE_KEYS)
    assert recipe.validate_params(patch)
    assert (patch,summary)==fit_face.fit(face,452,452,form,stats,amount)
    shifts=summary["predicted_delta_pct"]
    assert abs(shifts["mouth"])<3.3 and abs(shifts["jaw"])<9.6 and abs(shifts["lid"])<12.
    assert fit_face.predicted(face,452,452,{},patch)==shifts
    y,x=np.mgrid[:452,:452].astype(np.float32)
    grid=np.dstack((x,y,x*0.))
    raster,_=geometry.apply_geometry(grid,face,patch)
    assert np.mean(abs(grid-raster))>.008
    assert np.array_equal(grid[[0,-1]],raster[[0,-1]])


def test_individual_basis_and_regularized_joint_response():
    f,s=mesh()
    p,old=fit_face.fit(f,450,450,"vline",s,85)
    q=deepcopy(f)
    for a,b in [(172,397),(136,365),(176,400),(148,377)]:
        q["landmarks"][a][0]+=.046
        q["landmarks"][b][0]-=.046
    now,info=fit_face.fit(q,450,450,"vline",s,85)
    assert p!=now
    assert old["predicted_delta_pct"]["jaw"]<info["predicted_delta_pct"]["jaw"]
    _,guard=fit_face.fit(f,450,450,"vline",{**s,"hand_jaw":1.,"contour_contact":1.},85.)
    assert "contact" in guard["limited"]
    assert abs(guard["predicted_delta_pct"]["jaw"])<1.
    assert fit_face.fit(f,450,450,"vline",{**s,"shape_ok":False},85)[0]=={}


def test_explicit_outline_and_closed_eye_protection():
    face,stats=mesh()
    stats.update(eye_geometry_ok=False,eye_visibility_left=0.,eye_visibility_right=0.,eye_frame_risk=.93)
    p,m=fit_face.outline(face,563,563,"vline",stats,93.)
    assert set(p)==set(fit_face.OUTLINE_KEYS) and m["applied"] and p["v_face"]>0
    y,x=np.mgrid[:563,:563].astype(np.float32)
    image=np.dstack((x,y,x+y))
    result,_=geometry.apply_geometry(image,face,p)
    assert np.array_equal(image[:278],result[:278])
    assert abs(result[300:]-image[300:]).max()>1.
    stats["hand_jaw"]=.91
    assert not fit_face.outline(face,563,563,"vline",stats,90.)[1]["applied"]
    proposed=dict(eye_liner=92.,lower_lid_light=62.,eye_brighten=63.,lip_tint=22.)
    analysis._protect_gaze(proposed,stats)
    assert proposed==dict(eye_liner=0.,lower_lid_light=0.,eye_brighten=0.,lip_tint=22.)


def test_visible_hand_geometry_and_anonymous_subjects():
    face,s=mesh()
    pt=np.array(face["landmarks"][172])
    finger=np.stack([pt+np.array([-.04,.11]) for _ in range(21)])
    finger[5]=pt+[-.06,0.]
    finger[17]=pt+[.04,.08]
    finger[8]=pt
    result=face_contact.measure(face,700,700,[finger])
    assert result["finger_left"]>.75 and result["finger_right"]==0.
    assert result["hand_jaw"]>.72 and result["hand_eyes"]==0
    face_contact.adapt(s,result)
    assert s["contour_contact"]==result["hand_jaw"]
    assert face_contact.measure(face,700,700,[])["hand_jaw"]==0.


@pytest.mark.parametrize("key",list(treatments.APPROACHES))
def test_profiles_are_explicit_and_editable_and_do_not_inject_filters(key,monkeypatch):
    from qingying import hand_masks
    monkeypatch.setattr(hand_masks,"detect",lambda _doc:[])
    monkeypatch.setattr(face_contact,"inspect",lambda *args:{})
    face,_=mesh()
    doc=_photo(396)
    obj=recipe.validate_params({"temperature":13,"vignette":14,"subject_treatment":key})
    opts=dict(intent="cover",look="per_photo",strength=91,shape=77,include_light=False,
              include_detail=False,include_scene=False,include_hair=False)
    out,s,report=batch.auto_pair(doc,obj,{"face":face},**opts)
    assert out["subject_treatment"]==key
    assert report["subject"]==key
    assert out["temperature"]==13 and out["vignette"]==14
    assert not out["film_enabled"] and out["filter_style"]=="none"
    assert not (set(report["patch"])-set(people.PERSON_KEYS))
    if treatments.get(key).palette=="none":
        assert not out["lip_tint"] and not out["eye_shadow"]
    again,_,_=batch.auto_pair(doc,out,s,**opts)
    assert again==out
    assert batch.auto_pair(doc,out,s,**{**opts,"strength":0})[0]==out
    assert recipe.validate_params({**out,"skin_brighten":27.})["skin_brighten"]==27.


@pytest.mark.parametrize("invalid",["",None,2,{},["auto"],"unknown","stored"])
def test_profile_schema_rejects_unavailable_keys(invalid):
    with pytest.raises(ValueError):
        recipe.validate_params({"subject_treatment":invalid})
    assert set(recipe.parameter_schema()["properties"]["subject_treatment"]["enum"])==set(treatments.APPROACHES)


def test_treatment_is_face_local_and_fixed_sync_cannot_overwrite(tmp_path,monkeypatch):
    a,b=_face(.25,.5,.35,2),_face(.75,.5,.35,2)
    p={"subject_treatment":"f_soft"}
    s={"face":a,"people":[{"face":b,"params":{"subject_treatment":"m_business"}}]}
    doc=_photo(440)
    doc.path=str(tmp_path/"photo.png")
    doc.source_hash="8"*64
    u,v=people.select_person(p,s,b)
    assert u["subject_treatment"]=="m_business"
    restored,r=people.select_person(u,v,a)
    assert restored["subject_treatment"]=="f_soft" and r["people"][0]["params"]["subject_treatment"]=="m_business"
    trans=sync.make_preset("grading",{},list(sync.GROUPS))
    assert "subject_treatment" not in trans["values"]
    one,m,_=sync.apply_preset(restored,r,trans,[a,b],all_people=True)
    assert one["subject_treatment"]=="f_soft" and m["people"][0]["params"]["subject_treatment"]=="m_business"
    monkeypatch.setattr(face_contact,"inspect",lambda *_:{})
    out,state,report=batch.auto_pair(doc,p,s,[a,b],all_people=True,intent="cover",look="per_photo",
        include_scene=False,subject="f_glam")
    assert out["subject_treatment"]=="f_glam"
    assert state["people"][0]["params"]["subject_treatment"]=="m_business"
    assert report["direction"]["look"]=="velvet"
    assert report["other_people"][0]["direction"]["look"]=="men_business"
    assert report["other_people"][0]["subject"]=="m_business"
    assert report["other_people"][0]["style_route"]["family"]=="men"
    assert json.loads(recipe.recipe_bytes(doc,{"subject_treatment":"f_soft"}))["version"]==5
    legacy=json.loads(recipe.recipe_bytes(doc,{}))
    assert legacy["version"]==4 and "subject_treatment" not in legacy["params"]


def test_no_face_leaves_all_personal_knowledge_unchanged():
    doc=_photo()
    p,s,report=batch.auto_pair(doc,{},None,intent="cover",subject="f_soft",include_scene=False,
                              include_hair=False,include_light=False,include_detail=False)
    assert p==recipe.default_params() and report["patch"]=={} and report["warnings"]
    assert not s["face"]


def test_mix_replays_without_drift():
    changes={"lip_tint":51,"lip_color":"berry","skin_smooth":77,"nose_light":70,
             "v_face":54,"exposure":.48,"vibrance":19,"body_tone":-3}
    before,after=recipe.validate_params(dict(eye_tilt=22.,nose_light=8.,exposure=.05)),recipe.validate_params(
        {**changes,"eye_tilt":22.})
    m=Mix(before,after,{"patch":changes})
    assert m.resolve()==after
    m.set("face",.0)
    m.set("model",115)
    m.set("cosmetics",0)
    p=m.resolve()
    assert p["eye_tilt"]==22. and p["v_face"]==0 and p["skin_smooth"]==77
    assert p["lip_color"]=="nude" and p["lip_tint"]==0
    assert p["nose_light"]==79.3
    with pytest.raises(ValueError):
        m.set("face",105)
    for group in m.groups:
        m.set(group,100)
    assert m.resolve()==after


def test_preserve_texture_keeps_red_correction_available():
    signals=dict(dot_density=148.,warm_dots=101.,mid_dots=31.,red_dots=0.)
    m=texture_meter.profile(signals)
    assert m["repeated_texture"]>.9 and m["light_pattern"]==0.
    p=dict(skin_detail=62.,skin_uniform=72.,skin_dark_spots=62.,skin_red_spots=83.,freckle_guard=52.)
    texture_meter.preserve(p,{**signals,**m})
    assert p["skin_dark_spots"]<2. and p["skin_uniform"]<24. and p["skin_detail"]>91
    q={"skin_red_spots":92.}
    texture_meter.preserve(q,{**signals,**m,"red_dots":14.})
    assert q["skin_red_spots"]==92.


def test_moderate_pigment_and_high_key_do_not_change_manual_edits():
    p=dict(lip_tint=56.,lip_saturation=46.,exposure=-.31,bg_exposure=-.23,vignette=12.)
    orig=p.copy()
    portrait_meter.respect_light(p,{"lip_density":48.,"lip_offset":30.},makeup="defined",recommended=True)
    assert p["lip_saturation"]<6 and p["lip_tint"]<17.
    portrait_meter.respect_source(p,None,dict(white_fabric=.82,fabric_area=.25,bg_median=.59,bg_area=.6),
                     intent="cover",median=.62,bright=.97,vivid=.1,makeup="defined")
    assert p["exposure"]>-.03 and p["bg_exposure"]>-.045 and p["vignette"]<2.
    assert recipe.validate_params(orig)["exposure"]==-.31


def test_unscaled_reference_is_stable_across_import_paths(tmp_path):
    from qingying.model_runtime import analysis_image
    rng=np.random.default_rng(68)
    path=tmp_path/"genuine.jpeg"
    Image.fromarray(rng.integers(0,256,(830,2210,3),dtype=np.uint8)).save(path,quality=94)
    desktop=engine.load_document(path)
    proxy=engine.load_proxy(path,1800)
    small=engine.prepare_preview(proxy,424)
    for edge in (1280,960,896):
        assert np.array_equal(analysis_image(desktop,edge),analysis_image(small,edge))
    assert proxy.metadata["preview_only"] and proxy.width==1800
