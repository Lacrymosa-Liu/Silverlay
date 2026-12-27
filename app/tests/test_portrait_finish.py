"""Source feature retention, side lighting, portrait intent and compatibility."""
from __future__ import annotations
import cv2
import numpy as np
import pytest

from qingying import analysis,beauty_marks,engine,recipe,sync,treatments
from qingying.preview_cache import PreviewCache
from tests.test_studio_portrait import _face


def picture():
    t=np.full((608,608,3),(.69,.49,.41),np.float32)
    cv2.circle(t,(230,345),3,(.42,.29,.25),-1)
    cv2.circle(t,(365,356),3,(.73,.28,.27),-1)
    cv2.line(t,(395,348),(405,420),(.13,.09,.07),2)
    return engine.Document("probe",engine.srgb_to_linear(t))


EDIT=dict(skin_blemish=92.,skin_dark_spots=70.,skin_smooth=62.,skin_red_spots=82.,skin_algorithm_version=3)


def test_protect_only_the_real_dark_detail_and_leave_red_repair_active():
    d=picture()
    face=_face()
    marks=beauty_marks.detect(d,face)
    assert len(marks)==1 and marks[0].confidence>.9
    assert abs(marks[0].x*607-230)<.5 and abs(marks[0].y*607-345)<.5
    assert beauty_marks.detect(engine.prepare_preview(d,202),face)==marks
    assert not beauty_marks.detect(d,None)
    state=dict(face=face)
    cache=PreviewCache()
    before=engine.render(d,{})
    actual=engine.render(d,dict(mark_guard=100.),portrait_state=state)
    np.testing.assert_array_equal(actual,before)
    trials=[engine.render_with_alpha(d,dict(**EDIT,mark_guard=v),portrait_state=state,cache=cache)[0]
            for v in (0.,50.,100.,0.)]
    a,m,b,replayed=trials
    np.testing.assert_array_equal(a,replayed)
    np.testing.assert_allclose(m,.5*(a+b),atol=1e-6)
    assert np.max(abs(b[345,230]-before[345,230]))<.01
    assert np.mean(abs(a[345,230]-before[345,230]))>.12
    assert b[356,365,1]-before[356,365,1]>.09
    change=(a!=b).any(axis=-1)
    assert change.sum()<210
    change[333:357,218:242]=False
    assert not change.any()
    assert np.array_equal(d.rgb,picture().rgb)


def test_guard_obeys_manual_mask_and_can_be_overridden_by_a_heal():
    doc=picture()
    mask=np.ones((608,608),np.float32)
    mask[337:353,222:238]=0.
    face=_face()
    values=dict(**EDIT,mark_guard=100.)
    before=engine.render(doc,{})
    state={"face":face}
    erased=engine.render(doc,values,portrait_mask=mask,portrait_state=state)
    np.testing.assert_array_equal(erased[mask==0],before[mask==0])
    state["spots"]=[dict(target=[230/607,345/607],source=[.41,.60],
                         mode="smart",radius=.017,strength=1.)]
    healed=engine.render(doc,values,portrait_state=state)
    assert healed[345,230,0]>before[345,230,0]+.18


def test_old_preset_does_not_disable_protection_when_field_is_absent():
    p=sync.make_preset("以前的肤质",{"skin_smooth":40.},["skin"])
    assert "mark_guard" in p["values"]
    del p["values"]["mark_guard"]
    saved=sync.validate_preset(p)
    assert "mark_guard" not in saved["values"]
    q,_,_=sync.apply_preset({"mark_guard":78.},{"face":_face()},saved)
    assert q["mark_guard"]==78. and q["skin_smooth"]==40.
    del p["values"]["skin_even"]
    with pytest.raises(ValueError):
        sync.validate_preset(p)


def test_existing_key_and_original_lip_remain_editable():
    current=recipe.validate_params({"face_key":-14.2,"lip_color":"original"})
    report={"scope":"full","patch":{"face_key":23.,"lip_color":"berry","lip_tint":68.,
                                      "face_fill":25.,"lip_saturation":42.}}
    pinned=analysis.respect_pins(current,report)
    assert report["patch"]["face_key"]==23
    assert pinned["patch"]=={"face_fill":25.}
    q=analysis.apply_suggestion(current,report)
    assert q["face_key"]==-14.2 and q["lip_color"]=="original" and q["face_fill"]==25.
    changed=analysis.apply_suggestion(q,{"scope":"makeup","patch":{"lip_color":"berry"}})
    assert changed["lip_color"]=="berry"


def finish(key,**m):
    p=dict(face_fill=3.,skin_blemish=35.,skin_shine=48.,skin_red_spots=60.,midface_volume=8.,
           face_highlight=24.,orbital_depth=88.,brow_define=70.,skin_sculpt=69.,under_eye=20.,
           skin_texture=35.,skin_smooth=42.,skin_uniform=56.,skin_even=55.,complexion=3.,
           subject_exposure=.03,nose_light=12.)
    original=p.copy()
    stats=dict(width_proxy=258.,skin=.38,skin_peak=.61,key_difference=-24.,red_points=.032)
    stats.update(m)
    treatments.refine_light(p,stats,key,92)
    return p,original


def test_directional_fill_follows_the_dim_side_without_normalizing_skin():
    a,b=finish("m_business")
    mirrored,_=finish("m_business",key_difference=24.)
    assert a["face_key"]>12. and a["face_key"]==-mirrored["face_key"]
    assert a["face_fill"]>b["face_fill"]+12. and a["skin_red_spots"]>b["skin_red_spots"]
    dark,base=finish("m_business",skin=.24,skin_peak=.34,key_difference=1.5)
    assert dark==base
    multiple,_=finish("m_business",multiple_faces=True)
    assert multiple["complexion"]==b["complexion"] and multiple["subject_exposure"]==b["subject_exposure"]
    assert multiple["face_key"]==a["face_key"]
    rims,_=finish("m_business",eye_frame_risk=.92,tear_trough=19.)
    assert rims["orbital_depth"]==b["orbital_depth"]


def test_body_and_texture_use_distinct_evidence():
    side,base=finish("m_defined",tear_trough=14.,micro_noise=.55)
    assert side["orbital_depth"]<base["orbital_depth"]*.6 and side["skin_texture"]<base["skin_texture"]
    assert side["under_eye"]>base["under_eye"] and side["skin_smooth"]==base["skin_smooth"]
    clean,_=finish("m_pop",uneven=.01,skin=.62)
    uneven,_=finish("m_pop",uneven=.03,skin=.62)
    assert clean["skin_smooth"]<uneven["skin_smooth"]*.6
    assert clean["skin_even"]<uneven["skin_even"]*.7


@pytest.mark.parametrize("condition",[{"cut_eyes":True},{"width_proxy":65.},{"occluded_features":True},
                                      {"colour_lighting":.97},{"face_overexposed":.54}])
def test_no_new_fill_when_unsafe(condition):
    for k in ("m_business","m_defined","m_pop"):
        p,original=finish(k,hard_side_light=.95,tear_trough=24.,**condition)
        assert p==original
