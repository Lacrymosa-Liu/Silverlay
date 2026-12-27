"""Studio operations at the boundary of the editor, batch and stdio workflows."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import pytest

from qingying import engine,healing,local_masks,recipe,retouch,series_match
from qingying.mcp_server import EditorSession
from tests.test_mcp_server import StdioRPC


SAMPLES=Path(__file__).resolve().parents[2]/"samples"/"photos"


def group(y,*,area=.08,ab=(1.,2.),before=None,peak=None):
    def sample(value):
        return dict(y=value,area=area,peak=value+.03 if peak is None else peak,
                    chroma=ab,rgb=[value,value,value])
    return dict(before=sample(y if before is None else before),after=sample(y))


def test_white_match_considers_size_changes_and_tiny_specular_samples():
    ref=dict(white=group(.69,area=.028))
    full=recipe.default_params()
    a,r=series_match.fit(full,ref,dict(white=group(.79,area=.023)))
    b,t=series_match.fit(full,ref,dict(white=group(.79,area=.29)))
    assert 0<t["neutral_confidence"]<r["neutral_confidence"]<=1
    assert a["fabric_exposure"] < b["fabric_exposure"] < 0.
    assert a["exposure"] < b["exposure"] < 0.
    assert t["patch"]=={k:v for k,v in b.items() if v!=full[k]}
    assert full==recipe.default_params()
    x,_=series_match.fit(full,ref,dict(white=group(.79,area=.29)),strength=10)
    assert abs(x["fabric_exposure"])<=.09
    y,report=series_match.fit(full,ref,dict(white=group(.79,ab=(2.,-20.))))
    assert report["groups"]==[] and y==full


@pytest.mark.parametrize("strength",[0,1,40,91,100])
def test_match_preserves_origin_and_exposure_headroom(strength):
    ref=dict(skin=group(.78),white=group(.89))
    measured=dict(skin=group(.745,peak=.972),white=group(.79,peak=.978))
    original=deepcopy(measured)
    p=recipe.validate_params({"temperature":1.31415,"exposure":.026,
                              "subject_exposure":-.31,"complexion":17.})
    q,report=series_match.fit(p,ref,measured,strength=strength)
    assert original==measured and q==p and not report["patch"]


def test_scene_controls_independently_and_no_colour_matching_from_skin():
    ref={"skin":group(.68,before=.67),"background":group(.41)}
    source={"skin":group(.254,before=.25),"background":group(.31)}
    p=recipe.default_params()
    q,report=series_match.fit(p,ref,source)
    assert report["groups"]==["skin","background"]
    assert q["temperature"]==q["exposure"]==q["tint"]==0
    assert abs(q["subject_exposure"])<.018 and abs(q["complexion"])<.25
    q,report=series_match.fit(p,ref,source,scene=False)
    assert q==p and report["patch"]=={}
    q,report=series_match.fit(p,ref,{"background":group(.09),"skin":group(.60,ab=(35.,25.))})
    assert q==p and not report["groups"]


@pytest.mark.parametrize("strength",[-.01,100.01,None,False,"72",float("nan")])
def test_strength_rejected(strength):
    with pytest.raises(ValueError):
        series_match.fit({}, {}, {}, strength=strength)


def test_actual_correction_not_requested_offset_at_slider_limit():
    ref={"white":group(.8),"skin":group(.54)}
    other={"white":group(.73),"skin":group(.54)}
    p=recipe.validate_params({"exposure":recipe._RANGES["exposure"][1]})
    q,report=series_match.fit(p,ref,other)
    assert "exposure" not in report["patch"]
    assert q["subject_exposure"]==0 and q["complexion"]==0
    assert q["fabric_exposure"]>0 and q["exposure"]==p["exposure"]


def test_match_identity_does_not_round_manual_values():
    p=recipe.validate_params(dict(exposure=.033333,fabric_exposure=.012378,complexion=2.34171))
    sample={"skin":group(.57),"white":group(.75),"background":group(.48)}
    q,r=series_match.fit(p,sample,sample)
    assert q==p and r["patch"]=={}


def test_repair_estimates_a_true_donor_and_heals_on_a_light_gradient():
    y,x=np.mgrid[0:227,0:301].astype(np.float32)
    plane=.10+.32*(x/300.)+.04*(y/226.)
    good=np.stack((plane,plane*.94,plane*.95),axis=-1)
    rgb=good.copy()
    damaged=(x-150.)**2+(y-113.)**2<6**2
    rgb[damaged]=[.006,.005,.007]
    doc=engine.Document("",rgb)
    pos=[.5,.5]
    spot=healing.automatic_spot(doc,pos,.046,1.)
    assert spot["mode"]=="smart"
    assert np.linalg.norm((np.array(spot["source"])-pos)*[300.,226.])>2*.046*301
    assert healing.automatic_spot(doc,pos,.046,1.)==spot
    alt=healing.automatic_spot(doc,pos,.046,1.,[spot["source"]])
    assert alt["source"]!=spot["source"]
    state=recipe.validate_portrait_state({"spots":[spot]})
    edited=retouch.apply_retouch(rgb,state)
    assert abs(edited[damaged]-good[damaged]).max()<.003
    assert np.array_equal(edited[:85],good[:85]) and not np.shares_memory(rgb,edited)
    assert np.array_equal(retouch.apply_retouch(rgb,state),edited)


def test_repair_fit_resists_a_colour_outlier_on_the_boundary():
    y,x=np.mgrid[-40:41,-40:41].astype(np.float32)/40
    d=np.hypot(x,y)
    donor=np.full((*x.shape,3),.45,np.float32)
    target=donor+(.08+.08*x-.07*y)[...,None]
    target_copy=target.copy()
    target[(d<.72)|((d>.78)&(x<-.93))]=0.
    out=healing.adapt_patch(donor,target,d,x,y)
    assert np.max(np.abs((target_copy-out)[d<=.7]))<.008


def test_transparent_repair_does_not_reveal_hidden_colours():
    doc=engine.Document("",np.ones((400,500,3),np.float32),np.zeros((400,500),np.float32))
    with pytest.raises(ValueError,match="透明"):
        healing.automatic_spot(doc,[.5,.5],.02,.7)
    doc.alpha[190:211,240:261]=1.
    with pytest.raises(ValueError,match="纹理"):
        healing.find_source(doc,[.5,.5],.02)


@pytest.mark.parametrize("combine",("union","intersect","subtract"))
def test_luma_combination_then_refine_then_opacity_then_transparency(combine):
    rgb=np.zeros((121,181,3),np.float32)
    rgb[:,91:]=.8
    a=np.ones(rgb.shape[:2],np.float32)
    a[:8]=0.
    doc=engine.Document("",rgb,a)
    main=local_masks.new_mask("linear")
    main.update(inverse=True,feather=30)
    other=local_masks.new_mask("luma")
    other.update(feather=30,low=50,high=95)
    raw=local_masks.weight(doc,main)
    qualifier=local_masks.weight(doc,other)
    combined=dict(main,qualifier="luma",combine=combine,opacity=72.,low=50.,high=95.)
    expected={"union":np.maximum(raw,qualifier),"intersect":raw*qualifier,
              "subtract":raw*(1-qualifier)}[combine]
    actual=local_masks.weight(doc,local_masks.validate_masks([combined])[0])
    assert np.allclose(actual,expected*.72)
    combined["brushes"]=[dict(mode="add",radius=.08,points=[[.15,.22]]),
                          dict(mode="erase",radius=.12,points=[[.8,.8]]),
                          dict(mode="add",radius=.1,points=[[.56,.0]])]
    final=local_masks.weight(doc,local_masks.validate_masks([combined])[0])
    assert final[26,27]>.71 and final[96,144]<.01 and not final[:8].any()
    assert np.allclose(final[56],actual[56]) and np.array_equal(raw,local_masks.weight(doc,main))


def test_reject_invisible_hands_even_with_detected_joint_positions(monkeypatch):
    from qingying import hand_masks
    alpha=np.zeros((721,1025),np.float32)
    doc=engine.Document("",np.full((721,1025,3),.4,np.float32),alpha)
    monkeypatch.setattr(hand_masks,"detect",lambda d:[np.zeros((21,2))])
    def empty(d):
        assert d.width==640
        return np.zeros(d.rgb.shape[:2],np.float32)
    monkeypatch.setattr(hand_masks,"mask",empty)
    for layer in ({"kind":"hands"},{"kind":"radial","qualifier":"hands","combine":"subtract"}):
        with pytest.raises(ValueError,match="手部"):
            EditorSession.check_hand_selection(doc,{"masks":[layer]})


def test_reference_mcp_rejects_stale_or_incompatible_jobs(tmp_path):
    left,right=[tmp_path/f"片 {i}.jpg" for i in (1,2)]
    for src,dst in (("garden.jpg",left),("city.jpg",right)):
        shutil.copyfile(SAMPLES/src,dst)
    origin=tmp_path/"选片.qystudio"
    edit=tmp_path/"同组.qystudio"
    rpc=StdioRPC()
    try:
        rpc.initialize()
        rpc.structured("create_project",dict(path=str(origin),photos=[str(left),str(right)],expected_revision=0))
        start=origin.read_bytes()
        args=dict(path=str(origin),output_project=str(edit),indices=[1],expected_revision=0,
                  include_face=False,include_hair=False,include_detail=False,
                  reference_index=0,match_strength=82,look="per_photo")
        for bad in (dict(indices=[0]),dict(reference_index=2),dict(expected_revision=1),
                    dict(include_scene=False),dict(scope="shape"),dict(strength=0),
                    dict(result_selection=[]),dict(result_selection=[1,1]),dict(result_selection=[0,2])):
            rpc.call("develop_project",{**args,**bad},expect_error=True)
            assert not edit.exists() and origin.read_bytes()==start
        result=rpc.structured("develop_project",dict(args,result_selection=[0,1]))
        restored=rpc.structured("list_project",dict(path=str(edit)))
        assert all(r["selected"] for r in restored["photos"])
        assert not restored["photos"][0]["has_edits"]
        assert result["published"] and result["revision"]==0
        assert edit.exists() and origin.read_bytes()==start
        assert result["results"][0]["index"]==1
        saved=edit.read_bytes()
        rpc.call("develop_project",args,expect_error=True)
        assert edit.read_bytes()==saved
        left.write_bytes(right.read_bytes())
        next_file=tmp_path/"拒绝.qystudio"
        rpc.call("develop_project",dict(args,output_project=str(next_file)),expect_error=True)
        assert not next_file.exists() and origin.read_bytes()==start
    finally:
        rpc.close()
