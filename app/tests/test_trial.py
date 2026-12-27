"""Approval, ordering and image-space boundaries of desktop batch trials."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from qingying import batch,trial,recipe,engine,people,projection
from tests.test_adaptive_preset import target_faces


def items(tmp_path):
    return [batch.Item.from_pair(tmp_path/f'{i}/same.jpg',number=i+1) for i in range(5)]


def test_choices_are_per_path_exclusions_are_local_and_order_is_stable(tmp_path):
    rows=items(tmp_path)
    plan=trial.Plan(rows,{"intent":"cover","subject":"stored","shape":67})
    auto=plan.choice(rows[0])
    assert not auto.values
    person=auto.set("one","m_fresh",True)
    plan.configure(rows[1],person)
    assert plan.unready()=={rows[1].path}
    with pytest.raises(ValueError):
        plan.selection()
    assert not plan.review(rows[1],trial.Approval(auto,"a"*64,"b"*64))
    assert plan.review(rows[1],trial.Approval(person,"a"*64,"b"*64))
    plan.fail(rows[3],"Lost")
    assert plan.unready()=={rows[3].path}
    plan.include(rows[3],False)
    plan.include(rows[0],False)
    assert [row.number for row in plan.selection()]==[2,3,5]
    assert plan.selection()[0].sha256=="a"*64
    assert plan.selection()[1].sha256=="" and not rows[1].sha256
    opts={"automatic":plan.automatic,"approved":plan.approved(),"all_people":True}
    assert trial.options_for(rows[1].path,opts)["automatic"]["individual"]=={"one":("m_fresh",True)}
    assert "individual" not in trial.options_for(rows[4].path,opts)["automatic"]
    assert "individual" not in plan.automatic
    assert not plan.review(rows[1],trial.Approval(person,"c"*64,"d"*64))
    assert plan.unready()=={rows[1].path}
    plan.include(rows[1],False)
    assert not plan.approved()
    plan.include(rows[1],True)
    assert plan.unready()=={rows[1].path}


def test_changed_settings_or_changed_file_stop_processing(tmp_path,monkeypatch):
    path=tmp_path/"test.png"
    Image.new("RGB",(36,26)).save(path)
    item=batch.Item.from_pair(path)
    digest=engine.hash_file(path)
    choice=trial.Override()
    ok=trial.Approval(choice,digest,trial.signature(item))
    opts=dict(automatic={"intent":"balance","include_face":False},approved={item.path:ok})
    def analyze(doc,state,**kw):
        return {"patch":{},"warnings":[]}
    monkeypatch.setattr(batch,"analyze_document",analyze)
    cancel=lambda:False
    assert trial.develop(item,opts,cancel=cancel).updated.sha256==digest
    changed=replace(item,params={**item.params,"contrast":23.})
    with pytest.raises(ValueError,match="参数不同"):
        trial.develop(changed,opts,cancel=cancel)
    Image.new("RGB",(36,26),"#304050").save(path)
    with pytest.raises(ValueError,match="变化"):
        trial.develop(item,opts,cancel=cancel)
    with pytest.raises(engine.RenderCancelled):
        trial.proof(item,choice,opts,None,lambda:True)


def test_person_options_do_not_follow_detection_order(monkeypatch):
    def analyze(doc,state,**kw):
        return {"patch":{"subject_treatment":kw["subject"],"eye_detail":kw["shape"]},"warnings":[]}
    monkeypatch.setattr(batch,"analyze_document",analyze)
    faces=target_faces()
    tags=[batch.person_key(f) for f in faces]
    s=recipe.validate_portrait_state({"face":faces[0]})
    ch=trial.Override().set(tags[0],"f_polished",True).set(tags[2],"m_defined",False)
    config=ch.apply({"intent":"cover","all_people":True,"shape":78,"subject":"stored"})
    assert ch.for_face(tags[1],"stored")==("stored",False)
    for order in ([0,1,2],[2,1,0],[0,2,1]):
        p,t,report=batch.auto_pair(None,{},s,[faces[i] for i in order],**config)
        assert len(report["other_people"])==2
        entries=people.ordered_people(p,t)
        assert [r["params"]["subject_treatment"] for r in entries]==["f_polished","auto","m_defined"]
        assert [r["params"]["eye_detail"] for r in entries]==[0,78,78]
        assert not s.get("people")
    with pytest.raises(ValueError,match="人物位置已变化"):
        batch.auto_pair(None,{},s,faces[:2],**config)
    with pytest.raises(ValueError):
        ch.set(tags[2],"not_an_option",True)


@pytest.mark.parametrize("turns",range(4))
@pytest.mark.parametrize("mirror",[True,False])
def test_source_regions_obey_frame_orientation(tmp_path,turns,mirror):
    path=tmp_path/"grid.png"
    Image.new("RGB",(420,260)).save(path)
    doc=engine.load_document(path)
    frame={"turns":turns,"mirror":mirror,"bounds":[.04,.06,.97,.99],"angle":-1.7}
    item=batch.Item.from_pair(path,pair=({},{"frame":frame}))
    box=[.40,.26,.21,.34]
    project=projection.projector(doc,item.params,item.state)
    coords=projection.sampling_grid(420,260,project)
    assert trial._regions(doc,item,[{"bbox":box}])==(projection.visible_face(box,coords),)
    left,top,right,bottom=projection.visible_face(box,coords)
    assert 0<left<right<1 and 0<top<bottom<1
    assert projection.visible_face([-.65,0,.01,.9],coords) is None
    h,w=coords.shape[:2]
    x,y=coords[round(h*(top+bottom)*.5),round(w*(left+right)*.5),:2]
    assert np.allclose([x,y],[.505,.43],atol=.01)


def test_nested_settings_are_part_of_the_approval_even_with_identical_sliders(tmp_path):
    a=items(tmp_path)[0]
    b=replace(a,state={**a.state,"frame":{"turns":1,"mirror":True,"angle":3,"bounds":[.1,.1,.9,.92]}})
    assert trial.signature(a)!=trial.signature(b)
    assert trial.signature(a)==trial.signature(replace(a,path="/new-verified-source-path",number=314))
    assert trial.signature(b)==trial.signature(replace(b,params=dict(reversed(list(b.params.items())))))
