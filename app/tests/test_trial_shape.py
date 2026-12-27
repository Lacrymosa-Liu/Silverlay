"""The same batch recipe can have independent, bounded portrait exceptions."""
from __future__ import annotations
from dataclasses import replace
import os

from PIL import Image
import pytest

from qingying import batch,trial,people,recipe,display_color,engine
from tests.test_adaptive_preset import target_faces


def test_shape_choice_belongs_to_the_exact_landmarks_and_can_be_temporarily_disabled(monkeypatch):
    faces=target_faces()
    keys=[batch.person_key(f) for f in faces]
    old=recipe.validate_portrait_state({"face":faces[0]})
    group={"shape":74,"intent":"cover","face_preset":"follow","strength":92,"subject":"stored"}
    plain=trial.Override()
    mixed=(plain.sculpt(keys[2],"round",36).sculpt(keys[0],"long",65)
                .set(keys[0],"m_fresh",False).set(keys[2],"f_soft",True))
    assert not plain.values and not plain.proportions
    assert plain.proportions_for(keys[1],group)==("follow",74)
    assert mixed.proportions_for(keys[2],group)==("round",36)
    assert mixed.reset(keys[2]).for_face(keys[2],"stored")==("stored",False)
    assert mixed.clear_sculpt(keys[2]).for_face(keys[2],"stored")==("f_soft",True)

    def generate(doc,state,**opt):
        return {"patch":{"subject_treatment":opt["subject"],"eye_detail":opt["shape"]},
                "form":opt["face_preset"],"warnings":[]}
    monkeypatch.setattr(batch,"analyze_document",generate)
    for keep in [True,False]:
        change=mixed.set(keys[2],"f_soft",keep)
        cfg=change.apply(group)
        p,s,r=batch.auto_pair(None,{},old,list(reversed(faces)),all_people=True,**cfg)
        result=people.ordered_people(p,s)
        assert [(e["params"]["subject_treatment"],e["params"]["eye_detail"]) for e in result]==[
            ("m_fresh",65),("auto",74),("f_soft",0 if keep else 36)]
        assert {rep["form"] for rep in (r,*r["other_people"])}=={"round","long","follow"}
        assert r["form"]=="long"
        assert "individual" not in group and not old.get("people")
        assert cfg["individual_shape"][keys[2]]==("round",36)
    with pytest.raises(ValueError,match="人物位置已变化"):
        batch.auto_pair(None,{},old,faces[:2],all_people=True,**plain.sculpt(keys[2],"round",10).apply(group))
    with pytest.raises(ValueError,match="整组"):
        batch.auto_pair(None,{},old,faces,all_people=True,**mixed.apply({**group,"shape":0}))


@pytest.mark.parametrize("form,value",[
    ("none",38),("bad",44),(["round"],1),("round",-1),("oval",True),("strong",101),
    ("follow",float("nan")),("wing",float("inf")),("vline","65")])
def test_reject_bad_form_or_amount(form,value):
    with pytest.raises(ValueError):
        trial.Override().sculpt("face",form,value)


def test_warm_preview_locks_previous_source_before_approval(tmp_path):
    f=tmp_path/"shot.tif"
    Image.new("RGB",(45,26),"#9b5041").save(f)
    ts=f.stat()
    doc=batch.Item.from_pair(f)
    lane=trial.PreviewLane()
    profile=display_color.Profile()
    first=lane.open(doc,profile,"",lambda:False)
    assert lane.open(replace(doc,sha256=first.source_hash),profile,"",lambda:False) is first
    with pytest.raises(ValueError,match="重新关联"):
        lane.open(replace(doc,requires_relink=True),profile,"",lambda:False)
    with pytest.raises(engine.RenderCancelled):
        lane.open(doc,profile,"",lambda:True)
    with pytest.raises(ValueError,match="变化"):
        lane.open(replace(doc,sha256="c"*64),profile,"",lambda:False)
    Image.new("RGB",(45,26),"#7394b1").save(f)
    os.utime(f,ns=(ts.st_atime_ns,ts.st_mtime_ns))
    assert f.stat().st_size==ts.st_size
    with pytest.raises(ValueError,match="变化"):
        lane.open(doc,profile,"",lambda:False)


def test_two_trials_reject_same_name_lut_replaced_after_inspection(tmp_path,monkeypatch):
    path=tmp_path/"photo.png"
    Image.new("RGB",(118,76),"#A040BF").save(path)
    cube=tmp_path/"styles.cube"
    def swap(colour):
        cube.write_text("LUT_3D_SIZE 2\n"+(colour+"\n")*8)
    swap("1 0 0")
    timestamp=cube.stat()
    params={"lut_path":str(cube),"lut_amount":100}
    item=batch.Item.from_pair(path,pair=(params,{}))
    auto=dict(intent="balance",include_face=False,shape=0)
    monkeypatch.setattr(batch,"analyze_document",lambda *_a,**_kw:{"patch":{},"warnings":[]})
    lane=trial.PreviewLane()
    def proof():
        return trial.proof(item,trial.Override(),{"automatic":auto},display_color.Profile(),lambda:False,lane=lane)
    red=proof()
    assert red.approval.lut==engine.hash_file(cube)
    assert red.before.pixelColor(0,0).red()==255
    swap("0 1 0")
    os.utime(cube,ns=(timestamp.st_atime_ns,timestamp.st_mtime_ns))
    assert cube.stat().st_size==timestamp.st_size
    with pytest.raises(ValueError,match="LUT 已更换"):
        trial.develop(item,dict(automatic=auto,approved={item.path:red.approval}),cancel=lambda:False)
    green=proof()
    assert green.before.pixelColor(0,0).green()==255
    assert green.approval.settings==red.approval.settings and green.approval.lut!=red.approval.lut
    assert trial.signature(trial.develop(item,dict(automatic=auto,approved={item.path:green.approval}),
                                    cancel=lambda:False).updated)==green.approval.settings
