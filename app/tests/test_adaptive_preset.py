"""Adaptive presets cannot transfer a source face or reapply tweaks on top of themselves."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from qingying import adaptive_preset, batch, engine, local_masks, recipe, sync
from qingying.dialogs import Groups
from qingying.preset_library import PresetLibrary, subset
from tests.test_library_review import app, paths, studio, settle
from tests.test_mcp_server import rpc
from tests.test_portrait_features import synthetic_face
from tests.test_preset_library import browsing

POLICY={"look":"signature","strength":78.,"shape":67.,"makeup":"soft","makeup_strength":64.}


def preset(groups=("skin","features","shape","light"),**opts):
    return sync.make_preset("同一方向",{"skin_smooth":87.,"eye_size":65.,"v_face":71.,
                      "subject_treatment":"f_glam","exposure":.55},groups,strategy=POLICY,**opts)


def target_faces():
    result=[]
    for left in (.05,.39,.73):
        entry=synthetic_face()
        entry["bbox"]=[left,.22,.22,.48]
        entry["landmarks"]=[[left+x*.22,.22+y*.48] for x,y in entry["landmarks"]]
        entry["face_count"]=3
        result.append(entry)
    return result


@pytest.fixture
def measure(monkeypatch):
    calls=[]
    def auto(doc,p,s,*,subject,**options):
        assert subject=="stored" and options["include_face"]
        x=s["face"]["bbox"][0]
        calls.append((x,p["subject_treatment"],doc,options))
        patch=dict(skin_smooth=21.+10*x,eye_size=16.-20*x,lip_color="berry",lip_tint=12.,
                   skin_detail=80.,eye_detail=24.,exposure=-1.,subject_treatment="f_glam",
                   body_tone=15.,hair_gloss=11.,skin_dark_spots=0.)
        stats={"portrait_available":True,"shape_ok":x<.60,"occluded_features":x>.60}
        return {**p,**patch},s,dict(patch=patch,measurements=stats,fit={"applied":x<.60})
    monkeypatch.setattr(batch,"auto_pair",auto)
    return calls


def test_v2_keeps_strategy_only_for_people_and_slices_groups(tmp_path):
    source={"skin_smooth":24.,"v_face":18.,"exposure":.4,"subject_treatment":"f_business",
            "eye_size_left":8.,"contrast":2.,"lip_color":"berry"}
    policy={**POLICY,"include_light":True}
    p=sync.make_preset("方向",source,["light","skin","shape","features"],
                       strategy=policy,baseline={"skin_smooth":19.,"v_face":21.})
    assert p["version"]==2 and p["strategy"]["look"]=="signature"
    assert p["adjustments"]=={"skin_smooth":5.,"v_face":-3.}
    assert set(p["values"])==set(sync.group_keys(["light"]))
    data=sync.save_preset(tmp_path,p)
    contents=data.read_text("utf-8")
    assert all(k not in contents for k in ("landmarks","subject_treatment","f_business","eye_size_left"))
    assert sync.load_preset(data)==p
    light=subset(p,["light"])
    assert light==sync.make_preset("方向",source,["light"])
    skin=subset(p,["skin"])
    assert skin["values"]=={} and skin["adjustments"]=={"skin_smooth":5.}
    assert subset(p,["features"])["adjustments"]=={}
    assert sync.validate_preset(skin)==skin
    assert sync.make_preset("固定",source,["shape"])["values"]["v_face"]==18.


@pytest.mark.parametrize(("key","value"),[
    ("subject","m_business"),("landmarks",[]),("subject_treatment","original"),
    ("scope","all"),("look","made-up"),("intent","balance"),("face_preset","mirror"),
    ("makeup","red"),("shape",101),("shape",False),("include_detail",1),
    ("strength",0),("makeup_strength",float("nan"))])
def test_strategy_schema_is_strict(key,value):
    p=preset()
    p["strategy"][key]=value
    with pytest.raises(ValueError):
        sync.validate_preset(p)


@pytest.mark.parametrize("changes",[{"skin_smooth_left":1},{"face":5},{"lip_color":"rose"},
                                      {"subject_treatment":"f_soft"},{"exposure":.1},{"unknown":3},
                                      {"eye_size":201},{"skin_smooth":True},{"skin_detail":float("inf")}])
def test_only_adapted_numeric_fields_can_be_tweaked(changes):
    with pytest.raises(ValueError):
        preset(adjustments=changes)


def test_preset_does_not_accept_incomplete_or_extra_fixed_fields():
    p=preset()
    for key in ("version","strategy","adjustments","values"):
        q=deepcopy(p)
        del q[key]
        with pytest.raises(ValueError):
            sync.validate_preset(q)
    for key in ("eye_size","face","subject_treatment"):
        with pytest.raises(ValueError):
            sync.validate_preset({**p,"values":{**p["values"],key:13}})
    p["values"].pop("shadows")
    with pytest.raises(ValueError):
        sync.validate_preset(p)
    with pytest.raises(ValueError):
        preset(["light"])
    with pytest.raises(ValueError):
        sync.make_preset("固定",{},["shape"],adjustments={"eye_size":1})


def test_no_face_keeps_all_local_edits_and_only_transfers_fixed_groups():
    source={"skin_smooth":17.,"eye_size":6.,"vibrance":7.}
    v=preset()
    s=recipe.validate_portrait_state({"masks":[local_masks.new_mask("linear")]})
    p,out,notes=sync.apply_preset(source,s,v,[])
    assert p["exposure"]==.55 and p["skin_smooth"]==17 and p["eye_size"]==6 and p["vibrance"]==7
    assert out==s and "人脸" in notes[0]
    with pytest.raises(ValueError,match="目标照片"):
        sync.apply_preset(source,s,v,target_faces())


def test_every_target_keeps_its_policy_geometry_and_independent_local_state(measure):
    people=target_faces()
    v=preset(adjustments={"eye_size":-1.,"skin_smooth":-3.,"lip_tint":6.,"skin_dark_spots":12.})
    initial=recipe.validate_params(dict(subject_treatment="f_soft",lip_color="original",lip_tint=0.,
                                      eye_size_left=2.,body_tone=-9.,hair_gloss=22.,skin_smooth=88.))
    s=recipe.validate_portrait_state({"face":people[0],"masks":[local_masks.new_mask("radial")],
        "people":[{"face":people[1],"params":{"subject_treatment":"m_business",
                     "lip_color":"original","eye_size_left":5.,"lip_saturation":9.}},
                  {"face":people[2],"params":{"eye_size":2.,"lip_tint":8.,"eye_detail":35.}}]})
    saved=deepcopy((initial,s,v))
    doc=object()
    p,r,notes=sync.apply_preset(initial,s,v,people,all_people=True,doc=doc)
    assert (initial,s,v)==saved
    assert [(round(x,2),subject) for x,subject,_,_ in measure]==[(.05,"f_soft"),(.39,"m_business"),(.73,"auto")]
    assert p["subject_treatment"]=="f_soft" and r["face"]==people[0]
    assert p["eye_size"]==14. and p["eye_size_left"]==2. and p["skin_smooth"]==18.5
    assert p["exposure"]==.55 and p["hair_gloss"]==22 and p["body_tone"]==-9
    assert p["lip_color"]=="original" and p["lip_tint"]==0. and p["skin_dark_spots"]==0.
    assert r["masks"]==s["masks"]
    second,third=(other["params"] for other in r["people"])
    assert second["eye_size"]==pytest.approx(7.2) and second["eye_size_left"]==5.
    assert second["subject_treatment"]=="m_business" and second["lip_saturation"]==9.
    assert second["skin_smooth"]==21.9 and second["lip_color"]=="original"
    assert third["eye_size"]==2 and third["lip_tint"]==8 and third["eye_detail"]==35
    assert any("遮挡" in msg for msg in notes)
    again=sync.apply_preset(p,r,v,people,all_people=True,doc=doc)
    assert again==(p,r,notes)


def test_active_only_and_all_new_faces_are_consistent_on_replay(measure):
    faces=target_faces()
    v=preset(["shape"])
    p,s,_=sync.apply_preset({},None,v,faces,doc=object())
    assert len(measure)==1 and not s.get("people") and s["face"]==faces[0]
    assert p["eye_size"]==15. and p["exposure"]==0 and p["skin_smooth"]==0
    result=sync.apply_preset(p,s,v,faces,all_people=True,doc=object())
    assert len(result[1]["people"])==1  # The third face is covered.
    assert sync.apply_preset(*result[:2],v,faces,all_people=True,doc=object())==result
    p,s,_=sync.apply_preset({"eye_size":8},s,v,faces,all_people=True,doc=object(),skip_active=True)
    assert p["eye_size"]==8 and s["people"][0]["params"]["eye_size"]==pytest.approx(8.2)


def test_stale_previews_cancel_between_people(measure):
    with pytest.raises(engine.RenderCancelled):
        sync.apply_preset({},None,preset(),target_faces(),all_people=True,doc=object(),
                          cancel=lambda:bool(measure))
    assert len(measure)==1


def test_limited_shape_tweaks_do_not_reverse_anatomical_direction(measure):
    v=preset(["shape"],adjustments={"eye_size":-100})
    p,s,w=sync.apply_preset({},None,v,target_faces(),doc=object())
    assert p["eye_size"]==12 and any("限制" in msg for msg in w)


def test_same_direction_item_is_remeasured_per_photo(measure,paths,monkeypatch):
    faces=target_faces()
    monkeypatch.setattr(batch,"_detect",lambda doc:[faces[paths.index(doc.path)]])
    v=preset(["shape","skin"])
    rows=[batch.adjusted(batch.Item.from_pair(p),preset=v,preflight=False) for p in paths[:2]]
    assert all(r.status=="done" for r in rows)
    assert rows[0].updated.params["eye_size"]!=rows[1].updated.params["eye_size"]
    assert [r.updated.state["face"] for r in rows]==faces[:2]


def test_capture_uses_the_applied_direction_and_never_an_undone_branch(app,studio,paths):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.portrait["face"]=target_faces()[0]
    original=w.snapshot()
    w.params["skin_smooth"]=29.
    w.commit()
    applied=w.snapshot()
    w._last_auto=(w.preview,w.current_path,original,applied,{**POLICY,"intent":"cover","subject":"f_glam"})
    w.params["skin_smooth"]=24.
    w.commit()
    panel=Groups(w,"save")
    panel.name.setText("保留原貌")
    panel.mode.setCurrentIndex(1)
    panel.choose(["skin","shape"])
    value=panel.make_preset("保留原貌")
    assert value["adjustments"]=={"skin_smooth":-5.} and "subject" not in value["strategy"]
    panel.relative.setChecked(False)
    assert panel.make_preset("保留原貌")["adjustments"]=={}
    panel.mode.setCurrentIndex(0)
    assert panel.groups()==list(sync.DEFAULT_GROUPS)
    panel.mode.setCurrentIndex(1)
    assert panel.groups()==["skin","shape"]
    panel.choose(["light"])
    assert not panel.ok.isEnabled()
    panel.deleteLater()
    w.history_index=0
    panel=Groups(w,"save")
    assert all(row.baseline is None for row in panel.policies)
    panel.deleteLater()
    assert not errors


def test_browser_no_face_keeps_fixed_subset_and_clear_warning(app,studio,paths):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    sync.save_preset(w.work_folder/"Presets",preset(["light","skin"]))
    with browsing(app,w) as dialog:
        assert dialog.entry.adaptive and dialog.valid and dialog.current.isEnabled()
        assert "人脸" in dialog.status.toolTip()
        dialog.checks["skin"].click()
        assert dialog.candidate()["version"]==1
        dialog.checks["skin"].click()
        dialog.checks["light"].click()
        dialog.filter.setCurrentIndex(dialog.filter.findData("adaptive"))
        assert dialog.candidate()["version"]==2
        assert not dialog.candidate()["values"]
        dialog.filter.setCurrentIndex(dialog.filter.findData("fixed"))
        assert dialog.list.count()==0
    assert not errors


def test_mcp_v2_works_over_stdio_and_rejects_subject_injection(rpc,tmp_path,paths):
    src=rpc.structured("open_photo",dict(path=paths[0],expected_revision=0))
    rev=src["revision"]
    f=tmp_path/"逐人方案.qypreset"
    request=dict(path=str(f),groups=["skin","shape"],name="逐人方案",
                 expected_revision=rev,strategy=POLICY,adjustments={"skin_smooth":-4.5},mix={"face":68.})
    rpc.call("save_preset",{**request,"strategy":{**POLICY,"subject":"f_glam"}},expect_error=True)
    assert not f.exists()
    result=rpc.structured("save_preset",request)
    assert result["version"]==2 and result["strategy"]["look"]=="signature"
    assert result["mix"]=={"face":68.}
    assert json.loads(f.read_text("utf8"))["values"]=={}
    applied=rpc.structured("apply_preset",dict(path=str(f),all_people=True,expected_revision=rev))
    assert "人脸" in " ".join(applied["warnings"]) and applied["params"]==src["params"]


def test_closed_eyes_do_not_remove_visible_lips(monkeypatch):
    def auto(doc,p,s,**options):
        stats=dict(portrait_available=True,eye_visibility_left=0.,eye_visibility_right=0.,
                   cut_mouth=False,cut_eyes=False,occluded_features=False,shape_ok=False)
        patch=dict(eye_liner=41.,eye_detail=15.,eye_shadow=31.,eye_size=22.,lip_tint=12.,lip_color="rose")
        return {**p,**patch},s,dict(patch=patch,measurements=stats)
    monkeypatch.setattr(batch,"auto_pair",auto)
    base={"eye_size":4.,"eye_liner":5.,"eye_shadow":8.,"eye_detail":7.}
    p,s,notes=sync.apply_preset(base,None,preset(["shape","features"]),target_faces(),doc=object())
    assert p["lip_tint"]==12 and p["lip_color"]=="rose"
    assert all(p[k]==v for k,v in base.items())
    assert any("眼部" in w for w in notes)


def test_partial_directions_only_accept_their_own_scope(measure):
    groups=["shape"]
    shape=sync.make_preset("仅形态",{},groups,strategy={**POLICY,"scope":"shape","face_preset":"oval"})
    p,_,_=sync.apply_preset({},None,shape,target_faces(),doc=object())
    assert p["eye_size"] and not p["skin_smooth"]
    with pytest.raises(ValueError):
        sync.make_preset("眼妆",{},["skin","shape"],strategy={**POLICY,"scope":"makeup"})
    with pytest.raises(ValueError):
        sync.make_preset("未启用",{},["shape"],strategy={**POLICY,"shape":0.})
    mask=sync.make_preset("妆容",{},["features"],strategy={**POLICY,"scope":"makeup"})
    original={"subject_treatment":"original","lip_color":"original","eye_detail":7.}
    p,s,n=sync.apply_preset(original,None,mask,target_faces(),doc=object())
    assert p==recipe.validate_params(original) and n and not s.get("face")


def test_batch_analysis_uses_one_1800_proxy_and_existing_landmarks(measure,paths,monkeypatch):
    item=batch.Item.from_pair(paths[0],pair=({},{"face":target_faces()[0]}))
    loaded=[]
    opening=engine.load_proxy
    def proxy(path,max_edge):
        loaded.append((path,max_edge))
        return opening(path,max_edge)
    def forbidden(*args):
        raise AssertionError("Existing face must not be replaced by a new detection")
    monkeypatch.setattr(engine,"load_proxy",proxy)
    monkeypatch.setattr(batch,"_detect",forbidden)
    row=batch.adjusted(item,preset=preset(["skin"]),preflight=False)
    assert loaded==[(item.path,1800)] and row.updated.state["face"]==item.state["face"]


def test_sync_dialog_transfers_only_the_intended_photos(app,studio,paths,measure,monkeypatch):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.selected={paths[0],paths[2]}
    w._selection_ui()
    src=w.snapshot()
    def configure(panel):
        panel.mode.setCurrentIndex(panel.mode.findData("adaptive"))
        panel.direction.setCurrentIndex(next(i for i,row in enumerate(panel.policies)
                                             if row[0]=="精致写真"))
        panel.choose(["skin","shape"])
        return 1
    monkeypatch.setattr(Groups,"exec",configure)
    monkeypatch.setattr(batch,"_detect",lambda doc:[target_faces()[1]])
    w.sync_dialog()
    settle(app,w)
    assert [r.item.path for r in w.batch_dialog.rows]==[paths[2]]
    assert w.states[paths[2]]["snapshot"][0]["eye_size"]==pytest.approx(8.2)
    assert w.snapshot()==src and not errors
    w.batch_dialog.hide()


def test_current_preset_and_preflight_share_the_measurement_document(app,studio,paths,measure):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.faces=target_faces()[:1]
    w.portrait["face"]=w.faces[0]
    w.history[w.history_index]=w.snapshot()
    sync.save_preset(w.work_folder/"Presets",preset(["skin"]))
    with browsing(app,w) as panel:
        assert panel.valid and panel.current.isEnabled()
        assert measure[-1][2] is w.preview
        v=panel.candidate()
    w.use_preset(v)
    settle(app,w)
    assert measure[-1][2] is w.preview and w.params["skin_smooth"]==21.5
    index=w.history_index
    w.use_preset(v)
    settle(app,w)
    assert w.history_index==index and not errors


def test_resaving_uses_new_measurement_once_and_cannot_leak_after_fixed_edit_or_switch(
        app,studio,paths,measure):
    from qingying import preset_options
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.faces=target_faces()[:2]
    w.portrait["face"]=w.faces[0]
    w.history[w.history_index]=w.snapshot()
    w._last_auto=(w.preview,w.current_path,w.snapshot(),w.snapshot(),
                  {**POLICY,"intent":"cover","look":"velvet"})
    v=preset(["skin"],adjustments={"skin_smooth":-4.})
    w.use_preset(v)
    settle(app,w)
    assert w.params["skin_smooth"]==17.5
    w._param("skin_smooth",16.5)
    w.commit()
    settle(app,w)
    panel=Groups(w,"save")
    panel.mode.setCurrentIndex(1)
    panel.choose(["skin"])
    resaved=panel.make_preset("再调一次")
    assert resaved["strategy"]["look"]=="signature"
    assert resaved["adjustments"]=={"skin_smooth":-5.}
    panel.deleteLater()
    replay=sync.apply_preset(*w.snapshot(),resaved,w.faces,doc=w.preview)
    assert replay[:2]==w.snapshot()
    w.use_preset(sync.make_preset("固定",{"skin_smooth":34.},["skin"]))
    settle(app,w)
    assert preset_options._origin(w) is None
    w.use_preset(v)
    settle(app,w)
    assert preset_options._origin(w)
    from qingying.people import select_person
    w.params,w.portrait=select_person(*w.snapshot(),w.faces[1])
    w.commit()
    assert preset_options._origin(w) is None
    w.params,w.portrait=select_person(*w.snapshot(),w.faces[0])
    w.commit()
    assert preset_options._origin(w) is None
    w.focus_path(paths[1])
    settle(app,w)
    assert preset_options._origin(w) is None and not errors


def test_unapplied_controls_and_unrelated_people_are_not_saved_as_tweaks():
    p=sync.make_preset("针对性微调",dict(mouth_horizontal=17.,lip_hue=124.,face_key=24.,
                        body_smooth=12.,eye_size_left=-5.,eye_size=4.),
                       ["body","skin","features","shape"],strategy=POLICY,baseline={})
    assert p["adjustments"]=={"eye_size":4.}
    with pytest.raises(ValueError):
        preset(["features"],adjustments={"lip_hue":2.})


def test_batch_including_main_photo_keeps_only_its_own_measurement(
        app,studio,paths,measure,monkeypatch):
    from qingying import preset_options
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    faces=target_faces()
    monkeypatch.setattr(batch,"_detect",lambda doc:[faces[paths.index(doc.path)]])
    v=preset(["skin"],adjustments={"skin_smooth":-3.5})
    w.start_batch("sync",w.job_items(paths[:2]),preset=v)
    settle(app,w)
    w.batch_dialog.hide()
    assert w.params["skin_smooth"]==18 and w.states[paths[1]]["snapshot"][0]["skin_smooth"]==21.4
    origin=preset_options._origin(w)
    assert origin and origin[2]["skin_smooth"]==21.5
    p=Groups(w,"save")
    p.mode.setCurrentIndex(1)
    p.choose(["skin"])
    assert p.make_preset("复用")["adjustments"]=={"skin_smooth":-3.5}
    p.deleteLater()
    w.start_batch("sync",w.job_items([paths[0]]),preset=sync.make_preset("准确",{"skin_smooth":11.},["skin"]))
    settle(app,w)
    w.batch_dialog.hide()
    assert w.params["skin_smooth"]==11. and not preset_options._origin(w)
    assert not errors


def test_auto_batch_origin_uses_active_applied_values_and_strips_subject(app,studio,paths):
    from qingying import preset_options
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.portrait["face"]=target_faces()[0]
    w.params["skin_smooth"]=31.
    w.params["subject_treatment"]="f_business"
    w.commit()
    options={"automatic":{**POLICY,"intent":"cover","subject":"f_business","include_face":True}}
    report={"patch":{"skin_smooth":31.,"subject_treatment":"f_business"},
            "measurements":{"portrait_available":True}}
    preset_options.remember_batch(w,options,report,{})
    w.params["skin_smooth"]=27.
    w.commit()
    panel=Groups(w,"save")
    panel.mode.setCurrentIndex(1)
    panel.choose(["skin"])
    v=panel.make_preset("基于本张")
    assert v["adjustments"]=={"skin_smooth":-4.}
    assert "subject" not in v["strategy"] and not v["values"]
    panel.deleteLater()
    assert not errors


def test_warning_labels_follow_original_detection_order(measure):
    faces=target_faces()
    s={"face":faces[-1]}
    p,state,notes=sync.apply_preset({},s,preset(["shape"]),faces,all_people=True,doc=object())
    assert all(n.startswith("人物 3") for n in notes)
    assert p["eye_size"]==0 and state["face"]==faces[-1]


def test_group_mix_remeasures_each_target_before_manual_tweaks(measure):
    from qingying import mix
    faces=target_faces()
    strategy={**POLICY,"intent":"cover"}
    original=recipe.default_params()
    p,_,report=batch.auto_pair(None,original,{"face":faces[0]},subject="stored",include_face=True,**strategy)
    editing=mix.Mix(original,p,report)
    editing.set("texture",80)
    editing.set("face",50)
    adjusted=editing.resolve()
    adjusted["skin_smooth"]-=2.
    value=sync.make_preset("质感折中",adjusted,["skin","shape","light"],strategy=strategy,
                           adjustments={"skin_smooth":-2.},mix={"texture":80,"face":50})
    a,b,_=sync.apply_preset({"skin_smooth":78.},None,value,faces,all_people=True,doc=object())
    assert a["skin_smooth"]==pytest.approx(adjusted["skin_smooth"])
    assert a["eye_size"]==adjusted["eye_size"] and a["skin_detail"]==adjusted["skin_detail"]
    assert b["people"][0]["params"]["eye_size"]==4.1
    assert b["people"][0]["params"]["skin_smooth"]==17.9
    assert sync.apply_preset(a,b,value,faces,all_people=True,doc=object())[:2]==(a,b)
    assert subset(value,["shape"])["mix"]=={"face":50.}
    assert not subset(value,["shape"])["adjustments"]
    assert subset(value,["skin"])["mix"]=={"texture":80.}
    assert "mix" not in subset(value,["light"])


@pytest.mark.parametrize("bad_mix",[
    {"face":101},{"tone":125},{"texture":-1},{"texture":"100"},{"eyes":True},
    {"model":126},{"skin":80},{"body":50},{"hair":45},{"light":12},{"contacts":[]},
])
def test_mix_rejects_nonexistent_excluded_or_unsafe_amounts(bad_mix):
    with pytest.raises(ValueError):
        preset(["skin","features","shape"],mix=bad_mix)


def test_zero_mix_preserves_hand_values_without_repeated_scaling(measure):
    v=preset(["shape","skin","features"],mix={"face":0,"texture":0,"cosmetics":0})
    original={"eye_size":11.,"skin_detail":42.,"skin_smooth":23.,"lip_tint":19.}
    p,s,_=sync.apply_preset(original,None,v,target_faces(),doc=object())
    assert all(p[k]==value for k,value in original.items())
    assert p["eye_detail"]==24.
    assert sync.apply_preset(p,s,v,target_faces(),doc=object())[:2]==(p,s)
    with pytest.raises(ValueError):
        preset(["skin"],mix={"texture":0},adjustments={"skin_smooth":2})
    with pytest.raises(ValueError):
        preset(["skin"],mix=["texture"],baseline={"skin_smooth":4.})


def test_fully_muted_person_subset_neither_schedules_nor_measures(app,studio,paths,measure):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.faces=target_faces()[:1]
    w.portrait["face"]=w.faces[0]
    w.history[w.history_index]=w.snapshot()
    initial=w.snapshot()
    both=preset(["skin","shape"],mix={"face":0})
    p,s,notes=sync.apply_preset(*initial,subset(both,["shape"]),w.faces,doc=w.preview)
    assert (p,s)==initial and "为 0" in notes[0] and not measure
    mixed=preset(["light","shape"],mix={"face":0})
    p,s,notes=sync.apply_preset(*initial,mixed,w.faces,doc=w.preview)
    assert p["exposure"]==.55 and "为 0" in notes[0] and not measure
    w.selected=set(paths)
    sync.save_preset(w.work_folder/"Presets",both)
    with browsing(app,w) as panel:
        assert panel.valid and panel.batch.isEnabled()
        panel.checks["skin"].click()
        assert panel.candidate() is None and "为 0" in panel.status.toolTip()
        assert not panel.batch.isEnabled() and not panel.current.isEnabled()
    w.use_preset(both)
    settle(app,w)
    sheet=Groups(w,"save")
    sheet.name.setText("仅脸型")
    sheet.mode.setCurrentIndex(1)
    sheet.choose(["shape"])
    assert "为 0" in sheet.tip.text() and not sheet.ok.isEnabled()
    sheet.relative.setChecked(False)
    assert sheet.ok.isEnabled() and "mix" not in sheet.make_preset("仅脸型")
    sheet.deleteLater()
    assert not errors


def test_two_release_examples_are_portable_and_guard_other_groups(measure):
    root=Path(__file__).resolve().parents[2]/"examples"
    if not root.is_dir():
        pytest.skip("Release examples live in the full source distribution")
    examples=[sync.load_preset(path) for path in root.glob("*.qypreset")]
    adaptive=[p for p in examples if p["version"]==2]
    assert len(adaptive)>=2
    main=next(p for p in adaptive if p["name"]=="自然棚拍")
    chin=next(p for p in adaptive if p["strategy"]["scope"]=="outline")
    assert main["mix"]=={"texture":76.,"face":82.} and len(main["adjustments"])==5
    assert set(main["groups"])=={"skin","features","shape"} and main["strategy"]["shape"]==46.
    assert chin["groups"]==["shape"] and chin["strategy"]["shape"]==50.
    for item in (main,chin):
        assert not item["values"] and "subject" not in item["strategy"]
        current={"exposure":1.25,"film_enabled":False,"subject_treatment":"original"}
        p,s,notes=sync.apply_preset(current,None,item,target_faces(),doc=object())
        assert all(p[k]==v for k,v in current.items())
        assert sync.apply_preset(p,s,item,target_faces(),doc=object())[:2]==(p,s)


def test_save_mixed_auto_plus_manual_deltas_and_reopen_without_doubling(app,studio,paths,measure):
    from qingying import mix
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w.faces=target_faces()[:1]
    w.portrait["face"]=w.faces[0]
    w.history[w.history_index]=w.snapshot()
    initial=w.snapshot()
    policy={**POLICY,"intent":"cover"}
    cooked,_,report=batch.auto_pair(w.preview,*initial,subject="stored",include_face=True,**policy)
    cooked["subject_treatment"]="auto"
    w.params=cooked
    w.commit()
    w.last_report[w.current_path]=report
    w._last_auto=(w.preview,w.current_path,initial,w.snapshot(),policy)
    edit=mix.Mix(initial[0],cooked,report)
    edit.set("face",50.)
    edit.set("texture",80.)
    w.params=edit.resolve()
    w.commit()
    w._last_mix=(w._last_auto,w.snapshot(),dict(edit.amounts))
    w.params["skin_smooth"]-=2.
    w.commit()
    saved=Groups(w,"save")
    saved.mode.setCurrentIndex(1)
    saved.choose(["skin","shape"])
    preset=saved.make_preset("分项和手调")
    assert preset["mix"]=={"face":50.,"texture":80.}
    assert preset["adjustments"]=={"skin_smooth":-2.}
    saved.relative.setChecked(False)
    untouched=saved.make_preset("原方向")
    assert "mix" not in untouched and untouched["adjustments"]=={}
    saved.deleteLater()
    w.params["skin_smooth"]=66.
    w.commit()
    w.use_preset(preset)
    settle(app,w)
    assert w.params["skin_smooth"]==15.2 and w.params["eye_size"]==7.5
    w.params["skin_smooth"]=14.2
    w.commit()
    panel=Groups(w,"save")
    panel.mode.setCurrentIndex(1)
    assert panel.groups()==["skin","shape"]
    resaved=panel.make_preset("二次调整")
    panel.deleteLater()
    assert resaved["mix"]==preset["mix"] and resaved["adjustments"]=={"skin_smooth":-3.}
    assert sync.apply_preset(*w.snapshot(),resaved,w.faces,doc=w.preview)[:2]==w.snapshot()
    assert not errors


@pytest.mark.parametrize(("scope","flags","fitted","allowed"),[
    ("outline",{},True,True),
    ("shape",{},True,False),
    ("full",{},True,False),
    ("outline",{"outline_only":False},True,False),
    ("outline",{"shape_ok":False},True,False),
    ("outline",{},False,False),
    ("outline",{"hand_lips":.77},True,False),
    ("outline",{"cut_mouth":True},True,False),
])
def test_only_explicit_outline_can_adjust_a_covered_face(
        monkeypatch,scope,flags,fitted,allowed):
    def auto(doc,p,s,**options):
        stats=dict(portrait_available=True,eye_visibility_left=0.,eye_visibility_right=0.,
                   cut_mouth=False,hand_eyes=.84,occluded_features=False,shape_ok=True,outline_only=True)
        stats.update(flags)
        patch=dict(chin_width=-10.,v_face=16.,chin_length=-6.,eye_size=18.,nose_width=-9.,jaw_width=-5.)
        return {**p,**patch},s,dict(patch=patch,measurements=stats,fit={"applied":fitted})
    monkeypatch.setattr(batch,"auto_pair",auto)
    base=recipe.validate_params({"eye_size":8.,"nose_width":-5.,"jaw_width":-7.})
    v=sync.make_preset("下颌",{},["shape"],strategy={**POLICY,"scope":scope})
    result=sync.apply_preset(base,None,v,target_faces(),doc=object())
    changed={k for k in base if base[k]!=result[0][k]}
    if allowed:
        assert changed=={"v_face","chin_width","chin_length"} and not result[2]
    else:
        assert not changed and result[2]


def test_hand_obstruction_is_local_to_eyes_or_lips(monkeypatch):
    flags={"hand_lips":.85}
    def auto(doc,p,s,**options):
        stats=dict(portrait_available=True,shape_ok=True,**flags)
        patch=dict(lip_color="berry",lip_tint=15.,eye_liner=19.,eye_detail=22.,teeth_whiten=17.,v_face=12.)
        return {**p,**patch},s,dict(patch=patch,measurements=stats,fit={"applied":True})
    monkeypatch.setattr(batch,"auto_pair",auto)
    v=preset(["shape","features"])
    p,_,_=sync.apply_preset({},None,v,target_faces(),doc=object())
    assert p["v_face"]==0 and p["eye_liner"]==19 and p["lip_tint"]==p["teeth_whiten"]==0
    flags.clear()
    flags.update(hand_eyes=.72)
    p,_,_=sync.apply_preset({},None,v,target_faces(),doc=object())
    assert p["v_face"]==0 and p["lip_tint"]==15 and p["eye_liner"]==p["eye_detail"]==0
    with pytest.raises(ValueError):
        sync.make_preset("受限",{},["shape"],strategy={**POLICY,"scope":"outline"},
                         adjustments={"jaw_width":3})


def test_natural_smart_preset_remeasures_opted_in_hair_groups(monkeypatch):
    def auto(doc,p,s,*,subject,**options):
        assert options["include_hair"]
        x=s["face"]["bbox"][0]
        patch={"skin_smooth":38.,"hair_part_fill":65. if x<.2 else 0.,
               "hair_stray_face":55.,"hair_stray_background":0.,
               "hair_lustre":42.,"hair_silk":53.,"hair_strand":44.}
        return {**p,**patch},s,dict(patch=patch,measurements={"portrait_available":True,"shape_ok":True},fit={"applied":True})
    monkeypatch.setattr(batch,"auto_pair",auto)
    obj=sync.make_preset("自然上镜",{"hair_part_fill":90.,"hair_dye":"maple","hair_dye_amount":50.},
        ["skin","hair_cleanup","hair_colour"],strategy={**POLICY,"intent":"natural","include_hair":True})
    faces=target_faces()
    p,s,_=sync.apply_preset({},None,obj,faces,doc=object(),all_people=True)
    assert p["hair_part_fill"]==65 and p["hair_silk"]==53
    assert p["hair_dye"]=="maple" and p["hair_dye_amount"]==50
    assert all(r["params"].get("hair_part_fill",0.)==0. for r in s["people"])
