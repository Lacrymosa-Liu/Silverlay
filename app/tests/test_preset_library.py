"""Personal preset library, group compatibility and non-destructive review."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import threading

import imagecodecs
import pytest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from qingying import catalog, display_color, engine, preset_library, recipe, sync
from qingying.canvas import rgb_image
from qingying.preset_library import PresetLibrary, change_archive, export_name, subset
from tests.test_library_review import app, paths, studio, settle, wait_for
from tests.test_portrait_features import synthetic_face


def fields(names):
    return {name+side for name in names for side in ("","_left","_right")}


OLD_MAKEUP = fields(("eye_shadow","eye_liner","lower_lid_light","brow_tone","brow_tail"))
OLD_SHAPE = fields(("v_face","facial_lift"))


def older_preset(contour):
    preset = sync.make_preset("前版",{"exposure":.2,"eye_detail":7,"v_face":33},
                              ["features","light","shape"])
    for k in OLD_MAKEUP | (set() if contour else OLD_SHAPE):
        preset["values"].pop(k)
    return preset


@pytest.mark.parametrize("contour",[False, True])
def test_complete_historical_groups_preserve_newer_manual_controls(tmp_path,contour):
    preset = older_preset(contour)
    saved = sync.save_preset(tmp_path,preset)
    restored = sync.load_preset(saved)
    assert restored == preset
    assert not set(subset(restored,["features"])["values"]).intersection(OLD_MAKEUP)
    current = {"eye_shadow":16.,"brow_tone_left":-3.,"v_face":12.,"facial_lift_left":22.}
    p,s,notes = sync.apply_preset(current,{"face":synthetic_face()},restored)
    assert not notes and p["exposure"] == .2 and p["eye_detail"] == 7
    assert p["eye_shadow"] == 16 and p["brow_tone_left"] == -3
    assert p["v_face"] == (33 if contour else 12)
    assert p["facial_lift_left"] == (0 if contour else 22)


@pytest.mark.parametrize("invalid",["incomplete_eye","incomplete_shape","missing_old",
                                     "coordinates","mixed_scene","mixed_new_feature"])
def test_only_exact_known_group_schemas_are_accepted(invalid):
    old = older_preset(False)
    if invalid == "incomplete_eye":
        old["values"]["eye_liner_left"] = 8
    elif invalid == "incomplete_shape":
        old["values"]["v_face"] = 11
    elif invalid == "missing_old":
        old["values"].pop("contrast")
    elif invalid == "coordinates":
        old["values"]["strokes"] = []
    elif invalid == "mixed_scene":
        old["groups"].append("scene")
        old["values"].update(sync.make_preset("new",{},["scene"])["values"])
    else:
        old["values"].update(sync.make_preset("new",{},["features"])["values"])
    with pytest.raises(ValueError):
        sync.validate_preset(old)


def test_archiving_and_restoring_never_replace_or_delete_a_different_file(tmp_path):
    saved = sync.save_preset(tmp_path,sync.make_preset("旧藏",{"exposure":.35},["light"]))
    original = saved.read_bytes()
    conflict = saved.with_suffix(".archive")
    conflict.write_bytes(b"prior archive")
    archived = change_archive(saved,tmp_path)
    assert conflict.read_bytes() == b"prior archive"
    assert archived.read_bytes() == original and not saved.exists()
    occupied = archived.with_suffix(".qypreset")
    occupied.write_bytes(b"new preset")
    restored = change_archive(archived,tmp_path,restore=True)
    assert restored.read_bytes() == original and occupied.read_bytes() == b"new preset"
    assert not archived.exists()
    with pytest.raises(ValueError):
        change_archive(occupied,tmp_path/"other")
    assert export_name("CON") == "Silverlay 预设.qypreset"
    assert "/" not in export_name("人像 / 测试") and "\\" not in export_name("a\\b")


def ready(app, panel):
    wait_for(app,lambda: panel._active is None and not panel._timer.isActive())


@contextmanager
def browsing(app,w):
    panel = PresetLibrary(w)
    panel.show()
    app.processEvents()
    try:
        ready(app,panel)
        yield panel
    finally:
        panel.hide()
        panel.shutdown()
        app.processEvents()


def save(w,title,params,groups):
    return sync.save_preset(w.work_folder/"Presets",sync.make_preset(title,params,groups))


def test_split_preview_is_display_corrected_and_cancel_is_inert(app,studio,paths,tmp_path):
    w,errors = studio
    w.open_paths(paths)
    settle(app,w)
    monitor = tmp_path/"Display.icc"
    monitor.write_bytes(imagecodecs.cms_profile("displayp3"))
    w.display_profile = display_color.resolve("manual",monitor)
    w._param("exposure",-.3)
    w.commit()
    settle(app,w)
    initial = w.snapshot(),deepcopy(w.history),w.history_index,w.project_version,w.canvas.after.copy()
    save(w,"柔和日光",{"exposure":.55,"saturation":-12},["light","color"])
    with browsing(app,w) as panel:
        assert panel.current.isEnabled() and panel.canvas.can_drag
        result = sync.apply_preset(*w.snapshot(),panel.candidate(),w.faces,doc=panel.proxy)
        true_after = rgb_image(*engine.render_with_alpha(panel.proxy,result[0],portrait_state=result[1]))
        assert panel.canvas.after == display_color.preview_image(true_after,w.display_profile)
        assert panel.canvas.after != true_after
        panel.hold.pressed.emit()
        assert panel.canvas.hold
        panel.hold.released.emit()
        panel.reject()
    assert (w.snapshot(),w.history,w.history_index,w.project_version,w.canvas.after) == initial
    assert not errors


def test_search_and_category_changes_preserve_per_preset_exclusions(app,studio,paths):
    w,errors = studio
    w.open_paths(paths)
    settle(app,w)
    save(w,"室内",{"exposure":.4,"saturation":-12},["light","color"])
    save(w,"胶片",{"film_enabled":True},["film"])
    with browsing(app,w) as panel:
        panel.search.setText("室内")
        panel.checks["color"].setChecked(False)
        panel.search.setText("胶片")
        panel.search.clear()
        panel.filter.setCurrentIndex(panel.filter.findData("light"))
        ready(app,panel)
        assert panel.list.count() == 1 and panel.entry.name == "室内"
        assert panel.groups() == ["light"]
        assert "saturation" not in panel.candidate()["values"]
        panel.toggle.click()
        ready(app,panel)
        assert set(panel.groups()) == {"light","color"}
        panel.toggle.click()
        assert not panel.current.isEnabled() and not panel.batch.isEnabled()
    assert not errors


def test_one_click_partial_application_skips_faces_preserves_manual_marks_and_undo(
        app, studio, paths, monkeypatch):
    w,errors = studio
    w.open_paths(paths)
    settle(app,w)
    w._param("saturation",17)
    w.commit()
    w._stroke({"mode":"add","points":[[.4,.5],[.45,.55]],"radius":.03})
    settle(app,w)
    before = w.snapshot()
    save(w,"人物与光线",{"eye_detail":27,"exposure":.35,"saturation":-55},["features","light","color"])

    def apply_light(panel):
        panel.show()
        panel.checks["color"].setChecked(False)
        ready(app,panel)
        assert "跳过人像" in panel.status.toolTip()
        assert panel.changed and panel.current.isEnabled()
        panel.current.click()
        return panel.result()

    monkeypatch.setattr(PresetLibrary,"exec",apply_light)
    w.preset_menu()
    settle(app,w)
    assert w.params["exposure"] == .35 and w.params["saturation"] == 17
    assert w.params["eye_detail"] == 0 and w.portrait == before[1]
    w.undo()
    settle(app,w)
    assert w.snapshot() == before and not errors


def test_batch_uses_exact_selection_and_each_targets_preserved_history(app,studio,paths,monkeypatch):
    w,errors = studio
    w.open_paths(paths)
    settle(app,w)
    w.focus_path(paths[1])
    settle(app,w)
    w._param("saturation",19)
    w._param("exposure",-.5)
    w.commit()
    w.focus_path(paths[0])
    settle(app,w)
    w.selected=set(paths[1:3])
    w._selection_ui()
    before=w.snapshot()
    hashes=[engine.hash_file(path) for path in paths]
    save(w,"两张",{"exposure":.65,"saturation":-30},["light","color"])

    def apply_selected(panel):
        panel.show()
        panel.checks["color"].setChecked(False)
        ready(app,panel)
        assert panel.targets == paths[1:3] and panel.batch.isEnabled()
        panel.batch.click()
        return panel.result()

    monkeypatch.setattr(PresetLibrary,"exec",apply_selected)
    w.preset_menu()
    settle(app,w)
    assert [row.item.path for row in w.batch_dialog.rows] == paths[1:3]
    assert all(row.status == "done" for row in w.batch_dialog.rows)
    assert w.snapshot() == before and paths[3] not in w.states
    w.batch_dialog.hide()
    w.focus_path(paths[1])
    settle(app,w)
    assert w.params["exposure"] == .65 and w.params["saturation"] == 19
    w.undo()
    assert w.params["exposure"] == -.5 and w.params["saturation"] == 19
    assert [engine.hash_file(path) for path in paths] == hashes
    assert not errors


def test_library_operations_and_invalid_dependencies_are_non_destructive(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors = studio
    w.open_paths(paths)
    settle(app,w)
    before = w.snapshot()
    missing = tmp_path/"missing.cube"
    source = save(w,"初始名",{"exposure":.5,"lut_amount":100,"lut_path":str(missing)},["look","light"])
    with browsing(app,w) as panel:
        assert not panel.valid and "LUT" in panel.status.toolTip()
        panel.checks["look"].setChecked(False)
        ready(app,panel)
        assert panel.valid and panel.current.isEnabled()
        monkeypatch.setattr(QInputDialog,"getText",lambda *a,**k:("重命名",True))
        panel.rename.click()
        ready(app,panel)
        assert sync.load_preset(source)["name"] == "重命名" and panel.groups()==["light"]
        target = tmp_path/"导出"
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(target),""))
        panel.export.click()
        assert sync.load_preset(target.with_suffix(".qypreset"))==sync.load_preset(source)
        panel.archive.click()  # Confirmation cancelled.
        assert source.exists() and panel.entry.name=="重命名"
        monkeypatch.setattr(QMessageBox,"question",lambda *a,**k:QMessageBox.StandardButton.Yes)
        panel.archive.click()
        assert not source.exists() and panel.list.count() == 0
        panel.filter.setCurrentIndex(panel.filter.findData("archive"))
        assert panel.list.count() == 1 and panel.archive.text()=="恢复"
        panel.archive.click()
        assert source.is_file() and panel.entry.name=="重命名"
    assert w.snapshot()==before and not errors


def test_a_slow_obsolete_preview_can_never_override_newer_selection(app,studio,paths,monkeypatch):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    save(w,"稍亮",{"exposure":.45},["light"])
    save(w,"稍暗",{"exposure":-.75},["light"])
    gate = threading.Event()
    resume = threading.Event()
    render = preset_library.render_application
    first = []

    def blocked(*args,**kwargs):
        if not first:
            first.append(args[4]["name"])
            gate.set()
            assert resume.wait(10)
        return render(*args,**kwargs)

    monkeypatch.setattr(preset_library,"render_application",blocked)
    panel=PresetLibrary(w)
    panel.show()
    try:
        wait_for(app,gate.is_set)
        next_name = "稍暗" if first[0]=="稍亮" else "稍亮"
        panel.search.setText(next_name)
        assert not panel.current.isEnabled()
        resume.set()
        ready(app,panel)
        assert panel.entry.name==next_name and panel.current.isEnabled()
        expected = engine.render(panel.proxy,{"exposure":.45 if next_name=="稍亮" else -.75})
        assert panel.canvas.after == rgb_image(expected)
        assert w.params["exposure"]==0 and not errors
    finally:
        resume.set()
        panel.hide()
        panel.shutdown()


def test_empty_library_then_save_import_and_export_decline(app,studio,paths,monkeypatch,tmp_path):
    from qingying.dialogs import Groups
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    w._param("exposure",.85)
    w._param("saturation",-14)
    w.commit()
    settle(app,w)
    before=w.snapshot()

    def enter_name(panel):
        panel.name.setText("新建暖调")
        panel.choose(["light"])
        return 1

    monkeypatch.setattr(Groups,"exec",enter_name)
    with browsing(app,w) as panel:
        assert panel.list.count()==0 and not panel.current.isEnabled()
        panel.save_button.click()
        ready(app,panel)
        assert panel.entry.name=="新建暖调" and panel.groups()==["light"]
        assert panel.entry.value["values"]["exposure"]==.85
        assert "saturation" not in panel.entry.value["values"]
        outside = sync.save_preset(tmp_path,sync.make_preset("另一个",{"saturation":-33},["color"]))
        raw = outside.read_bytes()
        monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *a,**k:(str(outside),""))
        panel.import_button.click()
        ready(app,panel)
        assert panel.list.count()==2 and panel.entry.name=="另一个"
        assert panel.entry.path!=outside and outside.read_bytes()==raw
        target = tmp_path/"preserve.qypreset"
        target.write_bytes(b"preserve")
        monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(target),""))
        monkeypatch.setattr(QMessageBox,"question",lambda *a,**k:QMessageBox.StandardButton.Cancel)
        panel.export.click()
        assert target.read_bytes()==b"preserve"
    assert w.snapshot()==before and not errors


def test_stale_file_and_stale_main_edit_block_application(app,studio,paths):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    source = save(w,"样式",{"exposure":.15},["light"])
    with browsing(app,w) as panel:
        assert panel.current.isEnabled()
        catalog.atomic_json(source,sync.make_preset("外部变动",{"exposure":.6},["light"]))
        panel.current.click()
        assert panel.application is None and len(errors)==1
        ready(app,panel)
        assert panel.entry.name=="外部变动"
        w._param("exposure",-.4)
        w.commit()
        panel.current.click()
        assert panel.application is None and not panel.current.isEnabled()
    assert w.params["exposure"]==-.4


def test_manage_without_photo_or_malformed_entry(app,studio,paths):
    w,errors=studio
    valid=save(w,"正常预设",{"saturation":-3},["color"])
    broken=valid.with_name("损坏.qypreset")
    broken.write_text("not json",encoding="utf-8")
    with browsing(app,w) as panel:
        panel.filter.setCurrentIndex(panel.filter.findData("issues"))
        assert panel.list.count()==1 and panel.entry.error
        assert not panel.current.isEnabled() and not panel.batch.isEnabled()
        assert not panel.save_button.isEnabled() and panel.import_button.isEnabled()
        panel.filter.setCurrentIndex(panel.filter.findData("color"))
        assert panel.list.count()==1 and panel.entry.name=="正常预设"
        assert panel.export.isEnabled() and panel.rename.isEnabled()
        assert not panel.current.isEnabled() and not panel.batch.isEnabled()
        assert broken.read_text(encoding="utf-8")=="not json" and not errors


def test_original_cannot_be_overwritten_through_hardlinked_preset(app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    alias=tmp_path/"危险目标.qypreset"
    alias.hardlink_to(paths[0])
    original=Path(paths[0]).read_bytes()
    monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(alias),""))
    monkeypatch.setattr(QMessageBox,"question",lambda *a,**k:QMessageBox.StandardButton.Yes)
    w.export_preset(sync.make_preset("保护原片",{},["light"]))
    assert len(errors)==1 and Path(paths[0]).read_bytes()==alias.read_bytes()==original
