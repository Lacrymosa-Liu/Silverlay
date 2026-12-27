"""Missing desktop colour resources must be a transactional user choice."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QListWidget, QPushButton

from qingying import batch, catalog, engine, lut_recovery, recipe
from qingying.canvas import rgb_image
from qingying.dialogs import Panel
from tests.test_library_review import app, studio, paths, settle, wait_for

LINK = "重新关联…"
PAUSE = "暂时停用"
CANCEL = "取消"
EXPORT = "确认按 0 强度导出"


@contextmanager
def prompts(app,*answers):
    """Drive real nested dialogs. Unexpected repeated prompts fail safely."""
    pending = list(answers)
    seen = []
    timer = QTimer()
    def answer():
        dialog = app.activeModalWidget()
        if not isinstance(dialog,lut_recovery.LutPrompt):
            return
        action = pending.pop(0) if pending else CANCEL
        seen.append(action)
        available = {b.text():b for b in dialog.findChildren(QPushButton)}
        if action not in available:
            seen.append("unexpected choice")
            dialog.reject()
            return
        available[action].click()
    timer.timeout.connect(answer)
    timer.start(15)
    try:
        yield seen
    finally:
        timer.stop()
    assert not pending and seen==list(answers)


def cube(path):
    path.write_text('TITLE "proof"\nLUT_3D_SIZE 2\n'+''.join(
        f"{r*.95} {g*.91} {b*.82}\n" for b in (0,1) for g in (0,1) for r in (0,1)),encoding="utf8")
    return path


def state(path,amount,ev=.23):
    p = recipe.validate_params({"lut_path":str(path),"lut_amount":amount,"exposure":ev})
    return catalog.new_state((p,recipe.validate_portrait_state(None)))


def project(tmp_path,paths,states):
    file = tmp_path/"客户项目.qystudio"
    catalog.save_project(file,paths,{},states,paths[0],paths[1:3])
    return file


def check_screen(w):
    out = engine.render_with_alpha(w.preview,w.params,portrait_state=w.portrait)
    assert w.canvas.source_after==rgb_image(*out)
    assert w.display_revision==w.revision and w.canvas.edit_ready


def open_file(app,w,target):
    w.open_studio(str(target))
    settle(app,w)


def export(app,w,directory,paths):
    options=batch.Output(str(directory),".png",sidecar=True)
    w.start_batch("export",w.job_items(paths),output=options)
    settle(app,w)
    if w.batch_dialog:
        w.batch_dialog.hide()
    return list(directory.glob("*.png"))


def pick(monkeypatch,src):
    monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *a,**k:(str(src),""))


def test_second_dependency_cancel_keeps_existing_project_backup_edits_and_selection(
        app,studio,paths,tmp_path):
    w,errors=studio
    target=project(tmp_path,paths,{paths[0]:state(tmp_path/"a.cube",17),
                                   paths[1]:state(tmp_path/"b.cube",61)})
    raw=target.read_bytes()
    w.open_paths(paths[2:])
    settle(app,w)
    w._param("exposure",.45)
    w.commit()
    settle(app,w)
    w.backup_changes()
    wait_for(app,lambda: w.backup_job is None and w.project_backup.exists())
    old=(w.current_path,w.paths.copy(),w.selected_paths(),w.project_version,
         w.snapshot(),w.canvas.after.copy(),w.project_backup,w.project_backup.read_bytes())
    with prompts(app,PAUSE,CANCEL):
        open_file(app,w,target)
    assert (w.current_path,w.paths,w.selected_paths(),w.project_version,
            w.snapshot(),w.canvas.after,w.project_backup,w.project_backup.read_bytes())==old
    assert not w._paused_strengths and target.read_bytes()==raw and not errors


def test_shared_lut_replacement_reuses_one_choice_but_keeps_each_strength(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    old = tmp_path/"旧.cube"
    new = cube(tmp_path/"新.cube")
    target=project(tmp_path,paths,{paths[0]:state(old,28), paths[1]:state(old,63)})
    raw=target.read_bytes()
    pick(monkeypatch,new)
    with prompts(app,LINK):
        open_file(app,w,target)
        check_screen(w)
        assert w.params["lut_path"]==str(new) and w.params["lut_amount"]==28
        assert w.states[paths[0]]["history"][0][0]["lut_path"]==str(old)
        assert w.selected_paths()==paths[1:3] and w.dirty()
        w.focus_path(paths[1])
        settle(app,w)
        check_screen(w)
        assert w.params["lut_amount"]==63 and w.params["lut_path"]==str(new)
        w.undo()
        settle(app,w)
        assert w.params["lut_amount"]==63 and w.params["lut_path"]==str(new)
    assert target.read_bytes()==raw and not errors


@pytest.mark.parametrize("abort",["picker","invalid"])
def test_cancelled_or_invalid_replacement_never_commits_the_load(
        app,studio,paths,tmp_path,monkeypatch,abort):
    w,errors=studio
    target=project(tmp_path,paths,{paths[1]:state(tmp_path/"missing.cube",28)})
    w.open_paths(paths[2:])
    settle(app,w)
    old=w.snapshot(),w.current_path,w.paths.copy(),w.canvas.after.copy()
    invalid=tmp_path/"broken.cube"
    invalid.write_text("LUT_3D_SIZE 2\n1 0 0\n")
    pick(monkeypatch,invalid if abort=="invalid" else "")
    with prompts(app,LINK):
        open_file(app,w,target)
    assert (w.snapshot(),w.current_path,w.paths,w.canvas.after)==old
    assert len(errors)==(abort=="invalid")


def test_pause_keeps_path_and_blocks_delivery_until_confirmed_even_after_save_and_reopen(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    old=tmp_path/"missing.cube"
    target=project(tmp_path,paths,{paths[0]:state(old,28),paths[1]:state(old,63)})
    with prompts(app,PAUSE):
        open_file(app,w,target)
        check_screen(w)
        assert w.params["lut_path"]==str(old) and w.params["lut_amount"]==0
        assert w.params["exposure"]==.23 and w.selected_paths()==paths[1:3]
        assert w.lut_load.text()=="重新关联 LUT"
        assert w.states[paths[1]]["snapshot"][0]["lut_amount"]==0
        assert len(export(app,w,tmp_path/"unaffected",[paths[2]]))==1
    paused=tmp_path/"paused.qystudio"
    catalog.save_project(paused,*w._save_args())
    with prompts(app):
        open_file(app,w,paused)
        check_screen(w)
    refused=tmp_path/"refused"
    with prompts(app,CANCEL):
        assert not export(app,w,refused,paths[:2])
    assert not refused.exists()
    accepted=tmp_path/"accepted"
    with prompts(app,EXPORT):
        assert len(export(app,w,accepted,paths[:2]))==2
    assert len(list(accepted.glob("*.qingying.json")))==2
    for p in accepted.glob("*.qingying.json"):
        params=recipe.load_recipe(p)["params"]
        assert params["lut_amount"]==0 and params["lut_path"]==str(old)
    replacement=cube(tmp_path/"new.cube")
    pick(monkeypatch,replacement)
    w.lut_load.click()
    settle(app,w)
    assert w.params["lut_path"]==str(replacement) and w.params["lut_amount"]==28
    check_screen(w)
    assert not errors


def test_intentionally_disabled_lut_without_active_history_needs_no_confirmation(
        app,studio,paths,tmp_path):
    w,errors=studio
    target=project(tmp_path,paths,{paths[0]:state(tmp_path/"inactive.cube",0)})
    with prompts(app):
        open_file(app,w,target)
        check_screen(w)
        assert len(export(app,w,tmp_path/"inactive",[paths[0]]))==1
    assert not errors


def test_unvisited_history_requires_no_eager_prompt_and_cancel_preserves_redo(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    old=tmp_path/"historical.cube"
    stored=catalog.append_edit(state(old,37,-.51),(recipe.validate_params({"exposure":.28}),
                                                    recipe.validate_portrait_state(None)))
    target=project(tmp_path,paths,{paths[0]:stored})
    with prompts(app):
        open_file(app,w,target)
    original=w.snapshot(),w.history_index,deepcopy(w.history),w.canvas.after.copy()
    with prompts(app,CANCEL):
        w.undo()
        settle(app,w)
    assert (w.snapshot(),w.history_index,w.history,w.canvas.after)==original
    replacement=cube(tmp_path/"replacement.cube")
    pick(monkeypatch,replacement)
    with prompts(app,LINK):
        w.undo()
        settle(app,w)
        check_screen(w)
        assert w.params["lut_amount"]==37 and w.params["lut_path"]==str(replacement)
        assert w.params["exposure"]==-.51
        w.redo()
        settle(app,w)
        assert w.snapshot()==original[0] and w.canvas.after==original[-1]
    assert not errors


def test_manual_history_jump_and_redo_are_guarded(app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    present=cube(tmp_path/"active.cube")
    base=catalog.new_state()
    stored=catalog.append_edit(base,state(present,42)["snapshot"])
    target=project(tmp_path,paths,{paths[0]:stored})
    open_file(app,w,target)
    w.undo()
    settle(app,w)
    present.rename(tmp_path/"moved.cube")
    with prompts(app,CANCEL):
        w.redo()
        settle(app,w)
        assert w.history_index==0 and not w.params["lut_path"]
    actual=Panel.exec
    def choose_history(panel):
        if isinstance(panel,lut_recovery.LutPrompt):
            return actual(panel)
        panel.findChild(QListWidget).setCurrentRow(1)
        return 1
    monkeypatch.setattr(Panel,"exec",choose_history)
    with prompts(app,PAUSE):
        w.edit_history()
        settle(app,w)
        assert w.history_index==1 and w.params["lut_amount"]==0
        check_screen(w)
    assert not errors


def test_live_loss_cancel_and_resume_do_not_reprompt_forever(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    present=cube(tmp_path/"active.cube")
    target=project(tmp_path,paths,{paths[0]:state(present,41)})
    open_file(app,w,target)
    previous_pixels=w.canvas.after.copy()
    moved=tmp_path/"moved.cube"
    present.rename(moved)
    with prompts(app,CANCEL):
        w._param("contrast",14)
        w.commit()
        settle(app,w)
        QTest.qWait(650)
        w._param("contrast",16)
        w.commit()
        settle(app,w)
        QTest.qWait(530)
    assert w.canvas.after==previous_pixels and not w.canvas.edit_ready
    assert not w.needs_render and not w.timer.isActive() and not w.refine_timer.isActive()
    assert not export(app,w,tmp_path/"blocked",[paths[0]])
    assert len(errors)==1 and "导出未开始" in errors[0]
    errors.clear()
    pick(monkeypatch,moved)
    w.lut_load.click()
    settle(app,w)
    check_screen(w)
    assert w.params["lut_amount"]==41 and w.params["contrast"]==16
    moved.rename(tmp_path/"gone.cube")
    with prompts(app,PAUSE):
        w._param("contrast",24)
        w.commit()
        settle(app,w)
        QTest.qWait(630)
    check_screen(w)
    assert w.params["lut_amount"]==0 and not w._unresolved_lut
    assert not w.needs_render and w.active_job is None and not errors


def test_standalone_recipe_pause_is_a_new_edit(app,studio,paths,tmp_path):
    w,errors=studio
    w.open_paths(paths[:2])
    settle(app,w)
    rec=tmp_path/"missing.qingying.json"
    params=state(tmp_path/"old.cube",55)["snapshot"][0]
    recipe.save_recipe(rec,engine.load_document(paths[2]),params)
    original=rec.read_bytes()
    with prompts(app,PAUSE):
        w.open_recipe(rec)
        settle(app,w)
    assert w.current_path==paths[2] and w.params["lut_path"]==params["lut_path"]
    assert w.params["lut_amount"]==0 and w.history[-2][0]["lut_amount"]==55
    assert w.dirty() and rec.read_bytes()==original
    check_screen(w)
    assert not errors


@pytest.mark.parametrize("stay_on_original",[False,True])
def test_pause_undo_switch_save_and_reopen_preserves_strength_and_confirmation(
        app,studio,paths,tmp_path,monkeypatch,stay_on_original):
    w,errors=studio
    missing=tmp_path/"missing.cube"
    stored=catalog.append_edit(catalog.new_state(),state(missing,37)["snapshot"])
    target=project(tmp_path,paths,{paths[0]:stored})
    with prompts(app,PAUSE):
        open_file(app,w,target)
        original=deepcopy(w.history)
        assert [p["lut_amount"] for p,_ in original]==[0,37,0]
        w.undo()
        settle(app,w)
        assert w.params["lut_amount"]==0 and w.history_index==1
        assert w.history==original and w._replacement_strength()==37
        check_screen(w)
        # Loading a second image stashes the effective pause. It must not
        # materialize a new edit or discard the redo branch of the first one.
        w.focus_path(paths[1])
        settle(app,w)
        w.focus_path(paths[0])
        settle(app,w)
        assert w.history_index==1 and w.history==original
        assert w.params["lut_amount"]==0 and w.redo_button.isEnabled()
        w.undo()
        settle(app,w)
        assert w.history_index==0 and not w.params["lut_path"]
        w.redo()
        settle(app,w)
        if not stay_on_original:
            w.redo()
            settle(app,w)
        assert w.history_index==(1 if stay_on_original else 2) and w.history==original
        assert w.params["lut_amount"]==0
        copy=tmp_path/"另存.qystudio"
        catalog.save_project(copy,*w._save_args())
        open_file(app,w,copy)
    assert w.history==original and w._replacement_strength()==37
    with prompts(app,CANCEL):
        assert not export(app,w,tmp_path/"cancelled",[paths[0]])
    assert not (tmp_path/"cancelled").exists()
    pick(monkeypatch,cube(tmp_path/"now.cube"))
    w.lut_load.click()
    settle(app,w)
    assert w.params["lut_amount"]==37
    check_screen(w)
    assert not errors


def test_paused_history_can_branch_and_jump_between_two_strengths(app,studio,paths,tmp_path):
    w,errors=studio
    missing=tmp_path/"shared.cube"
    first=catalog.append_edit(catalog.new_state(),state(missing,21,-.2)["snapshot"])
    stored=catalog.append_edit(first,state(missing,66,.3)["snapshot"])
    target=project(tmp_path,paths,{paths[0]:stored})
    with prompts(app,PAUSE):
        open_file(app,w,target)
        original=deepcopy(w.history)
        assert w._restore_edit(1)
        settle(app,w)
        assert w._replacement_strength()==21 and w.history==original
        assert w._restore_edit(3)
        settle(app,w)
        assert w._replacement_strength()==66
        assert w._restore_edit(1)
        settle(app,w)
        w._param("contrast",14)
        w.commit()
        settle(app,w)
        assert w.history[:2]==original[:2] and w.history_index==2 and len(w.history)==3
        assert w.params["lut_amount"]==0 and w.params["contrast"]==14
        w.undo()
        settle(app,w)
        assert w.history_index==1 and w.params["contrast"]==0
        w.redo()
        settle(app,w)
        assert w.params["contrast"]==14 and w._replacement_strength()==21
        check_screen(w)
    assert not errors


def test_link_history_does_not_erase_original_and_survives_switch(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    missing=tmp_path/"old.cube"
    initial=state(missing,47)
    current=catalog.append_edit(initial,catalog.new_state()["snapshot"])
    target=project(tmp_path,paths,{paths[0]:current})
    linked=cube(tmp_path/"replacement.cube")
    pick(monkeypatch,linked)
    with prompts(app,LINK):
        open_file(app,w,target)
        history=deepcopy(w.history)
        w.undo()
        settle(app,w)
        assert w.params["lut_path"]==str(linked) and w.params["lut_amount"]==47
        assert w.history==history and w.history_index==0
        check_screen(w)
        w.focus_path(paths[1]);settle(app,w)
        w.focus_path(paths[0]);settle(app,w)
        assert w.history==history and w.params["lut_path"]==str(linked)
        w.redo()
        settle(app,w)
        assert not w.params["lut_path"] and w.history==history
        w.undo()
        settle(app,w)
        assert w.params["lut_path"]==str(linked) and w.history==history
        saved=tmp_path/"linked.qystudio"
        catalog.save_project(saved,*w._save_args())
        open_file(app,w,saved)
    assert w.params["lut_path"]==str(linked) and w.params["lut_amount"]==47
    assert w.history[0][0]["lut_path"]==str(missing)
    assert w.history[1][0]["lut_path"]==str(linked)
    assert not errors


def test_history_previews_use_only_explicit_photo_choice_and_keep_original_values(
        app,studio,paths,tmp_path,monkeypatch):
    from qingying.history_panel import History
    from tests.test_library_review import wait_for
    w,errors=studio
    missing=tmp_path/"missing.cube"
    old=catalog.append_edit(catalog.new_state(),state(missing,17,.2)["snapshot"])
    stored=catalog.append_edit(old,state(missing,37,.4)["snapshot"])
    target=project(tmp_path,paths,{paths[0]:stored})
    with prompts(app,PAUSE):
        open_file(app,w,target)
        w.undo();settle(app,w)
        original=deepcopy(w.history)
        for linked in (False,True):
            if linked:
                pick(monkeypatch,cube(tmp_path/"linked.cube"))
                w.lut_load.click()
                settle(app,w)
                assert w.params["lut_amount"]==37
            panel=History(w)
            panel.show()
            try:
                panel.steps.setCurrentRow(1)
                wait_for(app,lambda: 1 in panel.frames and panel.current in panel.frames)
                note="LUT 已重连" if linked else "LUT 已暂停"
                assert note in panel.status.text()
                assert w.history[:3]==original[:3]
                assert w.history[1][0]["lut_amount"]==17
                assert w.history[1][0]["lut_path"]==str(missing)
            finally:
                panel.reject()
                panel.stop()
                panel.deleteLater()
    assert not errors
