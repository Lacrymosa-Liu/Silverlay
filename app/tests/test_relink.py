"""Real Qt recovery decisions for moved, unidentified and replaced sources."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import os
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

from qingying import batch, catalog, engine, export_resume, recipe
from qingying.relink import RelinkPrompt
from tests.test_library_review import app, studio, paths, settle, wait_for


@contextmanager
def identify(app, *steps):
    """Inspect the real modal UI and drive its default and explicit choices."""
    pending=list(steps)
    observed=[]
    timer=QTimer()
    def respond():
        panel=app.activeModalWidget()
        if not isinstance(panel,RelinkPrompt):
            return
        observed.append((panel.source.text(),panel.candidate.text(),panel.cancel.isDefault(),
                         panel.checked.isChecked(),panel.confirm.isEnabled()))
        step=pending.pop(0) if pending else "cancel"
        if step=="default":
            QTest.keyClick(panel,Qt.Key.Key_Return)
        elif step=="cancel":
            panel.cancel.click()
        else:
            panel.checked.click()
            if callable(step):
                step()
            panel.confirm.click()
    timer.timeout.connect(respond)
    timer.start(15)
    try:
        yield observed
    finally:
        timer.stop()
    assert not pending and len(observed)==len(steps)
    assert all(row[2:]==(True,False,False) for row in observed)


def save(app,w,target,monkeypatch):
    monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**kw:(str(target),""))
    assert w.save_whole_project(save_as=True)
    settle(app,w)
    assert target.exists()


def point(app,w,old,new,monkeypatch):
    monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *a,**kw:(str(new),""))
    w.relink(old)
    settle(app,w)


def order(app,w,paths):
    a,b,c,d=paths
    w.open_paths(paths)
    settle(app,w)
    w.set_workspace(0)
    w.mark_photos("flag","keep",[b,c])
    w.mark_photos("rating",5,[b,c])
    w.mark_photos("note","客户一 已确认",[b])
    w.apply_filter("keep")
    w.select_visible(force=True)
    assert w.current_path==a and w.selected_paths()==[b,c]
    assert not w.records[b]["sha256"]


def move(path,folder):
    folder.mkdir(parents=True,exist_ok=True)
    return Path(path).rename(folder/Path(path).name)


def deliver(app,w,folder,paths):
    options=batch.Output(str(folder),".png",template="{num}",depth=8)
    w.start_batch("export",w.job_items(paths),output=options,anonymous=True)
    settle(app,w)
    w.batch_dialog.hide()
    return w.batch_dialog


def test_unknown_source_requires_explicit_consent_and_retry_keeps_number(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    a,b,c,d=paths
    order(app,w,paths)
    moved=move(b,tmp_path/"原单备份")
    other=tmp_path/"其他订单"/moved.name
    other.parent.mkdir()
    Image.new("RGB",(96,64),"red").save(other)
    project=tmp_path/"选片.qystudio"
    save(app,w,project,monkeypatch)
    out=tmp_path/"客户交付"
    queue=deliver(app,w,out,[b,c])
    assert [(r.item.number,r.status) for r in queue.rows]==[(1,"failed"),(2,"done")]
    delivered=(out/"002.png").read_bytes()
    assert w._needs_relink(b)
    def before():
        return deepcopy((w.records,w.states,w.project_version,w.selected_paths(),w._order_actions,
                         w._redo_order_actions,w.paths,w.current_path,w.import_order,queue.rows[0].item))
    original=before()
    with identify(app,"default") as seen:
        point(app,w,b,other,monkeypatch)
    assert seen[0][:2]==(str(Path(b).relative_to(tmp_path)),str(other.relative_to(tmp_path)))
    assert before()==original
    w.retry_batch()
    settle(app,w)
    assert w.batch_dialog is queue and not (out/"001.png").exists()
    with identify(app,"confirm"):
        point(app,w,b,moved,monkeypatch)
    dest=str(moved)
    assert w.batch_dialog is queue and queue.rows[0].item.path==dest
    assert not queue.rows[0].item.requires_relink
    assert not (out/"001.png").exists()
    assert queue.table.item(0,0).text()=="照片 001" and dest not in queue.table.item(0,3).toolTip()
    assert w.records[dest]=={**original[0][b],"sha256":engine.hash_file(moved)}
    assert w.import_order==[a,dest,c,d]
    w.undo_mark()
    assert w.records[dest]["note"]==""
    w.redo_mark()
    assert w.records[dest]["note"]=="客户一 已确认"
    save(app,w,project,monkeypatch)  # Save As to the SAME project must retain the queue.
    w.retry_batch()
    settle(app,w)
    assert [(r.item.number,r.status) for r in w.batch_dialog.rows]==[(1,"done")]
    assert (out/"002.png").read_bytes()==delivered
    assert Image.open(out/"001.png").getpixel((0,0))==Image.open(moved).getpixel((0,0))
    assert not w.thumbs.errors and not errors


def test_changed_candidate_between_preview_and_confirmation_is_rejected(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    order(app,w,paths)
    b=paths[1]
    moved=move(b,tmp_path/"移动")
    save(app,w,tmp_path/"订单.qystudio",monkeypatch)
    before=deepcopy(w.records)
    with identify(app,lambda:moved.write_bytes(Path(paths[2]).read_bytes())):
        point(app,w,b,moved,monkeypatch)
    assert len(errors)==1 and "核对期间" in errors[0]
    assert w.records==before and b in w.paths and str(moved) not in w.paths


def test_known_digest_has_no_override_and_migrated_project_detaches_old_retry(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    order(app,w,paths)
    a,b,c,d=paths
    project=tmp_path/"初稿.qystudio"
    save(app,w,project,monkeypatch)
    old_digest=w.records[b]["sha256"]
    assert old_digest
    moved=move(b,tmp_path/"移动")
    other=tmp_path/"其他订单"/moved.name
    other.parent.mkdir()
    other.write_bytes(Path(d).read_bytes())
    queue=deliver(app,w,tmp_path/"旧目录",[b,c])
    with identify(app):
        point(app,w,b,other,monkeypatch)
        assert errors and "照片内容已经变化" in errors.pop()
        assert w.records[b]["sha256"]==old_digest and queue.rows[0].item.path==b
        point(app,w,b,moved,monkeypatch)
    dest=str(moved)
    assert w.records[dest]["sha256"]==old_digest and w.current_path==dest
    clone=tmp_path/"另一目录"/"另存.qystudio"
    save(app,w,clone,monkeypatch)
    assert queue.retry.isHidden() and "原项目" in queue.table.item(0,3).text()
    w.retry_batch()
    settle(app,w)
    assert w.batch_dialog is queue and not (tmp_path/"旧目录"/"001.png").exists()
    assert not export_resume.recent(export_resume.Scope.current(w),w.paths)
    assert b in catalog.open_project(project).paths
    migrated=catalog.open_project(clone)
    assert dest in migrated.paths and migrated.records[dest]==w.records[dest]
    assert migrated.records[dest]["note"]=="客户一 已确认"
    assert not errors


def test_one_confirmation_never_approves_another_failed_row(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    order(app,w,paths)
    _,b,c,d=paths
    moved=move(b,tmp_path/"移走")
    moved_d=move(d,tmp_path/"移走")
    save(app,w,tmp_path/"已移走.qystudio",monkeypatch)
    out=tmp_path/"交付"
    deliver(app,w,out,[b,c,d])
    Path(d).write_bytes(Path(c).read_bytes())  # A different shot appears at D's original path.
    with identify(app,"confirm","cancel"):
        point(app,w,b,moved,monkeypatch)
        w.retry_photo(d)
        settle(app,w)
    w.retry_batch()
    settle(app,w)
    assert [(r.item.number,r.status) for r in w.batch_dialog.rows]==[(1,"done"),(3,"failed")]
    assert {f.name for f in out.iterdir()}=={"001.png","002.png"}
    assert w._needs_relink(d) and d in w.records and not w.records[d]["sha256"]
    with identify(app,"confirm"):
        point(app,w,d,moved_d,monkeypatch)
    w.retry_batch()
    settle(app,w)
    assert [(r.item.number,r.status) for r in w.batch_dialog.rows]==[(3,"done")]
    assert Image.open(out/"003.png").getpixel((0,0))==Image.open(moved_d).getpixel((0,0))
    assert not errors


def test_same_name_changed_before_first_save_cannot_gain_identity_through_reopen(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    Image.new("RGB",(96,64),"orange").save(paths[1],compress_level=0)
    order(app,w,paths)
    a,b,c,d=paths
    old=Path(b)
    original=old.stat()
    moved=move(b,tmp_path/"原订单")
    # A real replacement image with the same dimensions, size and mtime.
    Image.new("RGB",(96,64),"red").save(old,compress_level=0)
    os.utime(old,ns=(original.st_atime_ns,original.st_mtime_ns))
    assert old.stat().st_size==original.st_size and old.stat().st_mtime_ns==original.st_mtime_ns
    assert not catalog.matches_stamp(b,w._import_stamps[b])
    project=tmp_path/"迁移项目.qystudio"
    save(app,w,project,monkeypatch)
    assert w._needs_relink(b) and not catalog.open_project(project).records[b]["sha256"]
    old.write_bytes(Path(d).read_bytes())
    w.open_studio(str(project))
    settle(app,w)
    w.focus_path(b)
    settle(app,w)
    assert w._needs_relink(b) and w.current_path!=b
    side=tmp_path/"错误配方.json"
    recipe.save_recipe(side,engine.load_document(b),{"exposure":.3})
    w.open_recipe(str(side))
    settle(app,w)
    assert errors.pop()==catalog.UNVERIFIED_SOURCE and w.current_path!=b
    save(app,w,project,monkeypatch)
    assert not catalog.open_project(project).records[b]["sha256"]
    moved.replace(old)
    with identify(app,"confirm"):
        w.retry_photo(b)
        settle(app,w)
    assert w.current_path==b and w.records[b]["sha256"]==engine.hash_file(b)
    assert not errors


def test_unsaved_recovery_keeps_import_stamps_and_published_projects_do_not(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    order(app,w,paths)
    _,b,c,d=paths
    w.backup_changes()
    wait_for(app,lambda: w.backup_job is None and w.project_backup.exists())
    recovery=w.project_backup.with_name("恢复.qystudio")
    recovery.write_bytes(w.project_backup.read_bytes())
    stamps=catalog.open_project(recovery).import_stamps
    assert b in stamps and c in stamps
    move(b,tmp_path/"原订单")
    Path(b).write_bytes(Path(d).read_bytes())
    w.open_studio(str(recovery),recovered=True)
    settle(app,w)
    assert w._needs_relink(b) and not w._needs_relink(c)
    project=tmp_path/"新项目.qystudio"
    save(app,w,project,monkeypatch)
    assert "import_stamps" not in catalog.read_json(project)
    assert catalog.open_project(project).records[c]["sha256"]==engine.hash_file(c)
    assert not catalog.open_project(project).records[b]["sha256"] and not errors


def test_old_receipt_does_not_verify_an_unidentified_original(app,studio,paths,tmp_path):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    folder=tmp_path/"原订单"
    deliver(app,w,folder,paths[:1])
    original=(folder/"001.png").read_bytes()
    scope=export_resume.Scope.current(w)
    ticket=export_resume.recent(scope,paths)[0]
    item=batch.Item.from_pair(paths[0],requires_relink=True)
    plan=export_resume.Delivery(scope,ticket.output,[item],ticket=ticket,anonymous=True)
    result=plan.run(partial(batch.export_item,options=ticket.output))[0]
    assert result.status=="failed" and result.source_error
    assert result.message==catalog.UNVERIFIED_SOURCE and not errors
    assert (folder/"001.png").read_bytes()==original


def test_replacement_between_click_and_decode_does_not_gain_a_hash(
        app,studio,paths,tmp_path,monkeypatch):
    from qingying import ui
    w,errors=studio
    order(app,w,paths)
    a,b,_,d=paths
    original=ui.load_document
    def changed(path):
        if str(path)==b:
            move(b,tmp_path/"拍摄原图")
            Path(b).write_bytes(Path(d).read_bytes())
        return original(path)
    monkeypatch.setattr(ui,"load_document",changed)
    w.clear_filters()
    w.focus_path(b)
    settle(app,w)
    assert w.current_path==a and w._needs_relink(b)
    assert not w.records[b]["sha256"] and not errors


def test_legacy_recovery_without_hash_or_file_attributes_needs_review(
        app,studio,paths,tmp_path):
    w,errors=studio
    target=tmp_path/"旧版副本.qystudio"
    info={paths[0]:{**catalog.default_info(),"flag":"keep","note":"已有选片意见"}}
    catalog.save_project(target,paths[:1],info,{},paths[0],recovery=True,verify=False)
    w.open_studio(str(target),recovered=True)
    settle(app,w)
    assert w._needs_relink(paths[0]) and w.doc is None
    assert w.records[paths[0]]==info[paths[0]] and not errors
