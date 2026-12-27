"""A resumed delivery verifies bytes, edits and scope before skipping a raster."""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
import json
import threading
import uuid

import numpy as np
from PIL import Image
import pytest
from PySide6.QtWidgets import QFileDialog

from qingying import batch, catalog, engine, export_resume as er, local_masks, recipe
from qingying.dialogs import ExportPanel
from tests.test_library_review import app, paths, studio, settle, wait_for


@pytest.fixture
def scope(tmp_path):
    return er.Scope(tmp_path/"settings"/"Delivery","project-a","session-a")


@pytest.fixture
def output(tmp_path):
    return batch.Output(str(tmp_path/"交付"),".jpg",depth=8,template="{num}_proof",sidecar=True)


def make_items(paths):
    return [batch.Item.from_pair(p,engine.hash_file(p),number=n) for n,p in enumerate(paths,1)]


def export(scope,output,items,ticket=None,progress=None,cancel=lambda:False,anonymous=False):
    d=er.Delivery(scope,output,items,ticket=ticket,anonymous=anonymous)
    return d.run(partial(batch.export_item,options=output,sources=[r.path for r in items]),
                 cancel=cancel,progress=progress)


def snapshot(directory):
    return {p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in Path(directory).iterdir() if p.is_file()}


def test_interrupt_after_publication_reuses_verified_file_and_repairs_missing_json(
        scope,output,paths,monkeypatch):
    items=make_items(paths)

    class PowerLoss(BaseException):
        pass

    def sudden(item,**options):
        result=batch.export_item(item,output,**options)
        if item.number==2:
            raise PowerLoss()
        return result

    with pytest.raises(PowerLoss):
        er.Delivery(scope,output,items).run(sudden)
    before=snapshot(output.directory)
    assert len(before)==4
    ticket=er.recent(scope,paths)[0]
    assert ticket.finished==1 and len(ticket.numbers)==4
    seen=[]
    publish=engine.export_document
    def measured(doc,*args,**kwargs):
        seen.append(doc.path)
        return publish(doc,*args,**kwargs)
    monkeypatch.setattr(engine,"export_document",measured)
    results=export(scope,output,items,ticket)
    assert [r.status for r in results]==["verified","verified","done","done"]
    assert seen==paths[2:]
    completed=snapshot(output.directory)
    assert len(completed)==8 and all(completed[n]==v for n,v in before.items())
    side=Path(results[1].sidecar)
    side.rename(side.with_suffix(".moved"))
    seen.clear()
    resumed=export(scope,output,items,ticket)
    assert not seen and all(r.status=="verified" for r in resumed)
    assert side.read_bytes()==before[side.name][0] and "补存" in resumed[1].message


@pytest.mark.parametrize("ext,depth,profile",[(".jpg",8,"srgb"),(".png",16,"displayp3"),(".tif",16,"adobergb")])
def test_repeat_delivery_verifies_each_supported_format_and_no_metadata_leak(
        scope,output,paths,ext,depth,profile):
    opts=replace(output,ext=ext,depth=depth,profile=profile,template="{num}",sidecar=False)
    items=make_items(paths[:2])
    first=export(scope,opts,items,anonymous=True)
    assert all(r.status=="done" for r in first)
    old=snapshot(opts.directory)
    ticket=er.recent(scope,paths)[0]
    again=export(scope,opts,items,ticket,anonymous=True)
    assert all(r.status=="verified" for r in again)
    assert snapshot(opts.directory)==old and set(old)=={"001"+ext,"002"+ext}
    data=scope.database.read_bytes()
    assert all(Path(p).name.encode() not in data for p in paths)
    assert b"landmarks" not in data and b"portrait_state" not in data
    with pytest.raises(ValueError):
        er.Delivery(scope,output,items,anonymous=True)


def test_changed_parameters_changed_raster_and_user_edited_recipe_are_never_overwritten(
        scope,output,paths):
    items=make_items(paths)
    first=export(scope,output,items)
    target=Path(first[1].output)
    target.write_bytes(b"external edit")
    side=Path(first[2].sidecar)
    side.write_bytes(b"external recipe")
    original=snapshot(output.directory)
    items[0]=replace(items[0],params={**items[0].params,"exposure":.42})
    ticket=er.recent(scope,paths)[0]
    changed=export(scope,output,items,ticket)
    assert [r.status for r in changed]==["done","done","done","verified"]
    assert all(r.output.endswith("_02.jpg") for r in changed[:3])
    assert recipe.load_recipe(changed[0].sidecar)["params"]["exposure"]==.42
    now=snapshot(output.directory)
    assert all(now[n]==v for n,v in original.items())
    assert all(r.status=="verified" for r in export(scope,output,items,ticket))


def test_subset_keeps_original_numbers_without_widening_and_foreign_project_is_rejected(
        scope,output,paths):
    items=make_items(paths)
    stop=threading.Event()
    def once(n,total,row):
        if row.status=="done":
            stop.set()
    partial_run=export(scope,output,items,progress=once,cancel=stop.is_set)
    assert [r.status for r in partial_run]==["done","cancelled","cancelled","cancelled"]
    ticket=er.recent(scope,paths)[0]
    subset=make_items([paths[3],paths[0]])
    resumed=export(scope,output,subset,ticket)
    assert [(r.item.number,r.status) for r in resumed]==[(4,"done"),(1,"verified")]
    assert not (Path(output.directory)/"002_proof.jpg").exists()
    other=replace(scope,project="project-b")
    assert not er.recent(other,paths)
    old=snapshot(output.directory)
    denied=export(other,output,items,ticket)
    assert all(r.status=="failed" for r in denied)
    assert snapshot(output.directory)==old
    er.forget(scope,ticket.identifier)
    assert not er.recent(scope,paths)
    assert all(r.status=="failed" for r in export(scope,output,items,ticket))
    assert snapshot(output.directory)==old


def test_replaced_input_is_never_marked_verified(scope,output,paths):
    items=make_items(paths[:1])
    result=export(scope,output,items)[0]
    ticket=er.recent(scope,paths)[0]
    old=snapshot(output.directory)
    Path(paths[0]).write_bytes(Path(paths[1]).read_bytes())
    failed=export(scope,output,items,ticket)[0]
    assert failed.source_error and failed.status=="failed"
    assert snapshot(output.directory)==old and Path(result.output).exists()


def test_changed_lut_and_output_transform_trigger_new_versions(
        scope,output,paths,tmp_path):
    file=tmp_path/"color.cube"
    def write(gain):
        file.write_text("LUT_3D_SIZE 2\n"+"".join(
            f"{x*gain} {y} {z}\n" for z in range(2) for y in range(2) for x in range(2)))
    write(.8)
    items=[batch.Item.from_pair(paths[0],pair=({"lut_path":str(file),"lut_amount":82},None))]
    old=export(scope,output,items)[0]
    ticket=er.recent(scope,paths)[0]
    write(.45)
    changed=export(scope,output,items,ticket)[0]
    assert changed.status=="done" and changed.output.endswith("_02.jpg")
    assert engine.hash_file(old.output)!=engine.hash_file(changed.output)
    smaller=export(scope,replace(output,max_edge=48),items,ticket)[0]
    assert smaller.status=="done" and smaller.size==(48,32)
    assert len(er.recent(scope,paths))==2


def test_cancellation_in_publication_hook_removes_temporary_image_and_is_retryable(
        scope,output,paths):
    items=make_items(paths[:1])
    event=threading.Event()
    session=er.Delivery(scope,output,items)
    def publish(item,*,cancel,before_publish):
        def stop(*args):
            before_publish(*args)
            event.set()
        return batch.export_item(item,output,cancel=cancel,before_publish=stop)
    row=session.run(publish,cancel=event.is_set)[0]
    assert row.status=="cancelled" and not list(Path(output.directory).iterdir())
    ticket=er.recent(scope,paths)[0]
    retry=export(scope,output,items,ticket)[0]
    assert retry.status=="done" and retry.output.endswith("001_proof.jpg")


def test_an_external_writer_winning_the_publish_race_preserves_both_versions(
        scope,output,paths):
    items=make_items(paths[:1])
    session=er.Delivery(scope,output,items)
    def compete(item,*,cancel,before_publish):
        def first(temp,target,size,source):
            before_publish(temp,target,size,source)
            if target.name=="001_proof.jpg":
                target.write_bytes(b"client file")
        return batch.export_item(item,output,cancel=cancel,before_publish=first)
    row=session.run(compete)[0]
    assert row.status=="done" and row.output.endswith("_02.jpg")
    assert (Path(output.directory)/"001_proof.jpg").read_bytes()==b"client file"
    resumed=export(scope,output,items,er.recent(scope,paths)[0])[0]
    assert resumed.status=="verified" and resumed.output==row.output


def test_external_change_before_completion_cannot_become_a_trusted_receipt(scope,output,paths):
    items=make_items(paths[:1])
    session=er.Delivery(scope,output,items)
    def replace_after(item,**kwargs):
        result=batch.export_item(item,output,**kwargs)
        Path(result.output).write_bytes(b"swapped file")
        return result
    row=session.run(replace_after)[0]
    assert row.status=="warning"
    resumed=export(scope,output,items,er.recent(scope,paths)[0])[0]
    assert resumed.status=="done" and resumed.output.endswith("_02.jpg")
    assert Path(row.output).read_bytes()==b"swapped file"


def test_hook_io_error_never_publishes_partial_output(scope,output,paths,monkeypatch):
    items=make_items(paths[:1])
    session=er.Delivery(scope,output,items)
    def fail(*args):
        raise OSError("simulated write failure")
    monkeypatch.setattr(session,"_write",fail)
    row=session.run(partial(batch.export_item,options=output))[0]
    assert row.status=="failed" and "simulated" in row.message
    assert not list(Path(output.directory).iterdir())


def test_same_run_cannot_be_resumed_or_forgotten_concurrently(scope,output,paths):
    items=make_items(paths[:1])
    export(scope,output,items)
    ticket=er.recent(scope,paths)[0]
    lock=er._lease(scope,ticket.identifier)
    try:
        assert export(scope,output,items,ticket)[0].status=="failed"
        with pytest.raises(OSError):
            er.forget(scope,ticket.identifier)
    finally:
        lock.unlock()
    assert export(scope,output,items,ticket)[0].status=="verified"


def test_local_settings_storage_failure_cannot_block_an_ordinary_delivery(
        scope,output,paths):
    scope.folder.parent.mkdir(parents=True)
    scope.folder.write_bytes(b"not a directory")
    job=er.Delivery(scope,output,make_items(paths[:1]))
    rows=job.run(partial(batch.export_item,options=output))
    assert rows[0].status=="done" and job.warning and job.ticket is None


def test_smart_and_compound_mask_bytes_roundtrip_and_repair(scope,output,paths):
    item=make_items(paths[:1])[0]
    layer=local_masks.new_mask("radial")
    layer.update(qualifier="luma",combine="subtract",low=52.,high=94.)
    layer["adjust"]["temperature"]=17.
    state=recipe.validate_portrait_state({"masks":[layer],"spots":[
        {"mode":"smart","source":[.3,.4],"target":[.65,.37],"radius":.032,"strength":.7}]})
    item=replace(item,state=state)
    doc=engine.load_document(item.path)
    payload=recipe.recipe_bytes(doc,item.params,state)
    result=export(scope,output,[item])[0]
    assert result.status=="done",result.message
    side=Path(result.sidecar)
    assert side.read_bytes()==payload and json.loads(payload)["version"]==5
    restored=recipe.load_recipe(side)
    assert restored["portrait_state"]==state
    before=engine.render(doc,item.params,portrait_state=state)
    after=engine.render(doc,restored["params"],portrait_state=restored["portrait_state"])
    assert np.array_equal(before,after)
    side.rename(side.with_suffix(".offline"))
    verified=export(scope,output,[item],er.recent(scope,paths)[0])[0]
    assert verified.status=="verified" and side.read_bytes()==payload


def test_sidecar_repair_rejects_replacement_before_verification(scope,output,paths,monkeypatch):
    items=make_items(paths[:1])
    side=Path(export(scope,output,items)[0].sidecar)
    side.rename(side.with_suffix(".offline"))
    ticket=er.recent(scope,paths)[0]
    save=recipe.save_recipe
    def concurrent(target,*args,**kwargs):
        save(target,*args,**kwargs)
        Path(target).write_bytes(b"external recipe")
    with monkeypatch.context() as patch:
        patch.setattr(recipe,"save_recipe",concurrent)
        result=export(scope,output,items,ticket)[0]
    assert result.status=="failed" and "配方" in result.message
    retry=export(scope,output,items,ticket)[0]
    assert retry.status=="done" and Path(retry.output).name=="001_proof_02.jpg"
    assert side.read_bytes()==b"external recipe"


def test_old_unsaved_receipts_are_linked_only_after_the_first_explicit_project_save(
        app,studio,paths,tmp_path,monkeypatch):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    original=er.Scope.current(w)
    settings=batch.Output(str(tmp_path/"first"),".png",template="{num}")
    w.start_batch("export",w.job_items(paths[:2]),output=settings,anonymous=True)
    settle(app,w)
    w.batch_dialog.hide()
    receipt=er.recent(original,paths)[0]
    assert receipt.finished==2
    target=tmp_path/"saved.qystudio"
    monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(target),""))
    assert w.save_whole_project()
    settle(app,w)
    w.new_project()
    assert not er.recent(er.Scope.current(w),paths)
    w.open_studio(str(target))
    settle(app,w)
    assert er.recent(er.Scope.current(w),paths)[0].identifier==receipt.identifier
    # Save As creates a different project, even with identical source files.
    renamed=tmp_path/"second.qystudio"
    monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *a,**k:(str(renamed),""))
    assert w.save_whole_project(save_as=True)
    settle(app,w)
    assert not er.recent(er.Scope.current(w),paths)
    assert not errors


def test_recovery_uses_only_own_backup_ids(app,studio,paths,tmp_path):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    output=batch.Output(str(tmp_path/"anonymous"),".png",template="{num}")
    w.start_batch("export",w.job_items(paths),output=output,anonymous=True)
    settle(app,w)
    w.batch_dialog.hide()
    w.backup_changes()
    wait_for(app,lambda:not w.backup_job and w.project_backup.exists())
    stem=w.project_backup.stem
    old=w.project_backup.read_bytes()
    w.new_project()
    # Emulate a previous interrupted process, whose backup still exists.
    proper=w.work_folder/"Recovery"/(stem+".qystudio")
    proper.write_bytes(old)
    external=tmp_path/proper.name
    external.write_bytes(old)
    unknown=w.work_folder/"Recovery"/"external.qystudio"
    unknown.write_bytes(old)
    assert er.recovered_session(w.work_folder,proper)==stem
    assert er.recovered_session(w.work_folder,external) is None
    assert er.recovered_session(w.work_folder,unknown) is None
    w.open_studio(str(external),recovered=True)
    settle(app,w)
    assert not er.recent(er.Scope.current(w),paths)
    w.open_studio(str(proper),recovered=True)
    settle(app,w)
    assert er.recent(er.Scope.current(w),paths)[0].finished==4
    assert not errors


def test_dialog_resume_keeps_explicit_scope_and_anonymous_choices(app,studio,paths,tmp_path):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    settings=batch.Output(str(tmp_path/"anonymous"),".png",template="{num}")
    w.start_batch("export",w.job_items([paths[2],paths[0]]),output=settings,anonymous=True)
    settle(app,w)
    queue=w.batch_dialog
    assert queue.anonymous and queue.table.item(0,0).text()=="照片 001"
    assert all(Path(p).name not in json.dumps(w.batch_log) for p in paths)
    queue.hide()
    w.selected={paths[0],paths[3]}
    w._selection_ui()
    dialog=ExportPanel(w)
    assert dialog.ticket() is None and dialog.delivery_paths()==[paths[0],paths[3]]
    assert dialog.directory.text()!=settings.directory
    dialog.recent.setCurrentIndex(1)
    assert dialog.anonymous.isChecked() and not dialog.sidecar.isEnabled()
    assert not dialog.template.isEnabled() and dialog.template.text()=="{num}"
    assert dialog.delivery_paths()==[paths[0]]
    assert "002.png" in dialog.sample.text()
    assert dialog.scope.currentData()==[paths[0],paths[3]]
    dialog.scope.setCurrentIndex(dialog.scope.count()-1)
    assert set(dialog.delivery_paths())=={paths[2],paths[0]}
    dialog.recent.setCurrentIndex(0)
    assert dialog.delivery_paths()==paths and dialog.directory.text()!=settings.directory
    dialog.deleteLater()
    assert not errors


def test_dialog_never_includes_unplanned_photos_or_auto_applies_prior_options(
        app,studio,paths,tmp_path):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    settings=batch.Output(str(tmp_path/"sidecars"),".png",template="{num}",sidecar=True)
    w.start_batch("export",w.job_items(paths[:1]),output=settings)
    settle(app,w)
    w.batch_dialog.hide()
    w.selected={paths[2]}
    w._selection_ui()
    panel=ExportPanel(w)
    panel.recent.setCurrentIndex(1)
    assert panel.sidecar.isChecked()
    assert panel.delivery_paths()==[] and not panel.ok.isEnabled()
    panel.anonymous.click()
    assert not panel.sidecar.isEnabled() and not panel.sidecar.isChecked()
    panel.recent.setCurrentIndex(0)
    assert panel.delivery_paths()==[paths[2]] and panel.ok.isEnabled()
    panel.deleteLater()
    assert not errors


def test_restoring_an_old_nonanonymous_ticket_never_disables_the_current_privacy_choice(
        app,studio,paths,tmp_path):
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    options=batch.Output(str(tmp_path/"names"),".jpg",sidecar=True)
    w.start_batch("export",w.job_items(paths[:2]),output=options)
    settle(app,w)
    w.batch_dialog.hide()
    panel=ExportPanel(w)
    panel.anonymous.click()
    panel.recent.setCurrentIndex(1)
    assert panel.anonymous.isChecked() and not panel.sidecar.isChecked()
    assert not panel.sidecar.isEnabled() and panel.settings().template=="{num}"
    assert "新设置" in panel.ok.text() and panel.delivery_paths()==paths[:1]
    panel.deleteLater()
    assert not errors


@pytest.mark.parametrize("policy,status",[("skip","skipped"),("error","failed")])
def test_unverified_collision_policy_is_not_reported_as_verified(scope,output,paths,policy,status):
    items=make_items(paths[:1])
    original=export(scope,output,items)[0]
    Path(original.output).write_bytes(b"manually replaced")
    ticket=er.recent(scope,paths)[0]
    result=export(scope,replace(output,collision=policy),items,ticket)[0]
    assert result.status==status and Path(original.output).read_bytes()==b"manually replaced"
    assert er.recent(scope,paths)[0].finished==0
