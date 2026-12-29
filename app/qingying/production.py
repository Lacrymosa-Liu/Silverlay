"""Connect the project state, export queue and presets to real actions."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

from PySide6.QtWidgets import QFileDialog,QInputDialog,QMessageBox

from . import batch,catalog,engine,people,sync,export_resume
from .canvas import rgb_image
from .dialogs import AutoPanel,ExportPanel,Groups,QueueWindow


class BatchStep(NamedTuple):
    """References into one photo's existing undo stack, never a second copy."""
    before: dict
    after: dict
    previous_report: dict | None
    report: dict | None

    def destination(self,state,redo):
        if not state:
            return None
        history=state["history"]
        current=state["history_index"]
        target=current+(1 if redo else -1)
        if not 0<=target<len(history):
            return None
        # Loading can refresh face metadata. The parameter objects survive,
        # but editing a new branch creates different objects at the same index.
        left=min(current,target)
        if (history[left][0] is self.before and history[left+1][0] is self.after
                and state["snapshot"]==history[current]):
            return target
        return None


class Production:
    def job_items(self,paths):
        self._stash()
        return [batch.Item.from_pair(p,self.records[p].get("sha256",""),
                self.states.get(p,{}).get("snapshot"),i+1,self.records[p]["rating"],
                requires_relink=self._needs_relink(p),import_stamp=self._import_stamps.get(p))
                for i,p in enumerate(paths)]

    def show_queue(self):
        if self.batch_dialog is None:
            self.batch_dialog=QueueWindow(self,"处理队列")
            self.batch_dialog.finish([])
            self.batch_dialog.summary.setText("暂无处理任务")
        self.batch_dialog.show_detail()
        self.batch_dialog.show()
        self.batch_dialog.raise_()
        self.batch_dialog.activateWindow()

    def toggle_batch_edit(self,dialog):
        """Move one step for every changed photo, or leave the whole set alone."""
        if (self.locked() or dialog is not self.batch_dialog or dialog.running
                or self._drag_session or not dialog.edits):
            return
        self._stash()
        targets={}
        for path,step in dialog.edits.items():
            index=step.destination(self.states.get(path),dialog.undone)
            if index is None:
                dialog.edit_message("有照片已移除或另作调整，本批未变更。可在单张历史记录中回退。")
                return
            targets[path]=index
        active=self.current_path
        if active in targets:
            # The normal history path handles a missing LUT or cancelled
            # relink. Do this before touching any other photo.
            if not self._restore_edit(targets[active]):
                return
            self._stash()
        for path,index in targets.items():
            stored=self.states[path]
            if path!=active:
                pair=stored["history"][index]
                self.states[path]={**stored,"snapshot":pair,"history_index":index}
                if catalog.has_edits(pair):
                    self.edited.add(path)
                else:
                    self.edited.discard(path)
            step=dialog.edits[path]
            report=step.report if dialog.undone else step.previous_report
            if report is None:
                self.last_report.pop(path,None)
            else:
                self.last_report[path]=report
            if path not in self.thumbs.errors:
                self.thumbs.invalidate(path)
        if active in targets:
            self.update_report()
        else:
            self._state_changed()
        self.filter_photos()
        dialog.undone=not dialog.undone
        dialog.update_edit_action()
        action="撤销" if dialog.undone else "重做"
        dialog.edit_message(f"已{action} {len(targets)} 张照片的调整，表格保留本批处理记录。")

    def _unfinished(self):
        dialog=self.batch_dialog
        if dialog is None or dialog.running:
            return
        for i,row in enumerate(dialog.rows):
            if row.status in ("failed","cancelled") and i not in self._discarded_retries:
                yield i,row

    def redirect_retries(self,old,new,digest):
        """Retarget outstanding items only after the original was verified."""
        for i,row in self._unfinished():
            if row.item.path!=old:
                continue
            row.item=replace(row.item,path=new,sha256=digest,requires_relink=False,import_stamp=None)
            approved=self._batch_options.get("approved",{})
            if old in approved:
                approved[new]=approved.pop(old)
            table=self.batch_dialog.table
            if not self.batch_dialog.anonymous:
                table.item(i,0).setText(Path(new).name)
                table.item(i,0).setToolTip(new)
            note="原片已重新关联，可重试"
            table.item(i,3).setText(note)
            table.item(i,3).setToolTip(note if self.batch_dialog.anonymous else note+"\n"+row.message)
            if (self.batch_dialog.delivery_note.text()==catalog.UNVERIFIED_SOURCE and
                    not any(self._needs_relink(r.item.path) for _,r in self._unfinished())):
                self.batch_dialog.delivery_note.setText("原片已重新关联，请核对编号后手动重试。")

    def discard_retries(self,paths):
        # Re-importing a file at a removed path must not silently make it
        # eligible for delivery to the previous destination again.
        for i,row in self._unfinished():
            if row.item.path in paths:
                self._discarded_retries.add(i)
                cell=self.batch_dialog.table.item(i,3)
                cell.setText("已从项目移除，不再重试")
                cell.setToolTip(cell.text())
        if self.batch_dialog:
            self.batch_dialog.retry.setVisible(any(self._unfinished()))

    def _detach_delivery_retries(self):
        """A Save As project cannot retry to the prior client's directory."""
        self._last_export=None
        if self.batch_dialog is None or getattr(self,"_batch_mode",None)!="export":
            return False
        outstanding=list(self._unfinished())
        if not outstanding:
            return False
        for i,_ in outstanding:
            self._discarded_retries.add(i)
            cell=self.batch_dialog.table.item(i,3)
            cell.setText("属于原项目，请在原项目继续交付")
            cell.setToolTip(cell.text())
        self.batch_dialog.retry.hide()
        self.batch_dialog.delivery_note.setText("已另存项目。如需交付新项目，请重新选择导出目录。")
        self.batch_dialog.delivery_note.show()
        return True

    def retry_batch(self):
        if self.locked() or self.batch_dialog is None or self.batch_dialog.running:
            return
        failed=[row.item for _,row in self._unfinished()]
        if not failed:
            return
        fresh=[]
        for it in failed:
            if it.path in self.records:
                pair=self.states.get(it.path,{}).get("snapshot")
                if it.path==self.current_path:
                    pair=self.snapshot()
                info=self.records[it.path]
                fresh.append(batch.Item.from_pair(it.path,info["sha256"] or it.sha256,pair,it.number,
                             info["rating"],requires_relink=self._needs_relink(it.path),
                             import_stamp=self._import_stamps.get(it.path)))
        if not fresh:
            self.statusBar().showMessage("这些照片已不在当前项目中。",6000)
            return
        if all(item.requires_relink for item in fresh):
            self.batch_dialog.delivery_note.setText(catalog.UNVERIFIED_SOURCE)
            self.batch_dialog.delivery_note.show()
            self.statusBar().showMessage(catalog.UNVERIFIED_SOURCE,8000)
            return
        self.start_batch(self._batch_mode,fresh,**self._batch_options)

    def start_batch(self,mode,items,**options):
        if not items or self.locked():
            return
        # The source may have failed while a trial or export panel was open.
        items=[replace(it,requires_relink=True) if self._needs_relink(it.path) else it for it in items]
        if mode=="export" and not self._check_export_luts(items):
            return
        delivery=None
        if mode=="export":
            try:
                delivery=export_resume.Delivery(export_resume.Scope.current(self),options["output"],
                              items,ticket=options.get("ticket"),anonymous=options.get("anonymous",False),
                              retry=options.get("resume_retry",False))
                items=delivery.items
            except (ValueError,OSError) as exc:
                self.error(str(exc))
                return
        self._batch_mode=mode
        self._batch_options=options
        self._discarded_retries=set()
        if self.batch_dialog:
            self.batch_dialog.hide()
            self.batch_dialog.deleteLater()
        dialog=self.batch_dialog=QueueWindow(self,{"export":"导出队列","sync":"参数同步","auto":"逐张精修"}[mode])
        active_path=self.current_path
        active_baseline={}
        if mode=="export":
            dialog.delivery_mode(delivery.anonymous,not delivery.new,options["output"])
            operation=partial(batch.export_item,options=options["output"],sources=frozenset(self.paths))
        elif mode=="auto" and "approved" in options:
            from .trial import develop
            operation=partial(develop,options=options)
        elif mode=="sync" and options["preset"].get("version")==2:
            # Only the active editor can subsequently save a relative tweak.
            # Do not retain one extra portrait analysis per queued photograph.
            def operation(item,*,cancel):
                return batch.adjusted(item,cancel=cancel,**options,
                    baseline_out=active_baseline if item.path==active_path else None)
        else:
            operation=partial(batch.adjusted,**options)
        self.queue_button.setEnabled(True)
        dialog.start(items)
        def work():
            if delivery:
                return delivery.run(operation,progress=dialog.progress.emit,cancel=dialog.stop_event.is_set)
            return batch.run(items,operation,progress=dialog.progress.emit,cancel=dialog.stop_event.is_set)
        def done(results):
            changed=False
            active=False
            for row in results:
                update=row.updated
                if update is not None:
                    self.records[update.path]["sha256"]=update.sha256
                    self._import_stamps.pop(update.path,None)
                    if mode=="export" and update.path in self.thumbs.errors:
                        self.thumbs.invalidate(update.path)
                if mode!="export" and update is not None:
                    path=update.path
                    # Detection by itself is a baseline, never the prior
                    # photograph's landmarks or an extra image-space brush.
                    selected=row.item.state.get("face") or update.state.get("face")
                    initial=(row.item.params,{**row.item.state,"face":selected})
                    existing=self.states.get(path) or catalog.new_state(initial)
                    stored=catalog.append_edit(existing,(update.params,update.state))
                    self.states[path]=stored
                    if stored is not existing:
                        changed=True
                        prior=self.last_report.get(path)
                        dialog.edits[path]=BatchStep(stored["history"][-2][0],stored["history"][-1][0],
                                                      prior,row.analysis or prior)
                    if catalog.has_edits(stored["snapshot"]):
                        self.edited.add(path)
                    else:
                        self.edited.discard(path)
                    if row.analysis:
                        self.last_report[path]=row.analysis
                    if row.thumbnail:
                        self.thumbs.edited_frame(path,rgb_image(*row.thumbnail))
                    else:
                        self.thumbs.invalidate(path)
                    if path==self.current_path:
                        self.history=stored["history"]
                        self.history_index=stored["history_index"]
                        self.params,self.portrait=deepcopy(stored["snapshot"])
                        self.faces=people.photo_faces(self.portrait,row.faces or self.faces)
                        if path==active_path and stored is not existing:
                            from .preset_options import remember_batch
                            from .trial import options_for
                            remember_batch(self,options_for(path,options),row.analysis,active_baseline)
                        active=True
                row.thumbnail=None
                row.faces=[]
                if row.source_error:
                    path=row.item.path
                    if row.item.requires_relink:
                        self._flag_unverified(path)
                    else:
                        self.thumbs.invalidate(path,signal=False)
                        self.thumbs.errors[path]=row.message
                        self.refresh_thumb(path)
            if changed:
                self._state_changed()
            if active:
                self._sync_controls()
                self.request_render()
            self.filter_photos()
            self.batch_log=[r.report() for r in results]
            if delivery:
                if delivery.ticket:
                    self._batch_options.update(ticket=delivery.ticket,resume_retry=True)
                if delivery.warning:
                    dialog.delivery_note.setText("请检查本机续导记录" if delivery.anonymous else delivery.warning)
                    dialog.delivery_note.setWordWrap(True)
                if delivery.anonymous:
                    self.batch_log=[dict(number=r.item.number,status=r.status,size=list(r.size),
                         seconds=round(r.seconds,4),output=Path(r.output).name if r.output else "")
                         for r in results]
            dialog.finish(results)
            if any(row.source_error and self._needs_relink(row.item.path) for row in results):
                dialog.delivery_note.setText(catalog.UNVERIFIED_SOURCE)
                dialog.delivery_note.show()
            if any(r.status=="failed" for r in results) or (delivery and delivery.warning):
                dialog.show()
        self.queue_job(mode,work,done,"正在准备处理队列…")

    def export_dialog(self):
        if not self.paths or self.locked():
            return
        if self.pairs.job is not None:
            self.statusBar().showMessage("正在核对 RAW 与 JPEG，请等待结束或在图库关闭配对后再导出",6000)
            return
        panel=ExportPanel(self)
        try:
            if panel.exec():
                self._last_export=panel.settings()
                self._delivery_anonymous=panel.anonymous.isChecked()
                self.start_batch("export",self.job_items(panel.delivery_paths()),output=self._last_export,
                                 ticket=panel.ticket(),anonymous=self._delivery_anonymous)
        finally:
            panel.deleteLater()

    def sync_dialog(self):
        if self.doc is None or self.locked():
            return
        paths=[p for p in self.selected_paths() if p!=self.current_path]
        if not paths:
            self.statusBar().showMessage("按住 Ctrl 另选目标照片，主图带蓝紫色边框",7000)
            return
        dlg=Groups(self,count=len(paths))
        try:
            if dlg.exec():
                preset=dlg.make_preset("主图参数")
                self.start_batch("sync",self.job_items(paths),preset=preset,all_people=dlg.everyone.isChecked())
        except (ValueError,OSError) as exc:
            self.error(str(exc))
        finally:
            dlg.deleteLater()

    def batch_auto_dialog(self):
        paths=self.selected_paths()
        if not paths or self.locked():
            self.statusBar().showMessage("请先在图库或底栏选择照片",6000)
            return
        panel=AutoPanel(self,len(paths))
        try:
            if not panel.exec():
                return
            if panel.proof_job:
                items,settings=panel.proof_job
                self.start_batch("auto",items,**settings)
                return
            opts=panel.options_value()
            everyone=opts.pop("all_people")
            if panel.follow.isChecked():
                from .series_match import reference_for
                master=self.job_items([self.current_path])[0]
                targets=self.job_items(panel.follow_targets)
                strength=panel.follow_amount.number.value()
                def work():
                    return reference_for(master,cancel=lambda:self._disposed)
                def ready(ref):
                    self.start_batch("auto",targets,automatic=opts,all_people=everyone,
                                     reference=ref,match_strength=strength)
                self.queue_job("reference",work,ready,"正在读取主图人物、衣物和环境光色…")
            else:
                self.start_batch("auto",self.job_items(paths),automatic=opts,all_people=everyone)
        finally:
            panel.deleteLater()

    def to_all_people(self):
        if self.locked() or len(self.faces)<2 or not self.portrait.get("face"):
            return
        panel=Groups(self,"people")
        try:
            if panel.exec():
                value=panel.make_preset("同片人物")
                self.use_preset(value,all_people=True,keep_current_person=True)
        except (ValueError,OSError) as exc:
            self.error(str(exc))
        finally:
            panel.deleteLater()

    def use_preset(self,preset,*,all_people=False,keep_current_person=False):
        if self.locked() or self.doc is None:
            return
        from .preset_library import render_application
        self.commit()
        p,s=self.snapshot()
        faces=deepcopy(self.faces)
        source=self.preview
        proxy=engine.prepare_preview(source,480)
        baseline={}
        def work():
            applied,_=render_application(proxy,p,s,faces,preset,all_people,
                                         measure_doc=source,keep_current_person=keep_current_person,
                                         baseline_out=baseline)
            return applied
        def done(result):
            params,state,warnings=result
            if (params,state)!=(p,s):
                self.params,self.portrait=params,state
                self.faces=people.photo_faces(self.portrait,faces)
                self._sync_controls()
                self.commit()
                if not keep_current_person:
                    from .preset_options import remember
                    remember(self,preset,baseline)
                self.request_render()
            if warnings:
                self.statusBar().showMessage(" · ".join(warnings),8000)
        self.queue_job("preset",work,done,"正在核对预设与当前照片…")

    def preset_menu(self):
        if self.locked():
            return
        from .preset_library import PresetLibrary
        library=PresetLibrary(self)
        try:
            if not library.exec() or library.application is None:
                return
            mode,preset,everyone=library.application
            if self.current_path!=library.master or self.locked():
                self.statusBar().showMessage("当前照片已切换，请重新打开预设库",6000)
                return
            if mode=="current":
                self.use_preset(preset,all_people=everyone)
            elif library.targets==self.selected_paths():
                self.start_batch("sync",self.job_items(library.targets),preset=preset,all_people=everyone)
            else:
                self.statusBar().showMessage("选中范围已经改变，请重新选择照片",6000)
        finally:
            library.shutdown()

    def save_preset(self,*,parent=None):
        if self.doc is None or self.locked():
            return
        panel=Groups(parent or self,"save")
        try:
            if panel.exec():
                value=panel.make_preset(panel.name.text())
                path=sync.save_preset(self.work_folder/"Presets",value)
                self.statusBar().showMessage("预设已保存  ·  "+value["name"],6000)
                return path
        except (ValueError,OSError) as exc:
            self.error(str(exc))
        finally:
            panel.deleteLater()

    def import_preset(self,path=None,*,parent=None):
        if self.locked():
            return
        if not path:
            path,_=QFileDialog.getOpenFileName(parent or self,"导入本地预设","","Silverlay 预设 (*.qypreset)")
        if path:
            try:
                preset=sync.load_preset(path)
                local=sync.save_preset(self.work_folder/"Presets",preset)
                self.statusBar().showMessage("已加入预设  ·  "+preset["name"],7000)
                return local
            except (ValueError,OSError) as exc:
                self.error(str(exc))

    def export_preset(self,preset,*,parent=None):
        from .preset_library import export_name
        path,_=QFileDialog.getSaveFileName(parent or self,"导出预设",export_name(preset["name"]),
                                           "Silverlay 预设 (*.qypreset)",
                                           options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        if not path.lower().endswith(".qypreset"):
            path+=".qypreset"
        try:
            catalog.protect_sources(path,self.paths)
            target=Path(path)
            exists=target.exists()
            if exists and QMessageBox.question(parent or self,"替换已有预设",
                    f"{target.name} 已存在，要替换此预设文件吗？",
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel)!=QMessageBox.StandardButton.Yes:
                return
            catalog.atomic_json(target,sync.validate_preset(preset),max_size=256*1024,replace=exists)
            self.statusBar().showMessage(f"已导出预设  ·  {target.name}",6000)
            return target
        except (OSError,ValueError) as exc:
            self.error(str(exc))

    def rename_preset(self,path,preset,*,parent=None):
        title,ok=QInputDialog.getText(parent or self,"预设名称","名称",text=preset["name"])
        if ok:
            try:
                catalog.protect_sources(path,self.paths)
                if sync.load_preset(path)!=preset:
                    raise ValueError("此预设已在其他窗口修改，请刷新后重试")
                catalog.atomic_json(path,sync.validate_preset({**preset,"name":title}),max_size=256*1024)
                return path
            except (ValueError,OSError) as exc:
                self.error(str(exc))

    def retire_preset(self,path,*,parent=None,restore=False):
        from .preset_library import change_archive
        if not restore and QMessageBox.question(parent or self,"移出预设",
                "移出列表并在本地归档该预设？可在预设库的“已归档”中恢复。",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)!=QMessageBox.StandardButton.Yes:
            return
        try:
            catalog.protect_sources(path,self.paths)
            return change_archive(path,self.work_folder/"Presets",restore)
        except (OSError,ValueError) as exc:
            self.error(str(exc))
