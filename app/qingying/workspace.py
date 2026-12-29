"""State transitions for a multi-photo workspace, separate from the renderer."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import time
import uuid

from PySide6.QtCore import (QItemSelectionModel,QSize,QThreadPool,
                            QTimer,Qt)
from PySide6.QtGui import QIcon,QPixmap
from PySide6.QtWidgets import (QApplication,QFileDialog,QInputDialog,QMenu,QMessageBox,
                              QPushButton,QToolButton)

from . import catalog,engine,recipe,people,theme
from .gallery import Thumbnails,ROLE
from . import lut_recovery
from .shell import tool
from .storage import data_directory
from .proof_dialog import ClientProofs
from .canvas import rgb_image

NO_UPDATE=QItemSelectionModel.SelectionFlag.NoUpdate


def photo_filter():
    return "照片 ("+" ".join("*"+ext for ext in sorted(engine.SUPPORTED_EXTENSIONS))+");;所有文件 (*)"


class Workspace(lut_recovery.LutRecovery,ClientProofs):
    def setup_workspace(self):
        self._reset_lut_choices()
        self.records={}
        self._import_stamps={}
        self.edited=set()
        self.info_cache={}
        self.view_index={}
        self.selected=set()
        self.import_order=[]
        self.active_filter="all"
        self.shown=[]
        self.project_path=None
        self.project_version=0
        self.saved_project_version=0
        self.selection_lock=False
        self.work_folder=data_directory()
        self.work_id=uuid.uuid4().hex
        self._delivery_session=self.work_id
        self._delivery_anonymous=False
        from .pair_controls import PairControls
        self.pairs=PairControls(self)
        self.thumbs=Thumbnails(self)
        self.thumbs.changed.connect(self.refresh_thumb)
        self._person_key=None
        self._load_problem=""
        self._loading_recipe=False
        self._queued_open=None
        self.problem_timer=QTimer(self)
        self.problem_timer.setSingleShot(True)
        self.problem_timer.timeout.connect(self._refresh_problems)
        self.recovery_timer=QTimer(self)
        self.recovery_timer.setSingleShot(True)
        self.recovery_timer.timeout.connect(self.backup_changes)
        self.recovery_pool=QThreadPool(self)
        self.recovery_pool.setMaxThreadCount(1)
        self.backup_job=None
        self.project_backup=self.work_folder/"Recovery"/(self.work_id+".qystudio")
        self._disposed=False
        self.batch_dialog=None
        self._batch_mode=None
        self.batch_log=[]
        self._culling_review=None
        self._survey_order=()
        self._discarded_retries=set()
        self.last_report={}
        self._last_export=None
        self.pending_restore=None
        self._order_actions=[]
        self._redo_order_actions=[]
        self._strip_preferences={}
        self._strip_visible=None
        self.focus_view=False

    def refresh_thumb(self,path):
        if self._disposed:
            return
        row=self.view_index.get(path)
        if row is None:
            return
        for view in (self.filmstrip,self.gallery):
            item=view.item(row)
            if item:
                item.setToolTip(path+("\n"+self.thumbs.errors[path] if path in self.thumbs.errors else ""))
                if view.isVisible():
                    view.viewport().update(view.visualItemRect(item))
        if self.survey.isVisible():
            self.survey.update()
        if self.active_filter=="problem" and (path in self.thumbs.errors)!=(path in self.shown):
            # One refresh for a group of thumbnail results. Never re-enter
            # filtering while an item is being painted or a project is reset.
            if not self.problem_timer.isActive():
                self.problem_timer.start(35)

    def _refresh_problems(self):
        if not self._disposed and self.active_filter=="problem":
            self.filter_photos()

    def _needs_relink(self,path):
        # Blank hashes are expected on import. Only a lost/failed source or
        # an unresolved saved record needs a photographer's decision.
        return (path in self.thumbs.errors and path in self.records
                and not self.records[path]["sha256"])

    def _pending_relinks(self):
        return frozenset(path for path in self.thumbs.errors if self._needs_relink(path))

    def _check_import(self,path):
        if self._needs_relink(path):
            return False
        if (path in self.records and not self.records[path]["sha256"] and
                not catalog.matches_stamp(path,self._import_stamps.get(path))):
            self._flag_unverified(path)
            return False
        return True

    def _flag_unverified(self,path):
        self._culling_review=None
        if path not in self.thumbs.errors:
            self.thumbs.invalidate(path,signal=False)
        self.thumbs.errors[path]=catalog.UNVERIFIED_SOURCE
        self.refresh_thumb(path)

    def retry_photo(self,path):
        if self.locked() or path not in self.records:
            return
        if not self._check_import(path):
            if Path(path).is_file():
                self._relink_candidate(path,path)
            else:
                self.statusBar().showMessage("原片仍不在原位置，请右键选择「重新关联原片」",6500)
            return
        # Force a developed preview so a replaced original is rechecked
        # against its fingerprint even if the photo has no previous edits.
        self.thumbs.invalidate(path,signal=False)
        self.thumbs.get(path,large=True)
        self.statusBar().showMessage("正在重新读取  "+Path(path).name,3500)

    def _state_changed(self):
        if not self.paths or self._disposed:
            return
        self.project_version+=1
        self.recovery_timer.start(1750)
        self.update_title()

    def update_title(self):
        title=Path(self.project_path).stem if self.project_path else "未命名项目"
        dirty=self.saved_project_version!=self.project_version
        self.project_button.setText(self.project_button.fontMetrics().elidedText(
            title+("  ·" if dirty else ""),Qt.TextElideMode.ElideMiddle,150))
        self.project_button.setToolTip((self.project_path or "本地项目")+("\n有未保存的调整" if dirty else ""))
        name=Path(self.current_path).name if self.current_path else title
        self.setWindowTitle(f"Silverlay  ·  {name}{' *' if dirty or self.dirty() else ''}")

    def _refresh_views(self,reset=False):
        self.pairs.catalog_changed()
        self.selection_lock=True
        try:
            self.view_index={path:i for i,path in enumerate(self.paths)}
            for view in (self.gallery,self.filmstrip):
                view.blockSignals(True)
                if reset:
                    view.clear()
                for i in range(view.count(),len(self.paths)):
                    view.add_path(self.paths[i])
                view.blockSignals(False)
            current=self.folder_list.currentData() or ""
            self.folder_list.blockSignals(True)
            self.folder_list.clear()
            self.folder_list.addItem("全部文件夹","")
            for folder in sorted({str(Path(p).parent) for p in self.paths}):
                self.folder_list.addItem(Path(folder).name or folder,folder)
                self.folder_list.setItemData(self.folder_list.count()-1,folder,Qt.ItemDataRole.ToolTipRole)
            self.folder_list.setCurrentIndex(max(0,self.folder_list.findData(current)))
            self.folder_list.blockSignals(False)
        finally:
            self.selection_lock=False
        self.filter_photos()

    def selection_changed(self,view):
        if self.selection_lock or self._disposed:
            return
        self.selected={i.data(ROLE) for i in view.selectedItems() if not i.isHidden()}
        self._selection_ui(view)

    def selected_paths(self):
        return [p for p in self.shown if p in self.selected]

    def _workspace_chrome(self):
        # Project and recovery actions remain reachable before the first import.
        home=(not self.paths and self.doc is None and self.workspace_stack.currentIndex()==1
              and not self.sidebar.isEnabled())
        if home and not self.sidebar.isHidden():
            self.start_import.setFocus()
        focus=self.focus_view and not home
        self.topbar.setVisible(not focus)
        self.focus_button.setVisible(self.doc is not None and self.workspace_stack.currentIndex()==1)
        self.exit_focus.setVisible(focus)
        self.home_help.setVisible(home)
        self.canvas_stack.setCurrentIndex(0 if home else 1)
        for widget in (*self.mode_buttons,self.open_button,self.queue_button,self.search_button,
                       self.save_button,self.export_separator,self.export_button,self.canvas_toolbar):
            widget.setVisible(not home)
        for widget in (self.strip,self.sidebar,self.tool_rail):
            widget.setVisible(not home and not focus)
        self._sync_strip()
        if home:
            self.start_apply.setEnabled(self.film_available)
            self.start_film_bar.setEnabled(self.film_available)
            if not self.film_available:
                self.start_film_status.setText("本机胶片组件不可用。仍可导入照片进行精修。")
                self.start_apply.setToolTip(self.film_backend_text)

    def _sync_caption(self):
        targets=getattr(self,"_sync_targets",0)
        if getattr(self,"_short_window",False):
            text=f"同步 {targets}" if targets else "同步"
        else:
            text=f"同步到 {targets} 张" if targets else "同步到选中"
        self.sync_button.setText(text)

    def _selection_ui(self,origin=None):
        if self.selection_lock:
            return
        self._workspace_chrome()
        picked=self.selected_paths()
        rows=[self.view_index[p] for p in picked if p in self.view_index]
        self.selection_lock=True
        try:
            for view in (self.gallery,self.filmstrip):
                if view is origin:
                    continue
                previous=view.blockSignals(True)
                try:
                    view.select_rows(rows)
                    if self.current_path in self.view_index and view is self.filmstrip:
                        view.setCurrentRow(self.view_index[self.current_path],NO_UPDATE)
                finally:
                    view.blockSignals(previous)
                view.viewport().update()
        finally:
            self.selection_lock=False
        n=len(picked)
        total=len(self.shown)
        state=Qt.CheckState
        self.select_button.setCheckState(state.Unchecked if not n else
                                         state.Checked if n==total else state.PartiallyChecked)
        self.select_button.setEnabled(bool(total))
        self._strip_count=f"{n} / {total}"
        self._selection_caption()
        caption=f"已选 {n} 张，共 {total} 张"
        action="取消选择" if n and n==total else "全选筛选结果  Ctrl+A"
        self.select_button.setAccessibleName(f"{caption}。{action}")
        self.select_button.setToolTip(f"{caption}。{action}")
        targets=n-int(self.current_path in picked)
        self.sync_button.setEnabled(bool(self.doc and targets))
        self._sync_targets=targets if self.doc else 0
        self._sync_caption()
        self.sync_button.setToolTip(f"从主图同步至 {targets} 张目标照片   Ctrl+Shift+S" if self.doc and targets
                                   else "按住 Ctrl 选择目标照片，主图保持不变")
        self.sync_button.setAccessibleName(self.sync_button.toolTip())
        self.batch_auto_button.setEnabled(bool(n))
        self.batch_auto_button.setText(f"批量精修 {n}" if n>1 else "批量精修")
        self.batch_auto_button.setToolTip(f"逐张分析选中的 {n} 张照片，可先试修对照" if n else "请先在底栏选择照片")
        self.batch_auto_button.setAccessibleName(self.batch_auto_button.toolTip())
        self.export_button.setEnabled(bool(self.paths) and not self.locked())
        self.save_button.setEnabled(bool(self.paths) and not self.locked())
        self.proof_button.setEnabled(bool(self.paths) and not self.locked())
        self.xmp_button.setEnabled(bool(picked) and not self.locked())
        first=self.current_path if self.current_path in self.selected else (picked[0] if picked else None)
        self.pairs.update_switch(first if n==1 else None)
        info=self.records.get(first,catalog.default_info())
        self.rating.value=info["rating"]
        self.rating.update()
        self.keep_button.setChecked(info["flag"]=="keep")
        self.reject_button.setChecked(info["flag"]=="reject")
        self.color_button.setIcon(theme.icon("circle",catalog.SWATCHES[info["label"]] if info["label"] else "#AFB2BF"))
        for w in (self.rating,self.keep_button,self.reject_button,self.color_button):
            w.setEnabled(n>0)
        if self.workspace_stack.currentIndex()==2:
            self._set_survey()
        if self.workspace_stack.currentIndex()==0:
            self.file_info.setText(Path(first).name if first else "双击照片进入精修")
            self.file_info.setToolTip(first or "")
            self.photo_info.setText("P 留用    X 排除    0–5 星级    Ctrl 多选")
            self.photo_info.setToolTip("")

    def select_visible(self,force=False):
        self.selected=set(self.shown) if force or len(self.selected)!=len(self.shown) else set()
        self._selection_ui()

    def culling_dialog(self):
        if self.locked():
            return
        if not self.paths:
            self.statusBar().showMessage("请先导入照片，再开始智能选片",5000)
            return
        from .culling_panel import CullingPanel
        panel=CullingPanel(self)
        try:
            if not panel.exec() or not panel.result_paths:
                return
            targets=set(panel.result_paths).intersection(self.records)
            if not targets:
                return
            if not targets.issubset(self.shown):
                self.clear_filters()
            if not targets.issubset(self.shown) and self.pairs.index:
                # Explicit culling selections must not vanish behind a stack.
                self.pairs.show_mode("both")
            self.selected=targets
            self._survey_order=tuple(panel.result_paths) if panel.destination==2 else ()
            self.set_workspace(panel.destination)
            if not panel.destination:
                self.gallery.scrollToItem(self.gallery.item(self.view_index[self.selected_paths()[0]]))
        finally:
            panel.shutdown()

    def mark_photos(self,field,value,paths=None):
        if self.locked():
            return
        paths=list(self.selected_paths() if paths is None else paths)
        if not paths:
            return
        if field=="rating":
            paths=self.pairs.rating_paths(paths)
        before={p:self.records[p][field] for p in paths}
        if all(v==value for v in before.values()):
            return
        for p in paths:
            self.records[p]=catalog.check_info({**self.records[p],field:value})
        self._order_actions=(self._order_actions+[(field,before)])[-50:]
        self._redo_order_actions=[]
        self._state_changed()
        if self.sort_combo.currentData() in ("rating","flag","label"):
            self.sort_photos()
        else:
            self.filter_photos()

    def _restore_mark(self,history,opposite):
        if not history or self.locked():
            return
        field,before=history.pop()
        if isinstance(field,tuple):
            opposite.append((field,{p:{k:self.records[p][k] for k in field} for p in before if p in self.records}))
            for path,v in before.items():
                if path in self.records:
                    self.records[path]={**self.records[path],**v}
        else:
            opposite.append((field,{p:self.records[p][field] for p in before if p in self.records}))
            for path,v in before.items():
                if path in self.records:
                    self.records[path][field]=v
        self._state_changed()
        self.sort_photos()

    def undo_mark(self):
        self._restore_mark(self._order_actions,self._redo_order_actions)

    def redo_mark(self):
        self._restore_mark(self._redo_order_actions,self._order_actions)

    def toggle_flag(self,flag):
        selected=self.selected_paths()
        if selected and all(self.records[p]["flag"]==flag for p in selected):
            flag="none"
        self.mark_photos("flag",flag)

    def label_menu(self):
        menu=QMenu(self)
        for i,name in enumerate(catalog.LABELS):
            menu.addAction(theme.icon("circle",catalog.SWATCHES[i]),name+"色" if name else "清除色标",
                           lambda checked=False,n=i:self.mark_photos("label",n))
        menu.exec(self.color_button.mapToGlobal(self.color_button.rect().bottomLeft()))

    def apply_filter(self,key):
        self.filter_combo.setCurrentIndex(max(0,self.filter_combo.findData(key)))

    def clear_filters(self):
        for w in (self.filter_text,self.filter_combo,self.folder_list):
            w.blockSignals(True)
        self.filter_text.clear()
        self.filter_combo.setCurrentIndex(0)
        self.folder_list.setCurrentIndex(0)
        for w in (self.filter_text,self.filter_combo,self.folder_list):
            w.blockSignals(False)
        self.filter_photos()

    def filter_photos(self,*_):
        if self.selection_lock or not hasattr(self,"filmstrip"):
            return
        key=self.filter_combo.currentData() or "all"
        query=self.filter_text.text()
        folder=self.folder_list.currentData()
        self.active_filter=key
        self.shown=[path for path in self.paths
                    if (not folder or str(Path(path).parent)==folder) and catalog.visible(
                        path,self.records[path],key,query,edited=path in self.edited,
                        problem=path in self.thumbs.errors)]
        self.shown=self.pairs.visible(self.shown)
        visible=set(self.shown)
        dropping=not self.selected.issubset(visible)
        self.selection_lock=True
        try:
            for view in (self.gallery,self.filmstrip):
                view.blockSignals(True)
                view.setUpdatesEnabled(False)
                if dropping:
                    # Hiding a selected row otherwise deselects it one at
                    # a time. Restore the remaining selection after filtering.
                    view.clearSelection()
            for i,path in enumerate(self.paths):
                show=path in visible
                for view in (self.filmstrip,self.gallery):
                    if view.isRowHidden(i)==show:
                        view.setRowHidden(i,not show)
            self.selected.intersection_update(visible)
        finally:
            for view in (self.gallery,self.filmstrip):
                view.blockSignals(False)
                view.setUpdatesEnabled(True)
            self.selection_lock=False
        self.facet_group.setExclusive(False)
        for k,b in self.facets.items():
            b.setChecked(k==key)
        self.facet_group.setExclusive(True)
        self.library_title.setText(self.filter_combo.currentText())
        self.library_count.setText(f"{len(self.shown)} 张")
        self._library_summary()
        self._selection_ui()

    def _library_summary(self):
        n_keep=sum(x["flag"]=="keep" for x in self.records.values())
        n_reject=sum(x["flag"]=="reject" for x in self.records.values())
        self.library_info.setText(f"已留用 {n_keep}  ·  排除 {n_reject}\n共 {len(self.paths)} 张，已调整 {len(self.edited)} 张")

    def sort_photos(self,*_):
        kind=self.sort_combo.currentData()
        if not self.paths:
            return
        key={"rating":lambda p:-self.records[p]["rating"],
             "flag":lambda p:{"keep":0,"none":1,"reject":2}[self.records[p]["flag"]],
             "label":lambda p:self.records[p]["label"] or 9,
             "name":lambda p:Path(p).name.casefold()}.get(kind)
        self.paths=sorted(self.import_order,key=key) if key else self.import_order.copy()
        self._refresh_views(reset=True)
        self._file_caption()

    def tile_size(self,value):
        self.gallery.tile=value
        self.gallery.update_grid()

    def _file_caption(self):
        if self.doc is None or self.workspace_stack.currentIndex()!=1:
            return
        doc=self.doc
        from .framing import final_size
        w,h=final_size(int(doc.metadata.get("original_width",doc.width)),
                       int(doc.metadata.get("original_height",doc.height)),self.portrait.get("frame"))
        index=self.view_index.get(self.current_path,0)+1
        m=doc.metadata
        name=Path(doc.path).name
        self.file_info.setText(f"{index:02}    {name}")
        self.file_info.setToolTip(doc.path)
        key=m.get("camera_model","")
        if len(key)>24:
            key=key[:24]
        if m.get("iso_speed"):
            key+=f"  ISO {float(m['iso_speed']):.0f}"
        self.photo_info.setText(f"{key}   {w} × {h}")
        self.photo_info.setToolTip(doc.icc_note+"\n"+"\n".join(f"{k}   {v}" for k,v in m.items() if k!="raw_wb_matrix"))

    def set_focus_view(self,active):
        if active and (self.doc is None or self.locked() or self.workspace_stack.currentIndex()!=1):
            return
        if self.focus_view==active:
            return
        if active and self.canvas.tool!="pan":
            self.finish_tool()
        self.focus_view=active
        self._workspace_chrome()
        self.canvas.setFocus()
        self.thumbnails_active=not active and self.tabs.currentIndex()==2
        if active:
            self.thumbnail_generation+=1
            self.thumbnail_timer.stop()
            self._queue_directions()
        else:
            self._refresh_style_thumbnails()

    def _strip_context(self):
        if self.workspace_stack.currentIndex()==2:
            return "survey"
        return "single" if len(self.paths)<=1 else "multiple"

    def _selection_caption(self):
        count=getattr(self,"_strip_count","0 / 0")
        self.select_button.setText(count if self._tight_strip() else f"全选  {count}")

    def _tight_strip(self):
        return self.workspace_stack.currentIndex()==1 and self.width()<980

    def _sync_strip(self):
        gallery=self.workspace_stack.currentIndex()==0
        context=self._strip_context()
        narrow=self.workspace_stack.currentIndex()==1 and self.width()<1080
        self.strip_add.setVisible(not narrow)
        self.filter_combo.setVisible(not (narrow and context=="single" and self.filter_combo.currentData()=="all"))
        self.strip_actions.setSpacing(2 if narrow else 5)
        self.strip_actions.setContentsMargins(6 if narrow else 10,4,6 if narrow else 10,4)
        tight=self._tight_strip()
        self._selection_caption()
        self.filter_combo.setFixedWidth(91 if tight else 107)
        self.pair_switch.setFixedWidth(63 if tight else 70)
        for button in (self.keep_button,self.reject_button,self.color_button):
            button.setFixedWidth(26 if tight else 30)
        visible=not gallery and self._strip_preferences.get(context,context!="single" and self.height()>=650)
        self.show_strip.setVisible(not gallery)
        if visible!=self._strip_visible:
            self.filmstrip.setVisible(visible)
            self.show_strip.setIcon(theme.icon("chevron" if visible else "library"))
            hint="收起照片栏" if visible else "展开照片栏"
            self.show_strip.setToolTip(hint)
            self.show_strip.setAccessibleName(hint)
            self._strip_visible=visible

    def toggle_strip(self):
        self._strip_preferences[self._strip_context()]=self.filmstrip.isHidden()
        self._sync_strip()

    def _set_survey(self):
        targets=self.selected_paths()
        if self._survey_order and set(self._survey_order)==set(targets):
            targets=list(self._survey_order)
        else:
            self._survey_order=()
        self.file_info.setText(f"对照 {min(4,len(targets))} 张")
        self.file_info.setToolTip("\n".join(targets[:4]))
        self.photo_info.setText("滚轮联动缩放   ·   双击进入精修")
        self.survey_title.setText("对照前 4 张" if len(targets)>4 else "联动对照")
        if self.survey.targets!=targets[:4]:
            self.survey.set_targets(targets)

    def set_workspace(self,index):
        if self.locked():
            self.mode_buttons[self.workspace_stack.currentIndex()].setChecked(True)
            return
        if self.doc is not None:
            self.commit()
        self.set_focus_view(False)
        self.pairs.leave_comparison(index)
        if index!=1:
            self.finish_tool()
            self._stash()
            self.main_stack_layout.addWidget(self.strip)
            if index==2 and len(self.selected)<2 and len(self.shown)>1:
                current=self.current_path if self.current_path in self.shown else self.shown[0]
                idx=self.shown.index(current)
                self.selected={current,self.shown[idx+1 if idx+1<len(self.shown) else idx-1]}
        else:
            self.editor_strip.addWidget(self.strip)
        was=self.workspace_stack.currentIndex()
        self.workspace_stack.setCurrentIndex(index)
        self.mode_buttons[index].setChecked(True)
        self.thumbnails_active=index==1 and self.tabs.currentIndex()==2
        if not self.thumbnails_active:
            self.thumbnail_generation+=1
            self.thumbnail_timer.stop()
        else:
            self._refresh_style_thumbnails()
        self._selection_ui()
        self._file_caption()
        if index==1 and was==0:
            selected=self.selected_paths()
            if selected and self.current_path not in self.selected:
                self.focus_path(selected[0],preserve=True)
            elif not selected and self.shown and self.current_path not in self.shown:
                self.focus_path(self.shown[0])
        if index==0:
            self._library_summary()
            self.gallery.setFocus()
        else:
            self.canvas.setFocus()

    def focus_path(self,path,*,preserve=False,recipe_data=None,initial_film=None):
        if self.locked() or path not in self.view_index:
            return
        if not self._check_import(path):
            if self._queued_open:
                # Avoid recursive calls if a whole imported folder vanished.
                QTimer.singleShot(0,lambda:self.on_load_failure(path,catalog.UNVERIFIED_SOURCE)
                                  if self._queued_open and path in self.records else None)
                return
            self.set_workspace(0)
            self.statusBar().showMessage(catalog.UNVERIFIED_SOURCE,8000)
            return
        self.pairs.show_path(path)
        if not preserve:
            self.selected={path}
        else:
            self.selected.add(path)
        if self.workspace_stack.currentIndex()!=1:
            # Select this exact path even if multiple images are selected.
            self.workspace_stack.setCurrentIndex(1)
            self.set_workspace(1)
        row=self.view_index[path]
        self.filmstrip.blockSignals(True)
        self.filmstrip.setCurrentRow(row,NO_UPDATE)
        self.filmstrip.blockSignals(False)
        self.filmstrip.scrollToItem(self.filmstrip.item(row))
        self._selection_ui()
        if path!=self.current_path or recipe_data or not self.doc:
            self._load_path(path,recipe_data,initial_film=initial_film)

    def _switch_photo(self,index):
        if (self.selection_lock or self.filmstrip.modifying or self.locked()
            or not 0<=index<len(self.paths) or self.workspace_stack.currentIndex()!=1):
            return
        path=self.paths[index]
        if path!=self.current_path:
            self.focus_path(path)

    def step_photo(self,step):
        if self.locked() or not self.shown:
            return
        if self.workspace_stack.currentIndex()==0:
            selected=self.selected_paths()
            path=selected[-1] if selected else None
        else:
            path=self.current_path
        idx=self.shown.index(path) if path in self.shown else (-1 if step>0 else len(self.shown))
        index=max(0,min(len(self.shown)-1,idx+step))
        target=self.shown[index]
        if self.workspace_stack.currentIndex()==0:
            self.gallery.setCurrentRow(self.view_index[target])
        else:
            self.focus_path(target)

    def open_dialog(self):
        if self.locked():
            return
        paths,_=QFileDialog.getOpenFileNames(self,"导入照片","",photo_filter())
        if paths:
            self.open_paths(paths)

    def open_with_film(self,identifier,path=None):
        """Start a single new photo with a chosen stock or the comparison tray."""
        if self.locked() or self.paths or self.doc is not None or not self.film_available:
            return
        if path is None:
            path,_=QFileDialog.getOpenFileName(self,"选择一张照片试用胶片","",photo_filter())
        if not path:
            return
        try:
            stamps={}
            added,issues=catalog.discover([path],stamps=stamps)
            self._add_imports(added,issues,stamps=stamps,initial_film=identifier or "preview")
        except Exception as exc:
            self.error(str(exc))

    def open_folder(self):
        if self.locked():
            return
        folder=QFileDialog.getExistingDirectory(self,"导入文件夹及子文件夹")
        if folder:
            self.open_paths([folder])

    def open_paths(self,paths):
        if self.locked() or not paths:
            return
        if len(paths)==1 and Path(paths[0]).is_file():
            ext=Path(paths[0]).suffix.lower()
            if ext==".json":
                self.open_recipe(paths[0])
                return
            if ext==".qystudio":
                self.open_studio(paths[0])
                return
            if ext==".qypreset":
                self.import_preset(paths[0])
                return
        try:
            stamps={}
            if any(Path(p).is_dir() for p in paths):
                existing=self.paths.copy()
                self.queue_job("import",lambda:catalog.discover(paths,recursive=True,existing=existing,stamps=stamps),
                               lambda res:self._add_imports(*res,stamps=stamps,prefer_gallery=True),"正在查找可用照片…")
            else:
                added,issues=catalog.discover(paths,existing=self.paths,stamps=stamps)
                self._add_imports(added,issues,stamps=stamps,prefer_gallery=self.workspace_stack.currentIndex()==0)
        except Exception as e:
            self.error(str(e))

    def _add_imports(self,paths,issues,prefer_gallery=False,*,stamps=None,initial_film=None):
        self.import_issues=issues
        if not paths:
            old=next((p for p,issue in issues if issue=="重复" and p in self.records),None)
            if old:
                self.clear_filters()
                self.focus_path(old)
                self.statusBar().showMessage("照片已在项目中，已定位到原记录",5000)
            else:
                self.error("没有找到支持的照片。可导入 JPEG、PNG、TIFF、RAF、CR3 或 DNG 等文件。")
            return
        self.records.update({p:catalog.default_info() for p in paths})
        self._import_stamps.update(stamps or {})
        self._culling_review=None
        self.import_order.extend(paths)
        self.paths.extend(paths)
        self._refresh_views()
        self.clear_filters()
        if self.sort_combo.currentData()!="import":
            self.sort_photos()
        self.selected={paths[0]}
        self._state_changed()
        if prefer_gallery:
            self.set_workspace(0)
        else:
            self._queued_open=iter(paths[1:])
            self.focus_path(paths[0],initial_film=initial_film)
        self.statusBar().showMessage(f"已导入 {len(paths)} 张"+(f"，跳过 {len(issues)} 项" if issues else ""),7000)

    def on_load_failure(self,path,message):
        from_recipe=self._loading_recipe
        self._loading_recipe=False
        self._load_problem=message
        if from_recipe:
            # A failed external recipe can point outside this project or at
            # a perfectly valid picture with a different digest. Preserve the
            # selection and don't mark the candidate original as corrupt.
            self._queued_open=None
            if self.current_path and self.doc is not None:
                self.request_render()
            self.error(message)
            return
        self.thumbs.invalidate(path,signal=False)
        self.thumbs.errors[path]=message
        self.refresh_thumb(path)
        self.selection_lock=True
        self.filmstrip.setCurrentRow(self.view_index.get(self.current_path,-1),NO_UPDATE)
        self.selection_lock=False
        self.statusBar().showMessage(f"{Path(path).name} 读取失败，右键可重新关联或重试。{message}",10000)
        next_path=next(self._queued_open,None) if self._queued_open else None
        if next_path:
            self.focus_path(next_path)
            return
        self._queued_open=None
        if self.current_path and self.doc is not None:
            if self.current_path in self.shown:
                self.selected={self.current_path}
                self._selection_ui()
            else:
                # Never leave a failed candidate selected for export beside
                # a different, now hidden, working photograph.
                self.selected.discard(path)
                self.set_workspace(0)
            # _load_path cancelled the previous render. A failed switch must
            # bring its pixels, preview revision and brush mapping back in sync.
            self.request_render()
        else:
            self.doc=self.preview=self.fast_preview=None
            self.canvas.clear()
            self.canvas_stack.setCurrentIndex(0)
            self.set_workspace(0)

    def mark_loaded(self,path,doc,fresh_faces):
        self._queued_open=None
        self._load_problem=""
        if self.selected=={path}:
            self.pairs.show_path(path)
        if self._culling_review and self._culling_review["order"]!=tuple(self.import_order):
            self._culling_review=None
        self.records.setdefault(path,catalog.default_info())["sha256"]=doc.source_hash
        self._import_stamps.pop(path,None)
        self.thumbs.errors.pop(path,None)
        self.info_cache[path]=doc.metadata
        self.faces=people.photo_faces(self.portrait,fresh_faces)
        self.canvas_stack.setCurrentIndex(1)
        if catalog.has_edits((self.params,self.portrait)):
            self.edited.add(path)
        else:
            self.edited.discard(path)
        self._file_caption()
        self._selection_ui()
        self.gallery.viewport().update()
        self.filmstrip.viewport().update()

    def open_recipe(self,path):
        if self.locked():
            return
        try:
            record=recipe.load_recipe(path)
            record["_file"]=str(Path(path).resolve())
            source=record["source"]["path"]
            if not Path(source).is_file():
                source,_=QFileDialog.getOpenFileName(self,"请选择原片，将核对文件内容","",photo_filter())
                if not source:
                    return
            source=str(Path(source).resolve())
            # Decode and verify the content hash first. A bad relink must
            # never add an unrelated file to the current delivery selection.
            if not self._check_import(source):
                self.error(catalog.UNVERIFIED_SOURCE)
                return
            self._load_path(source,record)
        except Exception as exc:
            self.error(str(exc))

    def _recent(self):
        try:
            items=catalog.read_json(self.work_folder/"recent.json",128*1024)
        except (ValueError,OSError):
            return []
        return [f for f in items if isinstance(f,str) and Path(f).is_file()] if isinstance(items,list) else []

    def _remember_project(self,path):
        try:
            catalog.atomic_json(self.work_folder/"recent.json",list(dict.fromkeys([str(path),*self._recent()]))[:12])
        except OSError as e:
            self.statusBar().showMessage("本地最近项目列表不可写  "+str(e))

    def project_menu(self):
        menu=QMenu(self)
        menu.addAction(theme.icon("plus"),"新建项目",self.new_project)
        menu.addAction(theme.icon("open"),"打开项目…",self.open_studio_dialog)
        recent=menu.addMenu("最近项目与恢复")
        self._fill_recents(recent)
        menu.addAction(theme.icon("folderadd"),"导入文件夹…",self.open_folder)
        menu.addSeparator()
        save=menu.addAction(theme.icon("save"),"保存项目    Ctrl+S",lambda:self.save_whole_project())
        save.setEnabled(bool(self.paths))
        save_as=menu.addAction("项目另存为…",lambda:self.save_whole_project(save_as=True))
        save_as.setEnabled(bool(self.paths))
        menu.addSeparator()
        menu.addAction("打开单张配方…",self.open_recipe_dialog)
        act=menu.addAction("保存当前配方…    Ctrl+Alt+S",self.save_current)
        act.setEnabled(self.doc is not None)
        menu.addAction(theme.icon("stack"),"个人预设库…",self.preset_menu)
        menu.addAction("导入预设…",self.import_preset)
        menu.addSeparator()
        menu.addAction("制作离线选片册…",self.create_proofs).setEnabled(bool(self.paths))
        menu.addAction("读取客户选择…",self.read_picks).setEnabled(bool(self.paths))
        menu.addSeparator()
        menu.addAction("导入记录",self.import_summary)
        menu.addAction("快捷键与本地组件",self.about_dialog)
        menu.exec(self.project_button.mapToGlobal(self.project_button.rect().bottomLeft()))

    def _fill_recents(self,menu):
        for path in self._recent():
            menu.addAction(Path(path).stem,lambda checked=False,p=path:self.open_studio(p))
        backups=sorted((self.work_folder/"Recovery").glob("*.qystudio"),key=lambda p:p.stat().st_mtime,reverse=True)[:10]
        if backups:
            menu.addSeparator()
            for file in backups:
                if file!=self.project_backup:
                    label=time.strftime("恢复  %m-%d  %H:%M",time.localtime(file.stat().st_mtime))
                    menu.addAction(label,lambda checked=False,p=file:self.open_studio(p,recovered=True))
        if not menu.actions():
            menu.addAction("暂无历史项目").setEnabled(False)

    def recent_menu(self):
        menu=QMenu(self)
        self._fill_recents(menu)
        menu.exec(self.recent_button.mapToGlobal(self.recent_button.rect().bottomLeft()))

    def _save_args(self):
        self._stash()
        # A transient rating/flag sort must not permanently replace the order
        # in which the photographer imported the shoot.
        return (self.import_order.copy(),deepcopy(self.records),dict(self.states),self.current_path,self.selected_paths())

    def backup_changes(self):
        if self._disposed or not self.paths or self.project_version==self.saved_project_version:
            return
        if self.locked() or self.backup_job or self.active_job or self.timer.isActive():
            self.recovery_timer.start(1200)
            return
        from .ui import Job
        args=self._save_args()
        target=self.project_backup
        pending=self._pending_relinks()
        stamps=self._import_stamps.copy()
        self.backup_job=Job("backup",lambda:catalog.save_project(
            target,*args,recovery=True,verify=False,unverified=pending,stamps=stamps))
        self.backup_job.signals.result.connect(self._backup_done)
        self.recovery_pool.start(self.backup_job)

    def _backup_done(self,kind,result,error):
        self.backup_job=None
        if not self._disposed:
            if error:
                self.statusBar().showMessage("恢复副本写入失败。"+error[0],9000)
            elif self.project_version==self.saved_project_version:
                self._clear_backup()

    def _clear_backup(self):
        self.recovery_timer.stop()
        if self.backup_job and self.recovery_pool.activeThreadCount():
            self.recovery_pool.waitForDone()
        try:
            self.project_backup.unlink(missing_ok=True)
        except OSError:
            pass

    def save_whole_project(self,*,save_as=False,then=None):
        if not self.paths or self.locked():
            return False
        path=None if save_as else self.project_path
        if not path:
            initial=self.project_path or str(Path(self.paths[0]).parent/"Silverlay 项目.qystudio")
            path,_=QFileDialog.getSaveFileName(self,"保存Silverlay 项目",initial,"Silverlay 项目 (*.qystudio)")
            if not path:
                return False
            if not path.lower().endswith(".qystudio"):
                path+=".qystudio"
        args=self._save_args()
        version=self.project_version
        pending=self._pending_relinks()
        stamps=self._import_stamps.copy()
        def done(hashes):
            for file,digest in hashes.items():
                self.records[file]["sha256"]=digest
                if not digest:
                    self._flag_unverified(file)
                else:
                    self._import_stamps.pop(file,None)
            first_save=self.project_path is None
            changed_order=not first_save and Path(path).resolve()!=Path(self.project_path).resolve()
            self.project_path=path
            self.saved_project_version=version
            for record in self.states.values():
                record["saved"]=catalog.signature(record["snapshot"])
            self.saved_signature=self.signature() if self.doc is not None else None
            self._remember_project(path)
            self._clear_backup()
            self.update_title()
            message=f"已保存 {len(self.paths)} 张照片的选片和编辑记录"
            if count:=sum(not digest for digest in hashes.values()):
                message+=f"  ·  {count} 张缺片需在图库核对并关联"
            if changed_order and self._detach_delivery_retries():
                message+="  ·  原项目重试已停用，如需交付副本请新建导出"
            self.statusBar().showMessage(message+"  ·  "+str(path),8500)
            if first_save:
                import sqlite3
                from .export_resume import Scope,attach_saved_project
                try:
                    attach_saved_project(Scope.current(self))
                except (OSError,sqlite3.Error):
                    self.statusBar().showMessage("项目已保存，未能关联本机的旧交付记录",7000)
            if then:
                QTimer.singleShot(0,then)
        self.queue_job("project-save",lambda:catalog.save_project(path,*args,unverified=pending,stamps=stamps),
                       done,"正在核对原片并保存项目…")
        return True

    def _can_replace(self,then=None):
        self._stash()
        if (not self.paths or self.project_version==self.saved_project_version or
            (not self.project_path and len(self.paths)==1 and self.doc is not None and not self.dirty() and
             all(self.records[self.paths[0]].get(k)==v for k,v in catalog.default_info().items() if k!="sha256"))):
            return True
        answer=QMessageBox.question(self,"保存项目","是否先保存整个项目？\n选片标记和未保存的调整将一起写入项目文件。",
           QMessageBox.StandardButton.Save|QMessageBox.StandardButton.Discard|QMessageBox.StandardButton.Cancel,
           QMessageBox.StandardButton.Save)
        if answer==QMessageBox.StandardButton.Save:
            self.save_whole_project(then=then)
            return False
        return answer==QMessageBox.StandardButton.Discard

    def _reset_workspace(self):
        self._preview_state()
        self.focus_view=False
        self._reset_lut_choices()
        self.revision+=1
        self.timer.stop()
        self.refine_timer.stop()
        self.needs_render=False
        self.thumbnail_generation+=1
        self.thumbnail_timer.stop()
        self.thumbnail_context=None
        self.thumbnail_proxy=None
        self._reset_direction_session(clear_cache=True)
        self.thumbs.reset()
        self._clear_backup()
        self._queued_open=None
        self._loading_recipe=False
        self._load_problem=""
        self.problem_timer.stop()
        if self.batch_dialog:
            self.batch_dialog.hide()
            self.batch_dialog.deleteLater()
        self.batch_dialog=None
        self._batch_mode=None
        self._batch_options={}
        self.batch_log=[]
        self._culling_review=None
        self._survey_order=()
        self._discarded_retries=set()
        self._last_export=None
        self.import_issues=[]
        self.queue_button.setToolTip("处理队列")
        self.work_id=uuid.uuid4().hex
        self._delivery_session=self.work_id
        self._delivery_anonymous=False
        self.project_backup=self.work_folder/"Recovery"/(self.work_id+".qystudio")
        self.survey.set_targets([])
        self.sort_combo.blockSignals(True)
        self.sort_combo.setCurrentIndex(0)
        self.sort_combo.blockSignals(False)
        self.records={}
        self._import_stamps={}
        self.paths=[]
        self.import_order=[]
        self.states={}
        self.current_path=None
        self.project_path=None
        self.recipe_path=None
        self.last_report={}
        self.info_cache={}
        self.selected=set()
        self.edited=set()
        self._order_actions=[]
        self._redo_order_actions=[]
        self.doc=self.preview=self.fast_preview=None
        self.params=recipe.default_params()
        self.portrait=recipe.validate_portrait_state(None)
        self.faces=[]
        self.history=[]
        self.history_index=-1
        self.saved_signature=None
        self.project_version=self.saved_project_version=0
        self.canvas.clear()
        self.canvas_stack.setCurrentIndex(0)
        self.file_info.setText("未打开照片")
        self.photo_info.clear()
        self._native_view=None
        self.original_cache.clear()
        self.render_cache.clear()
        self.mask_cache.clear()
        self.geometry_preview_cache.clear()
        self._refresh_views(reset=True)
        self.clear_filters()
        self._sync_controls()

    def new_project(self):
        if self.active_job or self.locked():
            self.statusBar().showMessage("请先等待当前处理完成",4000)
            return
        if self._can_replace(self.new_project):
            self._reset_workspace()
            self.set_workspace(1)

    def open_studio_dialog(self):
        path,_=QFileDialog.getOpenFileName(self,"打开Silverlay 项目","","Silverlay 项目 (*.qystudio)")
        if path:
            self.open_studio(path)

    def open_studio(self,target,*,recovered=False):
        if self.locked() or not self._can_replace(lambda:self.open_studio(target,recovered=recovered)):
            return
        def ready(result):
            project,issues,paused=result
            # Do not clear an existing workspace, recovery file or delivery
            # queue unless *every* requested dependency has a resolution.
            choices=lut_recovery.decide_project(self,issues)
            if choices is None:
                self.statusBar().showMessage("已取消打开项目，当前工作区已保留",6000)
                return
            self._reset_workspace()
            self._paused_strengths.update(paused)
            self.paths,self.records,self.states=project.paths,project.records,project.states
            self.import_order=self.paths.copy()
            self.selected=set(project.selection)
            if recovered:
                self._import_stamps=project.import_stamps
                from .export_resume import recovered_session
                self._delivery_session=recovered_session(self.work_folder,target) or self.work_id
                self.project_version=1
            else:
                self.project_path=str(Path(target).resolve())
                self._remember_project(self.project_path)
            self._apply_project_choices(choices)
            self.edited={p for p,v in self.states.items() if catalog.has_edits(v["snapshot"])}
            self._refresh_views(reset=True)
            for path in self.paths:
                if not self.records[path]["sha256"]:
                    stamp=self._import_stamps.get(path)
                    if not stamp or path in project.pending_relinks or not catalog.matches_stamp(path,stamp):
                        self._flag_unverified(path)
                elif not Path(path).is_file():
                    self.thumbs.errors[path]="原片已移动，右键重新关联"
            if project.current in self.thumbs.errors:
                self.set_workspace(0)
                self.statusBar().showMessage(self.thumbs.errors[project.current])
            else:
                # The master may intentionally be excluded from delivery.
                self.workspace_stack.setCurrentIndex(1)
                self.set_workspace(1)
                self._load_path(project.current)
            self.update_title()
        self.queue_job("project-open",lambda:lut_recovery.read_project(target),ready,"正在打开选片并检查外部调色文件…")

    def photo_menu(self,view,pos):
        item=view.itemAt(pos)
        if item is None or self.locked():
            return
        path=item.data(ROLE)
        if path not in self.selected:
            self.selected={path}
            self._selection_ui()
        menu=QMenu(self)
        menu.addAction(theme.icon("inspect"),"设为主图并精修",lambda:self.focus_path(path,preserve=True))
        menu.addAction("查看选中照片对照",lambda:self.set_workspace(2)).setEnabled(len(self.selected)>=2)
        menu.addAction("智能选片…    Ctrl+Shift+K",self.culling_dialog)
        menu.addSeparator()
        self.pairs.add_menu(menu,path)
        for key,text in (("keep","留用    P"),("reject","排除    X"),("none","清除旗标    U")):
            menu.addAction(text,lambda checked=False,k=key:self.mark_photos("flag",k))
        menu.addAction("备注…",lambda:self.write_note(path))
        menu.addAction("撤销上次标记",self.undo_mark).setEnabled(bool(self._order_actions))
        menu.addSeparator()
        menu.addAction("逐张智能精修…",self.batch_auto_dialog)
        menu.addAction("制作离线选片册…",self.create_proofs)
        menu.addAction("导出选中照片…",self.export_dialog)
        if path in self.thumbs.errors or not Path(path).is_file():
            menu.addAction("重新关联原片…",lambda:self.relink(path))
            menu.addAction("重试读取",lambda:self.retry_photo(path))
        menu.addAction("从项目移除选中照片…",self.remove_selected)
        menu.exec(view.viewport().mapToGlobal(pos))

    def relink(self,old):
        if self.locked() or old not in self.records:
            return
        new,_=QFileDialog.getOpenFileName(self,"关联同一张原片","",photo_filter())
        if new:
            self._relink_candidate(old,new)

    def _relink_candidate(self,old,new):
        if self.locked() or old not in self.records:
            return
        try:
            new=str(Path(new).resolve())
        except (OSError,RuntimeError) as exc:
            self.error(str(exc))
            return
        if any(p!=old and os.path.normcase(p)==os.path.normcase(new) for p in self.paths):
            self.error("所选照片已在当前项目中")
            return
        record=self.records[old]
        pending=[row for _,row in self._unfinished() if row.item.path==old]
        expected=[record["sha256"],*(row.item.sha256 for row in pending)]
        if self.current_path==old and self.doc is not None:
            expected.append(self.doc.source_hash)
        def change(digest):
            if self.records.get(old) is not record:
                raise ValueError("待关联的项目记录已经变化，请重新核对")
            self._stash()
            if new!=old:
                self.paths[self.paths.index(old)]=new
                self.import_order[self.import_order.index(old)]=new
                self.records[new]=self.records.pop(old)
                self._move_lut_choices(old,new)
                if self.current_path==old:
                    # The next load must not stash the *new* state under
                    # the abandoned path or reuse the previous full decode.
                    self.current_path=None
                for table in (self.last_report,self.info_cache):
                    if old in table:
                        table[new]=table.pop(old)
                if old in self.selected:
                    self.selected.discard(old)
                    self.selected.add(new)
                self.thumbs.invalidate(old,False)
                if old in self.states:
                    self.states[new]=self.states.pop(old)
                if old in self.edited:
                    self.edited.remove(old)
                    self.edited.add(new)
                for history in (self._order_actions,self._redo_order_actions):
                    for _,before in history:
                        if old in before:
                            before[new]=before.pop(old)
            self.records[new]["sha256"]=digest
            self._import_stamps.pop(old,None)
            self._culling_review=None
            self.redirect_retries(old,new,digest)
            self.thumbs.invalidate(new)
            self._refresh_views(reset=True)
            self.clear_filters()
            self._state_changed()
            self.focus_path(new,preserve=True)

        def inspect(doc):
            for digest in expected:
                catalog.check_source(doc,digest)
            if not doc.source_hash:
                raise ValueError("所选文件无法建立内容指纹，未关联")
            if any(expected):
                change(doc.source_hash)
                return
            # Never infer identity from a filename, a thumbnail or a date.
            # Identification is per photo and grants no authority to retry.
            from .relink import confirm
            if not confirm(self,old,new,doc,pending):
                self.statusBar().showMessage("已取消关联，原片记录和处理队列保持不变",6500)
                return
            def verify():
                if engine.hash_file(new)!=doc.source_hash:
                    raise ValueError("核对期间所选文件已经变化，未关联。请重新选择原片")
                return doc.source_hash
            self.queue_job("relink-verify",verify,change,"正在复核所选文件…")
        self.queue_job("relink",lambda:engine.load_proxy(new,480),inspect,"核对原片内容…")

    def write_note(self,path):
        value,ok=QInputDialog.getText(self,"照片备注","写入项目，可在图库搜索",text=self.records[path]["note"])
        if ok:
            self.mark_photos("note",value[:2000],[path])

    def remove_selected(self):
        paths=set(self.selected_paths())
        if not paths or self.locked():
            return
        if QMessageBox.question(self,"从项目移除",f"从项目移除 {len(paths)} 张及其编辑记录？磁盘上的原片将保留。",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,QMessageBox.StandardButton.Cancel)!=QMessageBox.StandardButton.Yes:
            return
        if paths==set(self.paths):
            self._reset_workspace()
            self.set_workspace(1)
            return
        self._stash()
        self.paths=[p for p in self.paths if p not in paths]
        self.import_order=[p for p in self.import_order if p not in paths]
        self.discard_retries(paths)
        self._culling_review=None
        self.selected=set()
        for p in paths:
            self.records.pop(p,None)
            self._import_stamps.pop(p,None)
            self._move_lut_choices(p)
            self.states.pop(p,None)
            self.info_cache.pop(p,None)
            self.last_report.pop(p,None)
            self.edited.discard(p)
            self.thumbs.invalidate(p,False)
        self._order_actions.clear();self._redo_order_actions.clear()
        if self.current_path in paths:
            self.current_path=None
            self.doc=self.preview=self.fast_preview=None
            self.history=[]
            self.history_index=-1
            self.canvas.clear()
        self._refresh_views(reset=True)
        self._state_changed()
        if self.doc is None:
            self.clear_filters()
            self.focus_path(self.shown[0])

    def import_summary(self):
        rows=getattr(self,"import_issues",[])
        problems=self.thumbs.errors
        text=[f"项目内 {len(self.paths)} 张   跳过 {len(rows)} 项   异常 {len(problems)} 项",""]
        text.extend(f"{Path(p).name}  ·  {s}" for p,s in [*problems.items(),*rows][:30])
        QMessageBox.information(self,"最近一次导入","\n".join(text))
