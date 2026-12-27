"""Transactional recovery of unavailable .cube files in desktop documents.

Keep persisted references intact until the photographer chooses a resolution.
A paused LUT has zero strength and retains its original path. No fallback is
ever inserted into the renderer, CLI, batch exporter or a serialized command.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLineEdit, QListWidget

from .dialogs import Panel
from .shell import button, hline, label

from . import catalog, lut_source


@dataclass(frozen=True)
class Issue:
    path: str
    reason: str
    photos: tuple[str, ...]


@dataclass(frozen=True)
class Choice:
    replacement: str | None = None  # None means explicitly pause, never cancel.


def validate(path):
    """Use the same content and format checks as the actual renderer."""
    src = Path(path).expanduser().resolve(strict=True)
    lut_source.snapshot(src)
    return str(src)


def problem(path):
    try:
        validate(path)
    except FileNotFoundError:
        return "找不到引用的文件"
    except (ValueError,RuntimeError,OSError) as exc:
        return str(exc) or "无法读取此文件"
    return ""


def collect(pairs):
    """One validation per distinct active resource, independent of shoot size."""
    references = {}
    for photo,params in pairs:
        path = params.get("lut_path")
        if path and params.get("lut_amount",0)>0:
            references.setdefault(path,[]).append(photo)
    issues = []
    for path,photos in references.items():
        reason = problem(path)
        if reason:
            issues.append(Issue(path,reason,tuple(photos)))
    return issues


def read_project(target):
    project = catalog.open_project(target)
    issues = collect((p,s["snapshot"][0]) for p,s in project.states.items())
    # Ordinary 0-strength presets are already disabled intentionally. Only
    # restore a pending export check when a now missing file also had a
    # positive strength in this photograph's saved history.
    paused = {}
    unavailable = {}
    for photo,stored in project.states.items():
        params = stored["snapshot"][0]
        path = params.get("lut_path")
        if not path or params.get("lut_amount"):
            continue
        for previous,_ in reversed(stored["history"][:stored["history_index"]]):
            if previous.get("lut_path")==path and previous.get("lut_amount"):
                if path not in unavailable:
                    unavailable[path] = bool(problem(path))
                if unavailable[path]:
                    paused[(photo,path)] = previous["lut_amount"]
                break
    return project,issues,paused


class LutPrompt(Panel):
    """Single in-app decision with all affected paths available for review."""
    PAUSE = 2

    def __init__(self,owner,photos,issue=None):
        title = "恢复 LUT" if issue else "确认导出色彩"
        super().__init__(owner,title,width=530)
        self.setFixedWidth(530)
        if issue:
            reason = label(issue.reason[:210],"accent")
            reason.setWordWrap(True)
            self.body.addWidget(reason)
            location = QLineEdit(issue.path)
            location.setObjectName("field")
            location.setReadOnly(True)
            location.setToolTip(issue.path)
            location.setCursorPosition(len(issue.path))
            self.body.addWidget(location)
            message = ("重新关联会保留各张照片原来的强度。暂时停用会保留路径，"
                       "按 0 强度预览，导出前再次确认。同一照片中引用此文件的历史步骤沿用此次选择。")
        else:
            message = ("以下照片的 LUT 已暂停，将按 0 强度导出。"
                       "如需原来的调色效果，请取消并在“色彩”中重新关联。")
        note = label(message,"count")
        note.setWordWrap(True)
        self.body.addWidget(note)
        self.body.addWidget(label(f"涉及 {len(photos)} 张照片"))
        files = QListWidget()
        files.setUniformItemSizes(True)
        files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        files.setStyleSheet("QListWidget{background:#17181b;border:0;border-radius:4px;}"
                            "QListWidget::item{height:25px;padding:0 6px;}")
        files.addItems(list(photos))
        files.setFixedHeight(min(len(photos),4)*26+6)
        self.body.addWidget(files)
        self.body.addWidget(hline())
        row = QHBoxLayout()
        row.addStretch()
        cancel = button("取消",self.reject)
        row.addWidget(cancel)
        if issue:
            pause = button("暂时停用",lambda:self.done(self.PAUSE),style="normal")
            pause.setAutoDefault(False)
            row.addWidget(pause)
        accept = button("重新关联…" if issue else "确认按 0 强度导出",self.accept,style="primary")
        accept.setAutoDefault(False)
        row.addWidget(accept)
        cancel.setDefault(True)
        cancel.setFocus()
        self.body.addLayout(row)


def ask(owner,issue):
    """Returning None, including cancelling the file picker, aborts the action."""
    dialog = LutPrompt(owner,issue.photos,issue)
    result = dialog.exec()
    dialog.deleteLater()
    if result == LutPrompt.PAUSE:
        return Choice()
    if not result:
        return None
    replacement,_ = QFileDialog.getOpenFileName(
        owner,"选择替代的 sRGB 三维 LUT",issue.path,"三维 LUT (*.cube *.CUBE)")
    if not replacement:
        return None
    try:
        return Choice(validate(replacement))
    except (ValueError,RuntimeError,OSError) as exc:
        owner.error("替代 LUT 无法使用，未更改当前工作区。"+str(exc))
        return None


def decide_project(owner,issues):
    choices = {}
    for issue in issues:
        answer = ask(owner,issue)
        if answer is None:
            return None
        choices[issue.path] = answer
    return choices


def confirm_paused_export(owner,photos):
    dialog = LutPrompt(owner,photos)
    confirmed = bool(dialog.exec())
    dialog.deleteLater()
    return confirmed


class LutRecovery:
    def _reset_lut_choices(self):
        self._lut_choices = {}
        self._paused_strengths = {}
        self._unresolved_lut = None
        self._lut_view = None

    def _move_lut_choices(self,old,new=None):
        for table in (self._lut_choices,self._paused_strengths):
            if not table:
                continue
            for key in [k for k in table if k[0]==old]:
                value = table.pop(key)
                if new:
                    table[(new,key[1])] = value
        if self._unresolved_lut and self._unresolved_lut[0]==old:
            self._unresolved_lut = None

    def _resolved_params(self,photo,params,choice):
        # Copy the active parameters. Stored history snapshots may still be
        # referenced by an in-flight recovery writer and are immutable.
        path = params["lut_path"]
        key = (photo,path)
        self._lut_choices[key] = choice
        self._unresolved_lut = None
        if choice.replacement is None:
            self._paused_strengths[key] = params["lut_amount"]
            return {**params,"lut_amount":0.}
        return {**params,"lut_path":choice.replacement}

    def _apply_project_choices(self,choices):
        if not choices:
            return
        for photo,stored in self.states.items():
            params,state = stored["snapshot"]
            choice = choices.get(params.get("lut_path"))
            if choice is not None and params.get("lut_amount",0)>0:
                revised = self._resolved_params(photo,params,choice)
                self.states[photo] = catalog.append_edit(stored,(revised,state))
        self._state_changed()

    def _history_lut_choice(self,photo,path):
        choice = self._lut_choices.get((photo,path))
        if choice is None and (photo,path) in self._paused_strengths:
            return Choice()
        return choice

    def _recall(self,photo,issue):
        choice = self._history_lut_choice(photo,issue.path)
        if choice and (not choice.replacement or not problem(choice.replacement)):
            return choice
        return ask(self,issue)

    def _remember_lut_view(self):
        """A missing dependency can change the view, never the original step.

        Keep a second baseline only while such a step is active. Committing an
        untouched view on undo or photo switch would truncate the redo stack.
        The immutable parameters identify the exact step, including when a
        batch operation replaces the editor history.
        """
        original = self.history[self.history_index][0]
        self._lut_view = (original,deepcopy(self.params)) if original!=self.params else None

    def _history_after_analysis(self):
        # New face and stroke metadata belong to the baseline. Loading a
        # stashed pause or relink must not also rewrite its LUT parameters.
        original = self.history[self.history_index][0]
        self.history[self.history_index] = original,deepcopy(self.portrait)
        self._remember_lut_view()

    def _matches_history(self,snapshot):
        params,state = self.history[self.history_index]
        if self._lut_view is not None and self._lut_view[0] is params:
            params = self._lut_view[1]
        return snapshot==(params,state)

    def _restore_edit(self,index):
        if not 0<=index<len(self.history):
            return False
        params,state = deepcopy(self.history[index])
        missing = collect([(self.current_path,params)])
        if missing:
            choice = self._recall(self.current_path,missing[0])
            if choice is None:
                self.statusBar().showMessage("已取消切换历史步骤，当前调整保留",5000)
                return False
            params = self._resolved_params(self.current_path,params,choice)
        elif params.get("lut_path") and not params.get("lut_amount"):
            # A direct jump over several versions must restore the strength
            # that preceded this pause, not the last visited slider value.
            key = self.current_path,params["lut_path"]
            if key in self._paused_strengths:
                for previous,_ in reversed(self.history[:index]):
                    if previous.get("lut_path")==key[1] and previous.get("lut_amount"):
                        self._paused_strengths[key] = previous["lut_amount"]
                        break
        self._unresolved_lut = None
        self.history_index = index
        self.params,self.portrait = params,state
        self._remember_lut_view()
        self.after_history()
        self.request_render()
        return True

    def _cancel_lut_load(self,path):
        from_recipe = self._loading_recipe
        self._loading_recipe = False
        self._loading_path = None
        self._queued_open = None
        if self.current_path and self.doc is not None:
            if not from_recipe:
                self.selected.discard(path)
                if self.current_path in self.shown:
                    self.selected.add(self.current_path)
                self._selection_ui()
            self.request_render()
        elif not from_recipe:
            self.set_workspace(0)
        self.statusBar().showMessage("已取消打开，保留原有调整和 LUT 路径",6000)

    def _handle_lut_failure(self):
        """Handle live file removal once, including while a slider is active."""
        if not self.current_path or not self.doc:
            return False
        issues = collect([(self.current_path,self.params)])
        if not issues:
            return False
        if self._loading_path or self.jobs:
            return True
        issue = issues[0]
        key = self.current_path,issue.path
        # Stop both passes before entering a nested modal event loop. Until
        # recovery the last successful frame is not a valid brush target.
        self.timer.stop()
        self.refine_timer.stop()
        self.needs_render = False
        self.canvas.edit_ready = False
        repeated = key == self._unresolved_lut
        self._unresolved_lut = key
        choice = None if repeated else ask(self,issue)
        if choice is None:
            self.statusBar().showMessage("LUT 不可用，画布尚未更新。请在“色彩”中重新关联或移除。")
            self._set_lut_caption()
            return True
        self.commit()
        self.params = self._resolved_params(self.current_path,self.params,choice)
        self._sync_controls()
        self.commit()
        self.request_render()
        return True

    def _set_lut_caption(self):
        path = self.params.get("lut_path")
        key = self.current_path,path
        name = Path(path).name if path else "尚未加载"
        if path and key == self._unresolved_lut:
            name = "需要重新关联  ·  "+name
        elif path and not self.params["lut_amount"]:
            name = "已停用  ·  "+name
        self.lut_label.setText(name)
        self.lut_label.setToolTip(path or "")
        repair = key==self._unresolved_lut or (not self.params["lut_amount"] and key in self._paused_strengths)
        self.lut_load.setText("重新关联 LUT" if repair else "加载 LUT")
        self.lut_load.setToolTip(f"选择可用的 .cube 文件，恢复强度 {self._replacement_strength():g}%"
                                 if repair else "加载本地 sRGB 三维 LUT")

    def _replacement_strength(self):
        path = self.params.get("lut_path")
        key = self.current_path,path
        if key == self._unresolved_lut and self.params["lut_amount"]:
            return self.params["lut_amount"]
        if path and not self.params["lut_amount"]:
            if key in self._paused_strengths:
                return self._paused_strengths[key]
            # On project reopen the preceding snapshot generally still
            # contains the strength used before the photographer paused it.
            for p,_ in reversed(self.history[:self.history_index]):
                if p.get("lut_path")==path and p.get("lut_amount"):
                    return p["lut_amount"]
        return 100.

    def _check_export_luts(self,items):
        """Before creating a queue, block active missing references and
        confirm only the selected photographs that use a paused reference."""
        problems = collect((item.path,item.params) for item in items)
        if problems:
            labels = "、".join(Path(x.path).name for x in problems[:4])
            self.error(f"导出未开始。LUT 文件不可用，请先在“色彩”中重新关联或移除。\n{labels}")
            return False
        paused = []
        for item in items:
            path = item.params.get("lut_path")
            if (path and not item.params.get("lut_amount") and
                    (item.path,path) in self._paused_strengths):
                paused.append(item.path)
        return not paused or confirm_paused_export(self,paused)
