"""Session-scoped gallery controls for camera RAW+JPEG companions."""
from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtCore import QObject, QRunnable, Qt, Signal, Slot
from PySide6.QtWidgets import QHBoxLayout, QMenu, QMessageBox

from . import pairing


class _Events(QObject):
    progress = Signal(int, int, int)
    ready = Signal(int, object)


class _Scan(QRunnable):
    def __init__(self, token, steps):
        super().__init__()
        self.events = _Events()
        self.token, self.steps = token, steps
        self.cancel = threading.Event()

    def run(self):
        try:
            for _ in range(3):
                if self.cancel.is_set():
                    return
                index, total = next(self.steps)
            self.events.progress.emit(self.token, index, total)
            return
        except StopIteration as done:
            report = done.value
        except Exception as error:
            report = str(error) or "核对中断"
        self.events.ready.emit(self.token, report)


class PairControls(QObject):
    """Own only a presentation index. Do not merge edits or source records."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.active = False
        self.preference = "raw"
        self.folded = True
        self.sync_stars = False
        self.index = {}
        self.overrides = {}
        self.detached = set()
        self.expanded = None
        self.compare_filter = None
        self.issues = ()
        self.job = None
        self.token = 0
        self.members = ()
        self.pending_path = None

    def sidebar(self, layout):
        from .shell import button, tool
        owner = self.owner
        bar = QHBoxLayout()
        bar.setSpacing(3)
        owner.pair_toggle = button("RAW + JPEG", self.toggle, "stack", "facet", check=True)
        owner.pair_toggle.setMinimumWidth(0)
        owner.pair_options = tool("chevron", self.menu, "配对选项、显示版本与星级同步")
        owner.pair_options.setFixedWidth(25)
        bar.addWidget(owner.pair_toggle, 1)
        bar.addWidget(owner.pair_options)
        layout.addLayout(bar)
        self.update_status()

    def switch_button(self):
        from .shell import button
        self.owner.pair_switch = button("看 JPEG", self.switch, style="quiet", tip="切换到同拍的另一份文件")
        self.owner.pair_switch.setFixedWidth(70)
        self.owner.pair_switch.hide()
        return self.owner.pair_switch

    def update_status(self):
        owner = self.owner
        owner.pair_toggle.setChecked(self.active)
        owner.pair_toggle.setEnabled(bool(owner.paths))
        owner.pair_options.setEnabled(bool(owner.paths))
        text = "RAW + JPEG"
        tip = "按同目录、同文件名、拍摄信息和画面核对同拍的 RAW 与 JPEG。默认分开显示，原件与编辑始终独立。"
        if self.job is not None:
            text, tip = "正在核对…", "再次点击可以停止配对，保留分开显示"
        elif self.active:
            n = len(self.index) // 2
            view = "同拍" if self.folded else "分开"
            text = f"{view} · {n} 组" if n else "未匹配"
            if self.sync_stars:
                text += " ★"
            tip = self.summary() + "\n再次点击关闭配对。右侧菜单可选显示版本、星级同步和查看核对结果。"
            if self.folded:
                tip += f"\n优先显示 {self.preference.upper()}，已手动切换的同拍照片除外。"
        owner.pair_toggle.setText(text)
        owner.pair_toggle.setToolTip(tip)
        owner.pair_toggle.setAccessibleName("RAW + JPEG 配对  " + text)

    def summary(self):
        stars = "新星级同步" if self.sync_stars else "星级独立"
        return f"已匹配 {len(self.index)//2} 组，{len(self.issues)} 组未合并。{stars}。"

    def stop(self):
        self.token += 1
        if self.job is not None:
            self.job.cancel.set()
            self.job = None

    def catalog_changed(self):
        owner = self.owner
        members = tuple(owner.import_order)
        if members != self.members:
            self.stop()
            self.members = members
            self.index.clear()
            self.overrides.clear()
            self.expanded = None
            self.issues = ()
            self.detached = {(r, j) for r, j in self.detached if r in owner.records and j in owner.records}
            if not members:
                self.active = self.sync_stars = False
                self.preference, self.folded = "raw", True
            elif self.active:
                self.start()
        self.update_status()

    def start(self):
        owner = self.owner
        self.stop()
        self.active = True
        self.expanded = None
        self.index.clear()
        self.overrides.clear()
        self.issues = ()
        self.members = tuple(owner.import_order)
        hashes = {p: v["sha256"] for p, v in owner.records.items() if v["sha256"]}
        self._enqueue(pairing.scan_steps(self.members, hashes, unverified=owner._pending_relinks(),
                                         stamps=owner._import_stamps.copy()))
        self.update_status()

    def _enqueue(self, steps):
        task = self.job = _Scan(self.token, steps)
        task.events.ready.connect(self._ready)
        task.events.progress.connect(self._progress)
        # The thumbnail pool has one worker and is joined on application exit.
        # Short work units yield to requests for visible photos during a scan.
        self.owner.thumbs.pool.start(task, -1)

    def toggle(self):
        o = self.owner
        if o.locked() or not o.paths:
            self.update_status()
            return
        if self.active:
            self.stop()
            self.index.clear()
            self.overrides.clear()
            self.detached.clear()
            self.active = self.sync_stars = False
            self.expanded = None
            self.issues = ()
            self.preference, self.folded = "raw", True
            o.statusBar().showMessage("已关闭配对，所有文件独立显示和评级", 5500)
        else:
            self.start()
        self.update_status()
        o.filter_photos()

    @Slot(int, int, int)
    def _progress(self, token, index, total):
        if token == self.token and self.job and not self.owner._disposed:
            self.owner.pair_toggle.setText(f"核对 {round(index*100/total)}%")
            self._enqueue(self.job.steps)

    @Slot(int, object)
    def _ready(self, token, report):
        o = self.owner
        if token != self.token or o._disposed or not self.active:
            return
        self.job = None
        if not isinstance(report, pairing.Report):
            self.active = False
            self.update_status()
            o.statusBar().showMessage("配对未完成，已保留原文件列表", 5500)
            return
        matches = [p for p in report.pairs if (p.raw, p.jpeg) not in self.detached]
        self.index = pairing.lookup(matches)
        self.issues = report.issues + tuple(pairing.Issue((p.raw, p.jpeg), "手动拆分")
                                            for p in report.pairs if (p.raw, p.jpeg) in self.detached)
        # Never replace a lone explicit selection on completion of a scan.
        for pair in matches:
            if (pair.raw in o.selected) != (pair.jpeg in o.selected):
                self.overrides[pair.raw] = pair.raw if pair.raw in o.selected else pair.jpeg
        self.update_status()
        o.filter_photos()
        o.statusBar().showMessage(self.summary(), 7500)

    def visible(self, matches):
        """Filter first, then fold pairs whose two members passed the filter."""
        if self.expanded:
            # A side-by-side comparison can briefly reveal a filtered-out
            # companion without discarding folder, rating or text filters.
            pair = self.index.get(self.expanded)
            if not pair or self.compare_filter != self._filter_key():
                self.expanded = None
            elif pair.raw not in matches or pair.jpeg not in matches:
                allowed = set(matches) | {pair.raw, pair.jpeg}
                matches = [path for path in self.owner.paths if path in allowed]
        if not self.index or not self.folded:
            return matches
        folded = pairing.project(matches, self.index, self.preference, self.overrides, self.expanded)
        if len(folded) != len(matches):
            hidden = set(matches).difference(folded)
            selected = self.owner.selected
            for path in hidden.intersection(selected):
                selected.add(self.index[path].other(path))
        return folded

    def show_mode(self, mode):
        if self.job or self.owner.locked():
            return
        self.folded = mode != "both"
        if self.folded:
            self.preference = mode
            self.overrides.clear()
        self.expanded = None
        self.update_status()
        self.owner.filter_photos()

    def sync_rating(self, on):
        self.sync_stars = self.active and bool(on)
        self.update_status()
        text = ("之后修改星级时同步到同拍另一份。已有星级、旗标和色标不变。"
                if self.sync_stars else "之后每份文件独立评级")
        self.owner.statusBar().showMessage(text, 6500)

    def _unlink(self, pair):
        self.index.pop(pair.raw, None)
        self.index.pop(pair.jpeg, None)
        self.overrides.pop(pair.raw, None)
        if self.expanded == pair.raw:
            self.expanded = None

    def independent(self, pair):
        self.detached.add((pair.raw, pair.jpeg))
        self._unlink(pair)
        self.issues += (pairing.Issue((pair.raw, pair.jpeg), "手动拆分"),)
        self.update_status()
        self.owner.filter_photos()
        self.owner.statusBar().showMessage("已拆分这一组。选择「重新核对项目」可再次配对。", 5500)

    def rating_paths(self, paths):
        if not self.sync_stars or not self.index:
            return paths
        result = dict.fromkeys(paths)
        stale = False
        for path in paths:
            pair = self.index.get(path)
            if pair:
                if pair.current():
                    result[pair.other(path)] = None
                else:
                    self._unlink(pair)
                    stale = True
        if stale:
            self.update_status()
            self.owner.filter_photos()
            self.owner.statusBar().showMessage("检测到原片已移动或变更，相关组停止同步星级", 8000)
        return list(result)

    def update_switch(self, selected):
        owner = self.owner
        path = owner.current_path if owner.workspace_stack.currentIndex() == 1 else selected
        self.pending_path = path
        pair = self.index.get(path)
        owner.pair_switch.setVisible(bool(pair) and owner.workspace_stack.currentIndex() != 2)
        if pair:
            owner.pair_switch.setText("看 JPEG" if path == pair.raw else "看 RAW")
            owner.pair_switch.setToolTip("切换到同拍文件  " + Path(pair.other(path)).name)
            owner.pair_switch.setAccessibleName(owner.pair_switch.toolTip())

    def _current(self, path):
        pair = self.index.get(path)
        if pair and not pair.current():
            self._unlink(pair)
            self.update_status()
            self.owner.filter_photos()
            self.owner.statusBar().showMessage("原片已移动或变更，请重新核对配对", 6500)
            return None
        return pair

    def switch(self, path=None):
        owner = self.owner
        if owner.locked():
            return
        path = path or self.pending_path
        pair = self._current(path)
        if not pair:
            return
        target = pair.other(path)
        self.expanded = None
        self.overrides[pair.raw] = target
        owner.filter_photos()
        if target not in owner.shown:
            owner.clear_filters()
        owner.focus_path(target)

    def _filter_key(self):
        o = self.owner
        return o.folder_list.currentData(), o.filter_combo.currentData(), o.filter_text.text()

    def compare(self, path):
        owner = self.owner
        if owner.locked():
            return
        pair = self._current(path)
        if not pair:
            return
        self.expanded = pair.raw
        self.compare_filter = self._filter_key()
        owner.filter_photos()
        owner.selected = {pair.raw, pair.jpeg}
        owner._survey_order = (pair.raw, pair.jpeg)
        owner.set_workspace(2)

    def show_path(self, path):
        """A direct focus request can come from a comparison or a recipe."""
        pair = self.index.get(path)
        if pair and (self.expanded or (self.folded and path not in self.owner.shown)):
            self.overrides[pair.raw] = path
            self.expanded = None
            self.owner.filter_photos()
            if path not in self.owner.shown:
                self.owner.clear_filters()

    def leave_comparison(self, index):
        if index != 2 and self.expanded:
            self.expanded = None
            self.owner.filter_photos()

    def export_paths(self, selection, mode):
        if mode == "both" or not self.index:
            return list(selection)
        if mode == "view":
            return pairing.project(selection, self.index, self.preference, self.overrides)
        return pairing.project(selection, self.index, mode)

    def check_export(self, selection, mode):
        if mode == "both" or not self.index:
            return True
        selected = set(selection)
        stale = [p for raw,p in self.index.items() if raw == p.raw
                 and (raw in selected or p.jpeg in selected) and not p.current()]
        if not stale:
            return True
        for pair in stale:
            self._unlink(pair)
        self.update_status()
        self.owner.filter_photos()
        return False

    def add_menu(self, menu, path):
        pair = self.index.get(path)
        if pair:
            other = "JPEG" if path == pair.raw else "RAW"
            menu.addAction("查看同拍 " + other, lambda: self.switch(path))
            menu.addAction("对照同拍 RAW 和 JPEG", lambda: self.compare(path))
            menu.addAction("拆分这一组", lambda: self.independent(pair))
            menu.addSeparator()

    def review(self):
        msg = QMessageBox(self.owner)
        msg.setWindowTitle("Silverlay · 核对同拍文件")
        msg.setTextFormat(Qt.TextFormat.PlainText)
        msg.setText(self.summary())
        msg.setInformativeText("同目录、同名且各一份。还需机身、时间、曝光信息和画面相符。"
                               "分开的文件不会互相影响。即使成组，也不会同步修图参数、旗标或色标。")
        rows = []
        for issue in self.issues[:100]:
            path = Path(issue.paths[0])
            rows.append(f"{path.parent.name}/{path.stem}　{issue.reason}")
        if len(self.issues) > 100:
            rows.append(f"另有 {len(self.issues)-100} 组未合并")
        if rows:
            msg.setDetailedText("\n".join(rows))
        msg.exec()
        msg.deleteLater()

    def menu(self):
        o = self.owner
        if o.locked():
            return
        menu = QMenu(o)
        if not self.active or self.job:
            menu.addAction("停止核对" if self.job else "核对同拍 RAW 和 JPEG", self.toggle)
        else:
            self.add_menu(menu, self.pending_path)
            for value, label in (("raw", "每组显示 RAW"), ("jpeg", "每组显示 JPEG"), ("both", "分开显示两种格式")):
                action = menu.addAction(label)
                action.setCheckable(True)
                action.setChecked((self.preference if self.folded else "both") == value)
                action.triggered.connect(lambda _, v=value: self.show_mode(v))
            menu.addSeparator()
            sync = menu.addAction("同步之后的星级变更")
            sync.setCheckable(True)
            sync.setChecked(self.sync_stars)
            sync.triggered.connect(self.sync_rating)
            menu.addAction("查看核对结果…", self.review)
            menu.addAction("重新核对项目", self.rescan)
            menu.addAction("关闭配对", self.toggle)
        menu.exec(o.pair_options.mapToGlobal(o.pair_options.rect().bottomLeft()))
        menu.deleteLater()

    def rescan(self):
        if self.active and not self.owner.locked():
            self.detached.clear()
            self.start()
            self.owner.filter_photos()
