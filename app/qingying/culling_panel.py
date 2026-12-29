"""Review-only suggestions and explicit, undoable catalogue marks."""
from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout,
                               QHeaderView, QProgressBar, QSizePolicy, QTableView,
                               QVBoxLayout, QWidget)

from . import catalog, culling, engine, theme
from .dialogs import choice, dialog_height
from .gallery import Thumbnails
from .shell import button, hline, label

FILTERS = (
    ("all","全部照片"), ("best","组内优选"), ("similar","相近构图"),
    ("alternate","同组其他照片"), ("review","有待复核"), ("soft","清晰度偏低"),
    ("eyes","疑似闭眼"), ("uncertain","人眼待确认"), ("light","明暗异常"),
    ("failed","读取失败"),
)
LIGHT = {"dark", "bright", "clipped_high", "clipped_low"}
AREAS = {"eyes":"眼部", "face":"面部", "frame":"画面"}
FLAGS = {"keep":"留用","reject":"排除","none":"—"}
NAMES = ("照片","组 / 位次","得分","清晰度","曝光","人眼","旗标")
ROLE = Qt.ItemDataRole


def _passes(row, key):
    if key == "all":
        return True
    if key == "failed":
        return bool(row["error"])
    if key == "review":
        return bool(row["flags"]) or row["eyes"] in ("uncertain", "multiple")
    if row["error"]:
        return False
    if key == "best":
        return row["recommended"]
    if key == "similar":
        return bool(row["group"])
    if key == "alternate":
        return bool(row["group"]) and row["rank"] > 1
    if key == "eyes":
        return row["eyes"] == "possibly_closed"
    if key == "uncertain":
        return row["eyes"] in ("uncertain", "multiple")
    if key == "light":
        return not LIGHT.isdisjoint(row["flags"])
    return "soft" in row["flags"]


def _metric(value):
    return "—" if value is None else f"{value:.1f}"


def _summary(row):
    if row.get("error"):
        return row["error"]
    return "  ·  ".join(culling.FLAG_LABELS[f] for f in row.get("flags", []))


class _Table(QAbstractTableModel):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.rows = []
        self.indices = {}

    def replace(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.indices = {r["path"]: i for i, r in enumerate(rows)}
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(NAMES)

    def headerData(self, section, orientation, role=ROLE.DisplayRole):
        if role == ROLE.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return NAMES[section]

    def data(self, index, role=ROLE.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        row = self.rows[index.row()]
        col = index.column()
        path = row["path"]
        mark = self.panel.records[path]["flag"]
        if role == ROLE.DecorationRole and col == 0 and not row.get("error"):
            thumb = self.panel.thumbs.get(path)
            if thumb is not None:
                return thumb.scaled(45,35,Qt.AspectRatioMode.KeepAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
        if role == ROLE.TextAlignmentRole and col:
            return Qt.AlignmentFlag.AlignCenter
        if role == ROLE.ToolTipRole:
            return (path+"\n"+_summary(row)).rstrip()
        if role == ROLE.ForegroundRole:
            if col == 6 and mark != "none":
                return QColor("#7edac0" if mark == "keep" else "#ee9c85")
            if (row.get("error") or col == 3 and "soft" in row.get("flags", ())
                    or col == 4 and not LIGHT.isdisjoint(row.get("flags", ()))
                    or col == 5 and row.get("eyes") == "possibly_closed"):
                return QColor("#f2b48c")
            if row.get("recommended") and col in (1, 2):
                return QColor(theme.ACCENT_SOFT)
            if "score" not in row and col:
                return QColor("#777b84")
        if role == ROLE.DisplayRole:
            if col == 0:
                return Path(path).name
            if col == 6:
                return FLAGS[mark]
            if "score" not in row:
                return "待分析" if col == 1 else "—"
            if row["error"]:
                return "读取失败" if col == 1 else "—"
            if col == 1:
                if row["group"] is None:
                    return "—"
                rank = "优选" if row["recommended"] else row["rank"]
                return f'{row["group"]}  /  {rank}'
            if col == 5:
                return culling.EYE_LABELS[row["eyes"]]
            return _metric(row[("score", "sharpness", "exposure")[col-2]])


class CullingPanel(QDialog):
    progress = Signal(int, int, str)

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("智能选片")
        height = dialog_height(owner)
        compact = height < 575
        self.resize(min(1060,owner.width()-32), height if compact else min(616,owner.height()-56))
        self.setMinimumSize(858, min(height, 516))
        self.busy = False
        self.stop_event = threading.Event()
        self.report = None
        self.result_paths = []
        self.destination = 0
        self._mark_steps = []
        self._closed = False
        # Keep a separate source-only cache and request queue. The worker pool
        # outlives the dialog: deleting a QThreadPool here can block Qt waiting
        # for a Python decoder which itself needs the GUI thread to release the GIL.
        self.records = owner.records
        self.display_profile = getattr(owner, "display_profile", None)
        self.edited = set()
        self.thumbs = Thumbnails(self, pool=owner.thumbs.pool)
        self.thumbs.errors.update(owner.thumbs.errors)
        self.thumbs.changed.connect(self._thumbnail)
        self.progress.connect(self._progress, Qt.ConnectionType.QueuedConnection)
        body = QVBoxLayout(self)
        if compact:
            body.setContentsMargins(15,9,15,8)
        else:
            body.setContentsMargins(20,16,20,14)
        body.setSpacing(5 if compact else 9)
        head = QHBoxLayout()
        head.addWidget(label("智能选片","largeTitle"))
        head.addStretch()
        selected = owner.selected_paths()
        available = []
        if len(selected) >= 2:
            available.append((selected, f"已选照片  ·  {len(selected)} 张"))
        if owner.shown:
            available.append((owner.shown, f"当前筛选  ·  {len(owner.shown)} 张"))
        if len(selected) == 1:
            available.append((selected, "当前选中  ·  1 张"))
        available.append((owner.paths, f"整个项目  ·  {len(owner.paths)} 张"))
        saved = getattr(owner,"_culling_review",None)
        if saved and saved["order"] == tuple(owner.import_order):
            self.report = saved["report"]
            previous = [row["path"] for row in self.report["rows"]]
            # A newly selected subset in the gallery takes precedence. The
            # previous report stays directly accessible after a survey.
            fresh = (owner.workspace_stack.currentIndex()==0 and len(selected)>=2 and selected!=previous)
            available = [(paths,title) for paths,title in available if list(paths)!=previous]
            available.insert(1 if fresh else 0, (previous, f"上次分析  ·  {len(previous)} 张"))
        self.scope = choice([(list(paths), title) for paths, title in available])
        self.scope.setMinimumWidth(180)
        head.addWidget(self.scope)
        self.detect = QCheckBox("检测人眼")
        self.detect.setChecked(saved["detect"] if self.report else True)
        self.detect.setToolTip("离线定位，单一正脸且眼部清楚时提示疑似闭眼")
        head.addWidget(self.detect)
        self.scan = button("开始分析",self.start,style="primary")
        head.addWidget(self.scan)
        body.addLayout(head)
        self.status = label("","count")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        body.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setFixedHeight(5)
        self.bar.setTextVisible(False)
        self.bar.hide()
        body.addWidget(self.bar)
        body.addWidget(hline())
        filters = QHBoxLayout()
        self.filter = choice(FILTERS)
        self.filter.setMinimumWidth(147)
        self.order = choice((("group","相近构图优先"),("input","原始顺序"),
                             ("score","得分从高到低"),("focus","清晰度从低到高"),
                             ("exposure","曝光评分从低到高")))
        filters.addWidget(self.filter)
        filters.addWidget(self.order)
        self.counter = label("","count")
        filters.addWidget(self.counter)
        filters.addStretch()
        self.all_rows = button("全选结果", self.toggle_selection, style="normal")
        filters.addWidget(self.all_rows)
        body.addLayout(filters)
        middle = QHBoxLayout()
        middle.setSpacing(15)
        self.table = QTableView()
        self.model = _Table(self)
        self.table.setModel(self.model)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setIconSize(QSize(45,35))
        self.table.setStyleSheet("QTableView{background:#17191c; alternate-background-color:#1e2024;"
            "border:1px solid #303238; selection-background-color:#373c4b; selection-color:#f7f8fa;}"
            "QTableView::item{padding:3px; border:0;}")
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(43)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        for i,width in enumerate((87,59,63,57,89,56),1):
            self.table.setColumnWidth(i,width)
        middle.addWidget(self.table,1)
        side = QWidget()
        side.setFixedWidth(264)
        fields = QVBoxLayout(side)
        fields.setSpacing(4 if compact else 8)
        fields.setContentsMargins(0,0,0,0)
        self.preview = label("")
        self.preview.setStyleSheet("background:#121315;border-radius:4px;")
        self.preview.setFixedSize(264, max(96, min(192, height-324)))
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        fields.addWidget(self.preview)
        self.filename = label("","accent")
        fields.addWidget(self.filename)
        self.detail = label("","count")
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(37)
        fields.addWidget(self.detail)
        self.notice = label("")
        self.notice.setWordWrap(True)
        self.notice.setMaximumHeight(63)
        fields.addWidget(self.notice)
        fields.addStretch()
        self.compare = button("对照同组",self.compare_group,"inspect","normal")
        self.compare.setToolTip("在对照工作区查看已调整的照片，最多 4 张")
        fields.addWidget(self.compare)
        middle.addWidget(side)
        body.addLayout(middle,1)
        body.addWidget(hline())
        foot = QHBoxLayout()
        self.markers = []
        for title, flag, key in (("留用","keep","P"), ("排除","reject","X"), ("清除旗标","none","U")):
            fn = lambda value=flag:self.mark(value)
            control = button(f"{title}  {key}", fn, style="normal")
            self.markers.append(control)
            foot.addWidget(control)
            QShortcut(QKeySequence(key), self, activated=fn)
        self.undo = button("撤销标记", self.undo_mark, tip="撤销本次选片标记  Ctrl+Z")
        QShortcut(QKeySequence("Ctrl+Z"),self,activated=self.undo_mark)
        foot.addWidget(self.undo)
        foot.addStretch()
        self.close_button = button("关闭", self.reject)
        foot.addWidget(self.close_button)
        self.select = button("在图库选中", self.to_gallery, style="normal")
        foot.addWidget(self.select)
        body.addLayout(foot)
        for b in self.findChildren(type(self.scan)):
            b.setAutoDefault(False)
        self.scope.currentIndexChanged.connect(self.scope_changed)
        self.detect.toggled.connect(self.scope_changed)
        self.filter.currentIndexChanged.connect(self.refresh)
        self.order.currentIndexChanged.connect(self.refresh)
        self.table.selectionModel().selectionChanged.connect(self.selection_changed)
        self.table.selectionModel().currentChanged.connect(self.refresh_preview)
        self.table.doubleClicked.connect(self.to_gallery)
        self.scope_changed()

    def scope_changed(self,*_):
        saved = getattr(self.owner,"_culling_review",None)
        self.report = None
        if saved and saved["order"] == tuple(self.owner.import_order) and saved["detect"] == self.detect.isChecked():
            if self.scope.currentData() == [r["path"] for r in saved["report"]["rows"]]:
                self.report = saved["report"]
        self.filter.setCurrentIndex(0)
        self.refresh()

    def _set_status(self, text):
        self.status.setToolTip(text)
        self.status.setText(self.status.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, max(self.width()-50,240)))

    def refresh(self,*_):
        if self.busy:
            return
        loaded = self.report is not None
        self.filter.setEnabled(loaded)
        self.order.setEnabled(loaded)
        self.scan.setText("重新分析" if loaded else "开始分析")
        if loaded:
            report = self.report
            all_rows = report["rows"]
            rows = [r for r in all_rows if _passes(r, self.filter.currentData())]
            order = self.order.currentData()
            if order == "group":
                rows.sort(key=lambda r:(r["group"] is None,r["group"] or 0,r["rank"] or 0))
            elif order == "score":
                rows.sort(key=lambda r:-r["score"] if r["score"] is not None else 1)
            elif order in ("focus","exposure"):
                metric = "sharpness" if order == "focus" else "exposure"
                rows.sort(key=lambda r:r[metric] if r[metric] is not None else 101)
            best = sum(r["recommended"] for r in all_rows)
            failed = sum(bool(r["error"]) for r in all_rows)
            info = (f'{len(all_rows)} 张  ·  {len(report["groups"])} 组相近构图  ·  {best} 张优选'
                    f'  ·  {report["seconds"]:.1f} 秒')
            if failed:
                info += f"  ·  {failed} 张读取失败"
            self._set_status(info+"    "+("  ".join(report["warnings"]) or "仅供同组比较，原片与标记不会自动改变"))
        else:
            rows = [{"path":p} for p in self.scope.currentData()]
            self._set_status("使用原片预览比较清晰度、曝光与相近构图。只有主动设置旗标才会修改项目，不会删除照片。")
        self.model.replace(rows)
        self.table.scrollToTop()
        if rows:
            self.table.setCurrentIndex(self.model.index(0,0))
        self.selection_changed()
        self.refresh_preview()

    def _thumbnail(self, path):
        if self._closed:
            return
        index = self.model.indices.get(path)
        if index is not None:
            idx = self.model.index(index,0)
            self.model.dataChanged.emit(idx,idx,[ROLE.DecorationRole])
            if index == self.table.currentIndex().row():
                self.refresh_preview()

    def current(self):
        index = self.table.currentIndex().row()
        return self.model.rows[index] if 0 <= index < len(self.model.rows) else None

    def refresh_preview(self,*_):
        row = self.current()
        self.compare.setEnabled(not self.busy and bool(row and row.get("group")))
        if not row:
            self.preview.setText("没有符合筛选条件的照片")
            self.filename.clear()
            self.detail.clear()
            self.notice.clear()
            return
        path = row["path"]
        pix = None if row.get("error") else self.thumbs.get(path)
        if pix is None:
            self.preview.setText("无法预览" if row.get("error") or path in self.thumbs.errors else "正在读取…")
        else:
            self.preview.setPixmap(pix.scaled(self.preview.size(),Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))
        self.filename.setText(self.filename.fontMetrics().elidedText(
            Path(path).name,Qt.TextElideMode.ElideMiddle,258))
        self.filename.setToolTip(path)
        text = _summary(row)
        if "score" not in row:
            self.detail.setText("原片预览")
            text = "可先选择分析范围。人眼检测对多人、侧脸和小脸会保留不确定结果。"
        elif row["error"]:
            self.detail.setText("读取失败")
        else:
            area = AREAS[row["focus_area"]]
            exp = AREAS[row["exposure_area"]]
            self.detail.setText(f'{area}清晰度  {_metric(row["sharpness"])}    {exp}曝光  {_metric(row["exposure"])}\n'
                                f'暗部截断  {100*row["clipped_low"]:.1f}%     高光截断  {100*row["clipped_high"]:.1f}%')
            if row.get("same_preview"):
                text = f'与 {Path(row["same_preview"]).name} 预览相同。  '+text
            if row.get("iso_speed") and "high_iso" in row["flags"]:
                text = f'ISO {row["iso_speed"]}  '+text
            if not text:
                if row["recommended"] and self.report["groups"][row["group"]-1]["close_call"]:
                    text = "前两张分数相近，建议放大对照后选择。"
                else:
                    text = "本组优选，建议与同组照片对照。" if row["recommended"] else "未发现明显的画质问题。"
            if row["eyes"] in ("uncertain","multiple"):
                text += "  请手动确认眼部状态。"
        self.notice.setToolTip(text)
        self.notice.setText(self.notice.fontMetrics().elidedText(text,Qt.TextElideMode.ElideRight,648))
        self.compare.setText("对照同组" if not row.get("group") else
                             f'对照第 {row["group"]} 组  ·  最多 4 张')

    def selected_rows(self):
        return [self.model.rows[i.row()] for i in self.table.selectionModel().selectedRows()
                if 0 <= i.row() < len(self.model.rows)]

    def selection_changed(self,*_):
        selected = self.selected_rows()
        count = len(selected)
        total = len(self.model.rows)
        self.counter.setText(f"已选 {count} / {total} 张")
        self.all_rows.setEnabled(bool(total) and not self.busy)
        self.all_rows.setText("取消全选" if count == total and count else "全选结果")
        self.select.setEnabled(count > 0 and not self.busy)
        markable = any(not r.get("error") for r in selected)
        for b in self.markers:
            b.setEnabled(markable and not self.busy)
        self.undo.setEnabled(bool(self._mark_steps) and not self.busy)

    def toggle_selection(self):
        if len(self.selected_rows()) == len(self.model.rows):
            self.table.clearSelection()
        else:
            self.table.selectAll()

    def start(self):
        if self.busy:
            self.stop_event.set()
            self.scan.setEnabled(False)
            self._set_status("正在停止，已完成的上次分析仍会保留…")
            return
        if self.owner.locked():
            return
        paths = self.scope.currentData()
        digest = {p:self.records[p]["sha256"] for p in paths if self.records[p].get("sha256")}
        pending=self.owner._pending_relinks()
        stamps=self.owner._import_stamps.copy()
        detect = self.detect.isChecked()
        self.stop_event.clear()
        self.busy = True
        for w in (self.filter,self.order,self.detect,self.scope,self.table,self.compare,self.close_button):
            w.setEnabled(False)
        self.selection_changed()
        self.bar.setRange(0,len(paths))
        self.bar.setValue(0)
        self.bar.show()
        self.scan.setText("停止分析")
        self._set_status("正在读取原片预览…")

        def work():
            try:
                result = culling.analyze(paths, hashes=digest, unverified=pending, stamps=stamps, detect_people=detect,
                                         cancel=self.stop_event.is_set, progress=self.progress.emit)
                return result, ""
            except engine.RenderCancelled:
                return None, "分析已停止，原片与项目标记保持不变"
            except Exception as exc:
                return None, "分析中断  "+str(exc)

        def done(result):
            self.busy = False
            self.bar.hide()
            for w in (self.detect,self.scope,self.table,self.scan,self.close_button):
                w.setEnabled(True)
            report, message = result
            if report is not None:
                for row in report["rows"]:
                    if row.get("error")==catalog.UNVERIFIED_SOURCE:
                        self.owner._flag_unverified(row["path"])
                self.owner._culling_review = {"order":tuple(self.owner.import_order),
                                              "report":report,"detect":detect}
                self.report = report
                self.filter.setCurrentIndex(0)
            self.refresh()
            if message:
                self._set_status(message)
            self.owner.statusBar().showMessage(message or "已完成本地选片分析",6000)

        self.owner.queue_job("cull",work,done,"正在本地分析照片…")

    def _progress(self,n,total,path):
        if self.busy and not self.stop_event.is_set():
            self.bar.setValue(n)
            self._set_status(f"正在分析  {n} / {total}    {Path(path).name}")

    def _checked_paths(self, rows):
        paths = []
        for row in rows:
            path = row["path"]
            if row.get("error"):
                continue
            if "stamp" in row:
                try:
                    stat = Path(path).stat()
                    if [stat.st_size, stat.st_mtime_ns] != row["stamp"]:
                        raise ValueError
                except (OSError,ValueError):
                    self._set_status(f"{Path(path).name} 已变化或移走，请重新分析后再标记")
                    return []
            paths.append(path)
        return paths

    def mark(self, flag):
        if self.busy or self.owner.locked():
            return
        rows = self.selected_rows()
        paths = self._checked_paths(rows)
        if not paths:
            return
        if all(self.records[p]["flag"] == flag for p in paths):
            self._set_status("选中的照片已使用该旗标")
            return
        self.owner.mark_photos("flag",flag,paths)
        self._mark_steps.append(self.owner._order_actions[-1])
        self._mark_steps = self._mark_steps[-len(self.owner._order_actions):]
        self.table.viewport().update()
        self.selection_changed()
        note = f"  ·  {len(rows)-len(paths)} 张读取失败，已跳过" if len(rows) > len(paths) else ""
        self._set_status(f"已更新 {len(paths)} 张照片的旗标，可撤销"+note)

    def undo_mark(self):
        if (self.busy or not self._mark_steps or not self.owner._order_actions
                or self._mark_steps[-1] is not self.owner._order_actions[-1]):
            return
        self.owner.undo_mark()
        self._mark_steps.pop()
        self.table.viewport().update()
        self.selection_changed()
        self._set_status("已撤销本次最后一项标记")

    def compare_group(self):
        row = self.current()
        if self.busy or not row or not row.get("group"):
            return
        group = self.report["groups"][row["group"]-1]
        paths = list(dict.fromkeys([row["path"], *group["paths"]]))[:4]
        by_path = {r["path"]:r for r in self.report["rows"]}
        if not self._checked_paths([by_path[p] for p in paths]):
            return
        self.result_paths = paths
        self.destination = 2
        self.accept()

    def to_gallery(self,*_):
        if not self.busy:
            selected = self.selected_rows()
            if selected:
                self.result_paths = [r["path"] for r in selected]
                self.destination = 0
                self.accept()

    def reject(self):
        if self.busy:
            self.start()
            return
        super().reject()

    def shutdown(self):
        self._closed = True
        self.thumbs.stop()
        self.deleteLater()
