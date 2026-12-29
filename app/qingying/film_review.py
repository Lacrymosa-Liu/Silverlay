"""A reversible comparison of film prints on the editor's working image."""
from __future__ import annotations

from collections import OrderedDict
from threading import Event

from PySide6.QtCore import QEvent, QSize, Qt, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QListWidgetItem, QPushButton,
                               QSizePolicy, QVBoxLayout)

from . import display_color, engine, film_presets, style_cards
from .canvas import PhotoCanvas, rgb_image
from .dialogs import choice, dialog_height
from .shell import box, button, label


class ProofGrid(style_cards.StyleCards):
    """Use the inspector's colour-managed proofs and whole-frame delegate."""

    def __init__(self, parent):
        super().__init__("film", parent)
        # The inspector uses a fixed-height scroll item. Here the dialog
        # allocates the space first, avoiding a size-hint / resize loop.
        self.setMinimumHeight(138)
        self.setMaximumHeight(730)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)

    def reflow(self):
        available = self.viewport().height() - 1
        columns = 3 if available < 365 else 2
        rows = 6 // columns
        h = max(1, available // rows)
        size = QSize(max(1, (self.viewport().width()-1)//columns), h)
        if size != self.gridSize():
            self.setGridSize(size)


class FilmReview(QDialog):
    """Only the selected, finished candidate may leave this dialog.

    Each proof is an actual render, not an enlargement of the small tile.
    Run one at a time on the editor's thumbnail worker. Jumping across the
    grid only queues the latest pair. Closing never waits on a private pool.
    """

    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowTitle("Silverlay  ·  胶片试片")
        self._pool = owner.thumbnail_pool
        self._source = owner.card_lists["film"]
        self._signature = owner.signature()
        self._master = owner.preview
        self._profile = owner.display_profile
        current, self._state = owner.snapshot()
        self._recipes = {"current": current}
        self._names = {"current": "当前调整"}
        if current["film_enabled"]:
            self._recipes["off"] = {**current, "film_enabled": False}
            self._names["off"] = "不加胶片"
        self._descriptions = {item["id"]: item["description"] for item in film_presets.catalog()}
        self._ids = [self._source.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self._source.count())]
        for i, key in enumerate(self._ids):
            self._recipes[key] = owner._params_for_style("film", key)
            self._names[key] = self._source.item(i).text()
        self._job = None
        self._closed = False
        self._shown = None
        self._images = OrderedDict()
        self._errors = {}
        self._applied = film_presets.selected(current)
        self._face = (self._state.get("face") or {}).get("bbox")
        self._map = owner.canvas.source_map
        if not owner.canvas.edit_ready or owner.display_revision != owner.revision:
            self._face = None
        elif (owner.canvas.precise_origin and owner.canvas.precise_origin[3] is self._master
              and owner._shown_profile == (self._profile.key, "off") and owner.canvas.after is not None):
            self._images["current"] = owner.canvas.after
            if self._applied:
                self._images[self._applied] = owner.canvas.after
        self.resize(min(max(owner.width()-52, 980), 1720, owner.screen().availableGeometry().width()-32),
                    min(max(owner.height()-28, 652), 1140, dialog_height(owner)))
        self._build()
        self.finished.connect(self._stop)
        self._source.model().dataChanged.connect(self._thumbnails)
        self._thumbnails()
        self._select(self.grid.currentRow())

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 9, 12, 10)
        outer.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(label("胶片对照", "modeTitle"))
        head.addStretch()
        self.scale = label("", "fileInfo")
        self.scale.setToolTip("相对于工作预览的缩放比例，交付尺寸在导出时设置")
        head.addWidget(self.scale)
        self.fit = button("适应", lambda: self.canvas.set_native(False), "expand", tip="适应窗口  F")
        self.detail = button("面部", self._inspect, "detailFace", tip="放大当前人物或回到之前的位置  D", check=True)
        self.detail.setVisible(bool(self._face))
        self.split = button("分屏", self._compare, "compare", "quiet", "拖动分割线对照两种处理  Y", True)
        self.split.setChecked(True)
        self.hold = button("按住看参照", style="normal", tip="按住查看左图，松开回到试片  反斜杠")
        self.hold.pressed.connect(lambda: self._hold(True))
        self.hold.released.connect(lambda: self._hold(False))
        for b in (self.fit, self.detail, self.split, self.hold):
            head.addWidget(b)
        outer.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(12)
        outer.addLayout(body, 1)
        self.canvas = PhotoCanvas()
        self.canvas.setAccessibleName("胶片试片对照")
        self.canvas.comparison_labels = ("参照", "试片")
        self.canvas.setMinimumSize(320, 224)
        self.canvas.set_loading("胶片试片")
        self.canvas.zoom_changed.connect(self._zoom_status)
        self.canvas.hint.connect(self._hint)
        body.addWidget(self.canvas, 1)
        panel, side = box("filmProof", True, gap=7)
        panel.setFixedWidth(312)
        body.addWidget(panel)
        ref = QHBoxLayout()
        ref.addWidget(label("参照", "fileInfo"))
        self.reference = choice(list(self._names.items()))
        self.reference.setAccessibleName("左侧参照照片")
        if self._applied:
            self.reference.setCurrentIndex(self.reference.findData("off"))
        ref.addWidget(self.reference, 1)
        side.addLayout(ref)
        self.title = label("", "sectionTitle")
        side.addWidget(self.title)
        self.grid = ProofGrid(self)
        self.grid.setAccessibleName("选择试片，确认应用前不会改动照片")
        for i, key in enumerate(self._ids):
            item = QListWidgetItem(self._names[key])
            item.setToolTip(self._source.item(i).toolTip())
            self.grid.addItem(item)
        index = self._ids.index(self._applied) if self._applied else max(0, self._source.currentRow())
        self.grid.setCurrentRow(index)
        self.grid.currentRowChanged.connect(self._select)
        self.reference.currentIndexChanged.connect(self._refresh)
        side.addWidget(self.grid, 1)
        self.description = label("", "count")
        self.description.setWordWrap(True)
        side.addWidget(self.description)
        side.addWidget(label("保留人像精修与手动调色，替换创意滤镜。", "muted"))
        foot = QHBoxLayout()
        self.status = label("", "fileInfo")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        foot.addWidget(self.status, 1)
        self.retry = button("重新预览", self._retry, style="normal")
        self.retry.hide()
        foot.addWidget(self.retry)
        self.cancel = button("取消", self.reject)
        self.apply = button("应用", self.accept, style="primary")
        self.apply.setFixedWidth(192)
        foot.addWidget(self.cancel)
        foot.addWidget(self.apply)
        outer.addLayout(foot)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        for key, action in (("F", self.fit.click), ("Y", self.split.click),
                            ("Left", lambda: self._step(-1)), ("Right", lambda: self._step(1)),
                            ("[", lambda: self.canvas.move_split(step=-.05)),
                            ("]", lambda: self.canvas.move_split(step=.05)),
                            ("D", self.detail.click), ("Ctrl+Return", self.apply.click)):
            QShortcut(QKeySequence(key), self, action)
        self.canvas.setFocus()

    def matches(self, owner):
        return (owner.preview is self._master and owner.signature() == self._signature and
                owner.display_profile is self._profile and not owner.locked())

    @Slot()
    def _thumbnails(self):
        for i in range(len(self._ids)):
            frame = self._source.item(i).data(style_cards.IMAGE)
            if frame is not None:
                self.grid.item(i).setData(style_cards.IMAGE, frame)

    def _step(self, step):
        self.grid.setCurrentRow((self.grid.currentRow()+step) % len(self._ids))

    def _select(self, index):
        self.stock = self._ids[index]
        for i in range(len(self._ids)):
            self.grid.item(i).setData(style_cards.TRIAL, i == index)
        self.description.setText(self._descriptions[self.stock])
        self.apply.setText("已应用" if self.stock == self._applied else "应用   " + self._names[self.stock])
        self.apply.setAccessibleName(self.apply.text())
        self.apply.setToolTip(self.apply.text() + "   Ctrl+Enter")
        self._refresh()

    def _zoom_status(self):
        self.scale.setText(f"预览  {self.canvas.display_scale:.0%}")
        self.detail.setChecked(self.canvas.face_bookmark is not None)

    def _inspect(self):
        if self._face:
            self.canvas.inspect_person(self._face)
        self.detail.setChecked(self.canvas.face_bookmark is not None)

    def _compare(self):
        self.canvas.compare = self.split.isChecked()
        self.canvas.keep_split_visible()
        self.canvas.update()

    def _hold(self, held):
        self.canvas.original = held
        self._allow_apply()
        self.canvas.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Backslash and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self._hold(True)
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self._hold(False)
        else:
            super().keyReleaseEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow() and hasattr(self, "canvas"):
            self._hold(False)
        super().changeEvent(event)

    def _hint(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def _retry(self):
        self._errors.clear()
        self._refresh()

    def _allow_apply(self):
        self.apply.setEnabled(self._shown == (self.reference.currentData(), self.stock)
                              and not self.canvas.original and self.stock != self._applied)

    def _refresh(self):
        if self._closed:
            return
        pair = self.reference.currentData(), self.stock
        missing = [key for key in pair if key not in self._images]
        self.apply.setEnabled(False)
        failed = any(key in self._errors for key in missing)
        self.retry.setVisible(failed)
        suffix = "    预览失败" if failed else "    正在准备" if missing else ""
        self.title.setText("试片   " + self._names[self.stock] + suffix)
        if self._job and self._job[0].kind not in missing:
            self._job[1].set()
        if not missing:
            for key in pair:
                self._images.move_to_end(key)
            a, b = (self._images[key] for key in pair)
            self._shown = pair
            self.canvas.set_images(a, b, b.size().toTuple(), source_map=self._map)
            self._compare()
            self._zoom_status()
            self._allow_apply()
            self._hint("参照和试片相同，可切换到另一款胶片。" if pair[0] == pair[1] else
                       "左右键切换试片，滚轮放大，拖动平移   ·   Ctrl+Enter 应用")
            return
        prior = "   ·   仍显示 " + " / ".join(self._names[k] for k in self._shown) if self._shown else ""
        for key in missing:
            if key in self._errors:
                self._hint(self._names[key]+"  预览失败"+prior+"。"+self._errors[key])
                return
        key = missing[0]
        self._hint("正在准备 "+self._names[key]+prior)
        if self._job is not None:
            return
        from .ui import Job
        master, profile, state, params = self._master, self._profile, self._state, self._recipes[key]
        stop = Event()

        def render():
            rgb, alpha = engine.render_with_alpha(master, params, portrait_state=state, cancel_check=stop.is_set)
            if stop.is_set():
                raise engine.RenderCancelled()
            return display_color.preview_image(rgb_image(rgb, alpha), profile)

        job = Job(key, render)
        self._job = job, stop
        job.signals.result.connect(self._ready)
        self._pool.start(job)

    @Slot(object, object, object)
    def _ready(self, key, image, error):
        _, stop = self._job
        self._job = None
        if self._closed:
            return
        if not stop.is_set():
            if error:
                self._errors[key] = error[0]
            else:
                self._images[key] = image
                while len(self._images) > 4:
                    self._images.popitem(last=False)
        self._refresh()

    def _stop(self):
        self._closed = True
        if self._job:
            self._job[1].set()
