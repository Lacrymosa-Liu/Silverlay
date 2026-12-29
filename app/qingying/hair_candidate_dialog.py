"""Inspect isolated hair proposals in a source-oriented, non-destructive preview."""
from __future__ import annotations

import copy
import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFrame, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QSlider, QVBoxLayout, QWidget)

from . import studio_theme, theme
from .hair import apply_hair_cleanup
from .hair_candidates import propose_strokes

ACCENT = QColor(theme.ACCENT)
MARK = QColor("#FFDD73")
CHECKED = QColor("#69E0BE")


class RegionView(QLabel):
    region = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.start = self.end = None
        self.dragging = False
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("拖动鼠标框选一小块碎发区域")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = True
            self.start = self.end = event.position().toPoint()
            self.update()

    def mouseMoveEvent(self, event):
        if self.dragging:
            self.end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if not self.dragging or event.button() != Qt.MouseButton.LeftButton:
            return
        self.dragging = False
        self.end = event.position().toPoint()
        box = QRect(self.start, self.end).normalized().intersected(self.rect())
        self.region.emit((box.left(), box.top(), box.right()+1, box.bottom()+1))
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.start is not None and self.end is not None:
            painter = QPainter(self)
            box = QRect(self.start, self.end).normalized().intersected(self.rect())
            painter.setPen(QPen(QColor(10, 11, 14, 190), 3))
            painter.drawRect(box)
            painter.setPen(QPen(ACCENT, 1))
            painter.drawRect(box)
            painter.end()


def _pixmap(rgb, width, height, dpr):
    width, height = max(1, round(width*dpr)), max(1, round(height*dpr))
    interpolation = cv2.INTER_AREA if width < rgb.shape[1] else cv2.INTER_CUBIC
    frame = cv2.resize(rgb, (width, height), interpolation=interpolation)
    a = np.uint8(np.clip(frame, 0., 1.)*255.+.5)
    image = QPixmap.fromImage(QImage(a.data, width, height, a.strides[0],
                                     QImage.Format.Format_RGB888).copy())
    image.setDevicePixelRatio(dpr)
    return image


def _label(text, name="muted"):
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


def _button(text, slot, name=""):
    b = QPushButton(text)
    b.setAutoDefault(False)
    b.setObjectName(name)
    b.clicked.connect(slot)
    return b


def _segments(parent, labels, activate):
    box = QWidget()
    box.setObjectName("segbox")
    row = QHBoxLayout(box)
    row.setContentsMargins(3, 3, 3, 3)
    row.setSpacing(2)
    group = QButtonGroup(parent)
    for idx, text in enumerate(labels):
        b = QPushButton(text)
        b.setAutoDefault(False)
        b.setObjectName("seg")
        b.setCheckable(True)
        b.setChecked(idx == 0)
        group.addButton(b, idx)
        row.addWidget(b, 1)
    group.idClicked.connect(activate)
    return box, group


class HairCandidateDialog(QDialog):
    """Confirm only strokes that were reviewed for the current region and ticks."""
    def __init__(self, rgb, alpha=None, parent=None, protected=None):
        super().__init__(parent)
        self.setWindowTitle("Silverlay · 碎发候选")
        self.setStyleSheet(studio_theme.STYLE + f"""
            QFrame#well {{ background:{theme.CANVAS}; border:1px solid {theme.LINE}; border-radius:9px; }}
            QListWidget#strands {{ background:{theme.PANEL}; border-radius:9px; padding:5px; }}
            QListWidget#strands::item {{ padding:10px 6px; }}
            QListWidget#strands::indicator {{ width:16px; height:16px; border-radius:4px; }}
            QListWidget#strands::indicator:unchecked {{ background:{theme.INK}; border:1px solid #65656E; }}
            QListWidget#strands::indicator:checked {{ background:{theme.ACCENT}; border:1px solid {theme.ACCENT}; }}
            QLabel#mainHeading {{ font-size:16px; font-weight:600; }}
            QLabel#hairLevel {{ color:{theme.ACCENT_SOFT}; font-size:13px; font-weight:600; }}
            QLabel#hairStatus {{ color:{theme.TEXT_2}; font-size:12px; }}
            QPushButton#primary:disabled {{ background:{theme.RAISED}; color:{theme.TEXT_4}; }}
        """)
        self.rgb = np.asarray(rgb, np.float32).copy()
        self.alpha, self.protected = alpha, protected
        self.candidates, self.selected_strokes = [], []
        self._box = self._review = self._after = None
        # The editor activates cleanup when a confirmed set is added at zero.
        self.amount = float(getattr(parent, "params", {}).get("hair_cleanup_amount", 100.) or 100.)
        h, w = self.rgb.shape[:2]
        width = min(1180, max(1010, parent.width()-64)) if parent else 1160
        height = min(644, max(584, parent.height()-96)) if parent else 636
        area = (parent or self).screen().availableGeometry()
        width, height = min(width, area.width()-24), min(height, area.height()-48)
        compact = width < 1010 or height < 584
        self.setFixedSize(width, height)
        pane = (width-(286 if compact else 327))//2
        photo_height = height-(165 if compact else 198)
        self.scale = min(1., (pane-2)/w, (photo_height-2)/h)
        self.view = RegionView()
        self.view.region.connect(self.detect)
        self.view.setFixedSize(max(1, round(w*self.scale)), max(1, round(h*self.scale)))
        self.detail = QLabel("拖动左图框选区域\n这里将放大显示选区")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setObjectName("muted")
        self.detail.setFixedSize(pane-2, photo_height-2)
        self.items = QListWidget()
        self.items.setObjectName("strands")
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.items.itemChanged.connect(self._changed)
        self.items.currentRowChanged.connect(self._focus)

        layout = QVBoxLayout(self)
        if compact:
            layout.setContentsMargins(12, 9, 12, 9)
        else:
            layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(6 if compact else 11)
        title = QHBoxLayout()
        header = _label("碎发候选", "mainHeading")
        title.addWidget(header)
        title.addSpacing(10)
        title.addWidget(_label("在原片上框选，逐条预览后应用。已有调整会在主画布叠加。"))
        title.addStretch()
        title.addWidget(_label(f"实验功能   ·   {w} × {h}"))
        layout.addLayout(title)
        row = QHBoxLayout()
        row.setSpacing(10 if compact else 14)
        layout.addLayout(row, 1)
        self.region_status = _label("拖动框选")
        self.zoom = _label("局部放大")
        self.count = _label("已选 0 条")
        self.status = _label("建议框入一小段孤立发丝，避开眉眼和背景线条。", "hairStatus")
        self.status.setWordWrap(True)
        mode_ctl, self.mode = _segments(self, ["候选", "原片", "修复预览"], self._mode)
        self.mode.button(2).setEnabled(False)
        self.mode.button(1).setEnabled(False)
        polarity_ctl, self.polarity = _segments(self, ["暗线", "亮线", "全部"], self._polarity)
        self.polarity.button(0).setToolTip("查找浅色背景上的暗发丝")
        self.polarity.button(1).setToolTip("查找深色背景上的亮发丝")
        self.polarity.button(2).setToolTip("分别查找亮线和暗线，逐条筛选")
        for index, (caption, note) in enumerate((("原片范围", self.region_status),
                                                  ("细节对比", self.zoom),
                                                  ("选择发丝", self.count))):
            panel = QVBoxLayout()
            panel.setSpacing(5 if compact else 8)
            row.addLayout(panel, 1 if index == 2 else 0)
            line = QHBoxLayout()
            line.addWidget(_label(caption, "cardTitle"))
            line.addStretch()
            line.addWidget(note)
            panel.addLayout(line)
            if index == 2:
                panel.addWidget(polarity_ctl)
                panel.addWidget(self.items, 1)
                line = QHBoxLayout()
                self.current_stroke = _label("单笔力度", "cardTitle")
                self.level = _label("—", "hairLevel")
                line.addWidget(self.current_stroke)
                line.addStretch()
                line.addWidget(self.level)
                panel.addLayout(line)
                self.strength = QSlider(Qt.Orientation.Horizontal)
                self.strength.setRange(1, 100)
                self.strength.setAccessibleName("当前候选的单笔修复力度")
                self.strength.setEnabled(False)
                self.strength.valueChanged.connect(self._strength_changed)
                panel.addWidget(self.strength)
                hint = _label("点行定位，勾选要修复的线条。\n候选中可能包含反光或背景细线。")
                hint.setWordWrap(True)
                panel.addWidget(hint)
                continue
            well = QFrame()
            well.setObjectName("well")
            well.setFixedSize(pane, photo_height)
            wrap = QHBoxLayout(well)
            wrap.setContentsMargins(0, 0, 0, 0)
            wrap.addWidget(self.detail if index else self.view, 0, Qt.AlignmentFlag.AlignCenter)
            panel.addWidget(well)
            if index == 0:
                panel.addWidget(_label("重选区域或切换明暗会清空勾选。"), 1)
            else:
                panel.addWidget(mode_ctl, 1)
        controls = QHBoxLayout()
        controls.setSpacing(10)
        controls.addWidget(self.status, 1)
        controls.addWidget(_button("取消", self.reject))
        self.apply_button = _button("应用选中", self.confirm, "primary")
        self.apply_button.setEnabled(False)
        controls.addWidget(self.apply_button)
        layout.addLayout(controls)
        self.show_image(self.rgb)

    def _overlay(self, pixmap, rect, detail):
        h, w = self.rgb.shape[:2]
        x0, y0, x1, y1 = rect
        size = pixmap.deviceIndependentSize()
        scale = np.array([size.width()/(x1-x0), size.height()/(y1-y0)])
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        current = self.items.currentRow()
        order = sorted(range(len(self.candidates)), key=lambda i: i == current)
        for i in order:
            c = self.candidates[i]
            checked = self.items.item(i).checkState() == Qt.CheckState.Checked
            pts = np.asarray(c["stroke"]["points"])*[w-1, h-1]
            pts = (pts-[x0, y0]+.5)*scale-.5
            poly = QPolygonF([QPointF(float(x), float(y)) for x, y in pts])
            active = i == current
            colour = CHECKED if checked else MARK if active else QColor(174, 186, 255, 190)
            painter.setPen(QPen(QColor(8, 9, 13, 190), 3.2 if active else 2.2))
            painter.drawPolyline(poly)
            painter.setPen(QPen(colour, 1.8 if active else 1.1))
            painter.drawPolyline(poly)
            if detail and (active or checked):
                px, py = pts[len(pts)//2]
                label = QRectF(px+6, py-24, 25, 20)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(colour)
                painter.drawRoundedRect(label, 5, 5)
                painter.setPen(QColor(theme.INK))
                painter.drawText(label, Qt.AlignmentFlag.AlignCenter, str(i+1))
        painter.end()

    def show_image(self, rgb, overlay=False):
        h, w = self.rgb.shape[:2]
        dpr = self.devicePixelRatioF()
        overview = _pixmap(rgb, self.view.width(), self.view.height(), dpr)
        if overlay:
            self._overlay(overview, (0, 0, w, h), False)
        self.view.setPixmap(overview)
        if not self._box:
            self.detail.setText("拖动左图框选区域\n这里将放大显示选区")
            self.zoom.setText("局部放大")
            return
        x0, y0, x1, y1 = self._box
        i = self.items.currentRow()
        if i >= 0:
            # A focused row zooms to this curve, with enough background for
            # judging patch boundaries. Before and after use the identical ROI.
            pts = np.asarray(self.candidates[i]["stroke"]["points"])*[w-1, h-1]
            cx, cy = (pts.min(0)+pts.max(0))*.5
            size = max(94, int(np.ptp(pts, axis=0).max()+56))
            x0, y0 = max(0, round(cx-size/2)), max(0, round(cy-size/2))
            x1, y1 = min(w, x0+size), min(h, y0+size)
            x0, y0 = max(0, x1-size), max(0, y1-size)
        scale = min(self.detail.width()/(x1-x0), self.detail.height()/(y1-y0), 5./dpr)
        image = _pixmap(rgb[y0:y1, x0:x1], max(1, round((x1-x0)*scale)),
                        max(1, round((y1-y0)*scale)), dpr)
        if overlay:
            self._overlay(image, (x0, y0, x1, y1), True)
        self.detail.setPixmap(image)
        tag = ("候选", "原片", "修复")[self.mode.checkedId()]
        self.zoom.setText(f"{tag}   ·   {scale*dpr*100:.0f}%")

    def _polarity(self, _):
        if self._box:
            self._detect_pixels(self._box)

    def detect(self, box):
        h, w = self.rgb.shape[:2]
        x, y, u, v = box
        # Each axis was rounded separately when the source view was laid out.
        vw, vh = self.view.width(), self.view.height()
        rect = (max(0, math.floor(x*w/vw)), max(0, math.floor(y*h/vh)),
                min(w, math.ceil(u*w/vw)), min(h, math.ceil(v*h/vh)))
        self._detect_pixels(rect)

    def _detect_pixels(self, box):
        self.candidates, self.selected_strokes = [], []
        self._review = self._after = self._box = None
        self.apply_button.setEnabled(False)
        self.mode.button(0).setChecked(True)
        self.mode.button(1).setEnabled(False)
        self.mode.button(2).setEnabled(False)
        self.region_status.setText("拖动框选")
        self.count.setText("已选 0 条")
        self.items.blockSignals(True)
        self.items.clear()
        self.items.blockSignals(False)
        self._sync_strength()
        x0, y0, x1, y1 = box
        if x1-x0 < 8 or y1-y0 < 8:
            self.status.setText("框选范围过小，请保留发丝两侧的背景。")
            self.show_image(self.rgb)
            return
        polarity = ("dark", "bright", "both")[self.polarity.checkedId()]
        try:
            self.candidates = propose_strokes(self.rgb, box, self.alpha, self.protected,
                                               polarity=polarity)
        except (ValueError, cv2.error) as exc:
            self.status.setText(str(exc))
            self.show_image(self.rgb)
            return
        self._box = box
        self.region_status.setText(f"选区   {x1-x0} × {y1-y0}")
        self.mode.button(1).setEnabled(True)
        self.items.blockSignals(True)
        for i, c in enumerate(self.candidates):
            kind = "暗线" if c["polarity"] == "dark" else "亮线"
            item = QListWidgetItem(f'   {i+1:02d}    {kind}     {c["length"]:.0f} px')
            item.setToolTip(f'预览笔刷半径 {c["radius_pixels"]:.1f} 像素')
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.items.addItem(item)
        if self.candidates:
            self.items.setCurrentRow(0)
        self.items.blockSignals(False)
        self.status.setText("请选择需要修复的发丝，然后查看修复预览。" if self.candidates else
                            "未找到完整且两侧背景一致的细线。可以换一个范围或使用手工笔刷。")
        self._refresh_count()
        self._sync_strength()
        self.show_image(self.rgb, True)

    def chosen(self):
        if self.items.count() != len(self.candidates):
            return []
        return [c["stroke"] for i, c in enumerate(self.candidates)
                if self.items.item(i).checkState() == Qt.CheckState.Checked]

    def _refresh_count(self):
        n = len(self.chosen())
        self.count.setText(f"已选 {n} / {len(self.candidates)}")
        self.mode.button(2).setEnabled(n > 0)

    def _changed(self, item):
        self._review = self._after = None
        self.selected_strokes = []
        self.apply_button.setEnabled(False)
        self.mode.button(0).setChecked(True)
        self.items.setCurrentItem(item)
        self._refresh_count()
        self.status.setText("点击「修复预览」检查接缝和背景纹理，确认后再应用。" if self.chosen()
                            else "请勾选需要修复的发丝。取消不会修改照片。")
        self.show_image(self.rgb, True)

    def _sync_strength(self):
        i = self.items.currentRow()
        self.strength.setEnabled(i >= 0)
        self.strength.blockSignals(True)
        if i >= 0:
            value = round(self.candidates[i]["stroke"]["strength"]*100.)
            self.strength.setValue(value)
            self.level.setText(f"{value}%")
            self.current_stroke.setText(f"{i+1:02d}   单笔力度")
        else:
            self.strength.setValue(1)
            self.level.setText("—")
            self.current_stroke.setText("单笔力度")
        self.strength.blockSignals(False)

    def _strength_changed(self, value):
        i = self.items.currentRow()
        if i < 0:
            return
        self.level.setText(f"{value}%")
        self.candidates[i]["stroke"]["strength"] = value/100.
        if self.items.item(i).checkState() == Qt.CheckState.Checked:
            self._changed(self.items.item(i))
        else:
            self.status.setText(f"已调整第 {i+1} 条的单笔力度，勾选后才会参与修复。")

    def _focus(self, _):
        self._sync_strength()
        mode = self.mode.checkedId()
        self.show_image(self._after if mode == 2 and self._after is not None else self.rgb, mode == 0)

    def _mode(self, index):
        if index == 2:
            self.preview()
        else:
            self.show_image(self.rgb, index == 0)

    def preview(self):
        selected = self.chosen()
        if not selected:
            self.mode.button(0).setChecked(True)
            self.status.setText("请先勾选需要修复的发丝。")
            return
        if selected != self._review:
            strokes = [{**s, "strength": s["strength"]*self.amount/100.} for s in selected]
            try:
                after = apply_hair_cleanup(self.rgb, {"hair_cleanup": strokes}, self.alpha, self.protected)
            except (ValueError, cv2.error) as exc:
                self.mode.button(0).setChecked(True)
                self.apply_button.setEnabled(False)
                self.status.setText(str(exc))
                return
            self._after = after
            self._review = copy.deepcopy(selected)
        self.mode.button(2).setChecked(True)
        self.show_image(self._after)
        self.status.setText(f"去碎发总力度 {self.amount:.0f}% × 每条单笔力度 · 可切换原片对比，应用后请在主画布检查原尺寸。")
        self.apply_button.setEnabled(True)

    def confirm(self):
        strokes = self.chosen()
        if not strokes or self._review != strokes:
            self.status.setText("请勾选发丝并查看修复预览，再应用。")
            return
        self.selected_strokes = copy.deepcopy(strokes)
        self.accept()
