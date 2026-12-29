"""Explicit, single-stroke review UI. This module never edits a recipe or saves a file."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout,
                              QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget)


class _ClickOnlyButton(QPushButton):
    """Do not let Enter/Space inadvertently authorize a destructive-looking preview."""
    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            event.ignore()
        else:
            super().keyPressEvent(event)


class GuideView(QWidget):
    started = Signal()
    finished = Signal(object)
    invalid = Signal(str)

    def __init__(self, rgb, alpha, guard, parent=None):
        super().__init__(parent)
        self.setObjectName('guidedView')
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.h, self.w = rgb.shape[:2]
        self.scale = 1.0
        self.guide = []
        self.proposal = []
        self.drawing = False
        self.alpha = alpha
        self.guard = guard
        self.guard_pixmap = None
        if guard is not None:
            rgba = np.zeros((self.h, self.w, 4), np.uint8)
            rgba[np.asarray(guard, bool)] = [245, 95, 108, 55]
            overlay = QImage(rgba.data, self.w, self.h, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
            self.guard_pixmap = QPixmap.fromImage(overlay)
        self.overlays = True
        self.set_image(rgb)

    def set_image(self, rgb):
        # Keep transient alpha-compositing work bounded; no full-frame float64 grid.
        a = np.empty((self.h, self.w, 3), dtype=np.uint8)
        xx = np.arange(self.w, dtype=np.int32)[None, :]
        for top in range(0, self.h, 128):
            bottom = min(self.h, top+128)
            tile = np.clip(np.asarray(rgb[top:bottom], dtype=np.float32), 0, 1)
            if self.alpha is not None:
                yy = np.arange(top, bottom, dtype=np.int32)[:, None]
                checks = np.where((xx//12+yy//12) % 2, np.float32(.23), np.float32(.31))
                alpha = np.asarray(self.alpha[top:bottom], np.float32)
                tile = tile*alpha[..., None]+checks[..., None]*(1-alpha[..., None])
            a[top:bottom] = np.rint(tile*255).astype(np.uint8)
        self.pixmap = QPixmap.fromImage(QImage(a.data, self.w, self.h, a.strides[0], QImage.Format.Format_RGB888).copy())
        self.update()

    def set_scale(self, scale):
        self.scale = float(scale)
        self.setFixedSize(max(1, int(round(self.w*self.scale))), max(1, int(round(self.h*self.scale))))
        self.update()

    def source_point(self, pos):
        # Use actual display dimensions, not the nominal scale rounded to widget size.
        if not (0 <= pos.x() < self.width() and 0 <= pos.y() < self.height()):
            return None
        return (float(np.clip((pos.x()+.5)*self.w/self.width()-.5, 0, self.w-1)),
                float(np.clip((pos.y()+.5)*self.h/self.height()-.5, 0, self.h-1)))

    def _abort(self):
        self.drawing = False
        self.guide = []
        self.proposal = []
        self.invalid.emit('笔迹越出照片，已取消这笔。请在照片内重新描画。')
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.started.emit()
        point = self.source_point(event.position())
        if point is None:
            self._abort()
            return
        self.drawing = True
        self.guide = [point]
        self.proposal = []
        self.update()

    def mouseMoveEvent(self, event):
        if not self.drawing:
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            self._abort()
            return
        point = self.source_point(event.position())
        if point is None:
            self._abort()
            return
        if np.linalg.norm(np.asarray(point)-self.guide[-1]) >= .4:
            self.guide.append(point)
        if len(self.guide) > 8192:
            self._abort()
            return
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self.drawing:
            return
        point = self.source_point(event.position())
        if point is None:
            self._abort()
            return
        self.drawing = False
        if np.linalg.norm(np.asarray(point)-self.guide[-1]) > .05:
            self.guide.append(point)
        q = np.asarray(self.guide)
        if len(q) > 256:
            q = q[np.rint(np.linspace(0, len(q)-1, 256)).astype(int)]
        self.guide = q.tolist()
        self.finished.emit(q)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        if self.width()*self.devicePixelRatioF() < self.w:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(self.rect(), self.pixmap)
        if self.overlays:
            sx, sy = self.width()/self.w, self.height()/self.h
            # A translucent red overlay is a guard indication, not a selectable mask.
            if self.guard_pixmap is not None:
                p.drawPixmap(self.rect(), self.guard_pixmap)
            for points, color in ((self.guide, '#42bfee'), (self.proposal, '#ffd36e')):
                p.setPen(QPen(QColor(color), 1.5))
                for a, b in zip(points[:-1], points[1:]):
                    p.drawLine(QPointF((a[0]+.5)*sx-.5, (a[1]+.5)*sy-.5),
                               QPointF((b[0]+.5)*sx-.5, (b[1]+.5)*sy-.5))
        p.end()


class GuidedHairDialog(QDialog):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setObjectName('guidedHairDialog')
        self.setWindowTitle('Silverlay · 沿线预览（实验）')
        self.setModal(True)
        self.session = session
        self.confirmed = False
        self._reviewed = False
        self._guide = None
        self._after = None
        area = (parent or self).screen().availableGeometry()
        self.resize(min(1040, area.width()-24), min(820, area.height()-48))
        root = QVBoxLayout(self)
        if self.height() < 600:
            root.setContentsMargins(12, 9, 12, 9)
            root.setSpacing(6)
        else:
            title = QLabel('先描一小段，再检查，最后只确认这一笔')
            title.setStyleSheet('font-size:18px;font-weight:600;')
            root.addWidget(title)
        note = QLabel('蓝线为手绘路径，黄线为修补建议，红色为保护区。在变形前的原图坐标上预览。\n确认前请检查雀斑和浅色边缘，取消不会改图。')
        note.setWordWrap(True)
        root.addWidget(note)
        controls = QHBoxLayout()
        controls.addWidget(QLabel('缩放'))
        self.zoom = QComboBox()
        self.zoom.setObjectName('guidedZoom')
        self.zoom.addItems(['适合窗口', '100% · 像素检查', '200% · 细描'])
        controls.addWidget(self.zoom)
        controls.addWidget(QLabel('笔刷半径 · 原图像素'))
        self.radius = QDoubleSpinBox()
        self.radius.setObjectName('guidedRadius')
        self.radius.setDecimals(1)
        self.radius.setRange(1, 15)
        self.radius.setSingleStep(.2)
        self.radius.setValue(2.6)
        controls.addWidget(self.radius)
        controls.addStretch()
        self.redraw_button = QPushButton('重画这一笔')
        self.redraw_button.setObjectName('guidedRedraw')
        controls.addWidget(self.redraw_button)
        root.addLayout(controls)
        self.scroll = QScrollArea()
        self.scroll.setObjectName('guidedScroll')
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view = GuideView(session.before, session.alpha, session.guard)
        self._before_pixmap = self.view.pixmap
        self._after_pixmap = None
        self.scroll.setWidget(self.view)
        self._centre_timer = QTimer(self)
        self._centre_timer.setSingleShot(True)
        self._centre_timer.timeout.connect(self._centre_detail)
        root.addWidget(self.scroll, 1)
        self.status = QLabel('在照片上按住左键，沿一小段细发描线。可放大后用滚动条移动。')
        self.status.setObjectName('guidedStatus')
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        row = QHBoxLayout()
        self.original_button = QPushButton('查看修补前与线条')
        self.original_button.setObjectName('guidedOriginal')
        self.after_button = QPushButton('查看修补后')
        self.after_button.setObjectName('guidedAfter')
        self.after_button.setEnabled(False)
        self.preview_button = QPushButton('生成并查看修补预览')
        self.preview_button.setObjectName('guidedPreview')
        self.confirm_button = _ClickOnlyButton('确认写入这一笔')
        self.confirm_button.setObjectName('guidedConfirm')
        self.cancel_button = QPushButton('取消 · 不修改')
        self.cancel_button.setObjectName('guidedCancel')
        self.setStyleSheet("""
            QPushButton#guidedPreview:enabled {background:#333D60; color:#DDE3FF;}
            QPushButton#guidedPreview:hover:enabled {background:#43507A;}
            QPushButton#guidedConfirm:enabled {background:#9BAEFF; color:#13192C;}
            QPushButton#guidedConfirm:hover:enabled {background:#B2C0FF;}
        """)
        for b in (self.original_button, self.after_button, self.preview_button, self.confirm_button, self.cancel_button, self.redraw_button):
            b.setAutoDefault(False)
            b.setDefault(False)
        for b in (self.original_button, self.after_button, self.preview_button, self.confirm_button, self.cancel_button):
            row.addWidget(b)
        root.addLayout(row)
        self.view.started.connect(self._new_stroke)
        self.view.finished.connect(self._drawn)
        self.view.invalid.connect(self._invalid)
        self.radius.valueChanged.connect(self._radius_changed)
        self.zoom.currentIndexChanged.connect(self._zoom_changed)
        self.redraw_button.clicked.connect(self.clear)
        self.preview_button.clicked.connect(self.preview)
        self.original_button.clicked.connect(self.show_original)
        self.after_button.clicked.connect(self.show_after)
        self.confirm_button.clicked.connect(self.confirm)
        self.cancel_button.clicked.connect(self.reject)
        self.clear()

    def _invalidate(self):
        self.confirmed = False
        self._reviewed = False
        self._after = None
        self._after_pixmap = None
        self.after_button.setEnabled(False)
        self.session.clear()
        self.confirm_button.setEnabled(False)

    def _new_stroke(self):
        self._invalidate()
        self._guide = None
        self.preview_button.setEnabled(False)
        self.view.overlays = True
        self.view.pixmap = self._before_pixmap
        self.view.update()
        self.status.setText('正在描线，尚未修改。松开后可生成预览。')

    def _drawn(self, guide):
        self._guide = guide.copy()
        valid = len(guide) >= 2
        self.preview_button.setEnabled(valid)
        self.status.setText('粗描已记录。点“生成并查看修补预览”；没有任何修改已写入。' if valid else '笔迹太短，请描一小段而不是单击。')

    def _invalid(self, reason):
        self._invalidate()
        self._guide = None
        self.preview_button.setEnabled(False)
        self.status.setText(reason)

    def clear(self):
        self._new_stroke()
        self.view.drawing = False
        self.view.guide = []
        self.view.proposal = []
        self.status.setText('在照片上描一小段细发；这里只预览，不自动写入。')
        self.view.update()

    def _radius_changed(self, value):
        self._invalidate()
        self.view.proposal = []
        self.show_original()
        self.status.setText('笔宽已变，旧预览失效。请重新生成并检查。')

    def preview(self):
        self._invalidate()
        if self._guide is None or len(self._guide) < 2:
            self.status.setText('请先描一小段细发。')
            return
        try:
            result = self.session.preview(self._guide.copy(), float(self.radius.value()))
            after = np.asarray(result)
            if after.shape != self.session.before.shape or not np.isfinite(after).all() or self.session.stroke is None:
                raise ValueError('预览无效，未应用。')
            self._after = after
            h, w = after.shape[:2]
            self.view.proposal = (np.asarray(self.session.stroke['points'])*[w-1, h-1]).tolist()
            self.view.overlays = False
            self.view.set_image(self._after)
            self._after_pixmap = self.view.pixmap
            self.after_button.setEnabled(True)
            self.view.repaint()
            self._reviewed = True
            self.confirm_button.setEnabled(True)
            self.status.setText('当前显示实际修补预览（未写入）。请切回修补前比较眉眼、雀斑和纹理；满意才确认这一笔。')
        except Exception as exc:
            self._invalidate()
            self.view.proposal = []
            self.show_original()
            self.status.setText(f'未得到可确认的预览：{exc} 请重画或取消，不会退回自动涂抹。')

    def show_original(self):
        self.view.overlays = True
        self.view.pixmap = self._before_pixmap
        self.view.update()
        self.status.setText('当前显示修补前与线条。黄线只是建议，红色是保护区。可点“查看修补后”对照，确认前请检查雀斑和纹理。')

    def show_after(self):
        if self._reviewed and self._after_pixmap is not None:
            self.view.overlays = False
            self.view.pixmap = self._after_pixmap
            self.view.repaint()
            self.status.setText('当前显示实际修补后预览（未写入）。满意才确认这一笔；取消不会改图。')

    def confirm(self):
        if not self._reviewed or self._after is None or self.session.stroke is None or not self.confirm_button.isEnabled():
            self.status.setText('请先生成并检查当前这一笔的修补预览。')
            return
        self.confirmed = True
        super().done(QDialog.DialogCode.Accepted)

    def accept(self):
        # An inherited QDialog default action cannot authorize a stroke.
        return

    def done(self, result):
        if result == QDialog.DialogCode.Accepted:
            return
        self._invalidate()
        super().done(result)

    def reject(self):
        self._invalidate()
        super().reject()

    def closeEvent(self, event):
        if not self.confirmed:
            self._invalidate()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.ignore()
            return
        super().keyPressEvent(event)

    def _zoom_changed(self, index=None):
        self._centre_timer.stop()
        if self.view.drawing:
            self.clear()
        viewport = self.scroll.viewport()
        dpr = self.view.devicePixelRatioF()
        if self.zoom.currentIndex() == 0:
            size = self.scroll.maximumViewportSize()
            scale = min(1., max(1, size.width()-4)/self.view.w, max(1, size.height()-4)/self.view.h)
            self.view.set_scale(scale)
            return
        # Zoom around the current stroke, or the viewport centre before drawing.
        # A 100% inspection maps a source pixel to one device pixel.
        if self.view.guide:
            x, y = self.view.guide[len(self.view.guide)//2]
            u, v = (x+.5)/self.view.w, (y+.5)/self.view.h
        else:
            point = self.view.mapFrom(viewport, viewport.rect().center())
            u, v = (point.x()+.5)/self.view.width(), (point.y()+.5)/self.view.height()
        scale = (1., 2.)[self.zoom.currentIndex()-1]/dpr
        self._anchor = u, v
        self.view.set_scale(scale)
        self._centre_detail()
        # A scrollbar newly appearing on one axis also resizes the other.
        self._centre_timer.start(0)

    def _centre_detail(self):
        if self.view.drawing:
            return
        u, v = self._anchor
        centre = self.scroll.viewport().rect().center()
        self.scroll.horizontalScrollBar().setValue(round(u*self.view.width()-.5)-centre.x())
        self.scroll.verticalScrollBar().setValue(round(v*self.view.height()-.5)-centre.y())

    def showEvent(self, event):
        super().showEvent(event)
        self._zoom_changed()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.DevicePixelRatioChange and hasattr(self, 'view'):
            self._zoom_changed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'view') and self.zoom.currentIndex() == 0:
            self._zoom_changed()
