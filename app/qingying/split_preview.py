"""Hold or drag to compare two read-only frames in a common photo viewport."""
from __future__ import annotations
from PySide6.QtCore import QPointF,QRect,QRectF,Qt
from PySide6.QtGui import QColor,QPainter,QPen
from PySide6.QtWidgets import QSizePolicy,QWidget

CENTER=Qt.AlignmentFlag.AlignCenter


def draw_split(painter,x,area,focused=False):
    """Keep the centre clear when inspecting eyes or texture at high zoom."""
    painter.save()
    painter.setPen(QPen(QColor("#F4F2EE"),1.5))
    painter.drawLine(QPointF(x,area.top()),QPointF(x,area.bottom()))
    y=max(area.center().y(),area.bottom()-32)
    painter.setBrush(QColor("#34416B" if focused else "#141416"))
    painter.drawEllipse(QPointF(x,y),13,13)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(QRectF(x-13,y-13,26,26),CENTER,"↔")
    painter.restore()


class SplitPreview(QWidget):
    """Drag to compare two renders of the same current edit at the same zoom."""
    def __init__(self):
        super().__init__()
        self.before = self.after = None
        self.fraction = .5
        self.split = True
        self.hold = False
        self.rect_image = QRect()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleDescription("按 [ ] 移动分割线，双击居中。按住反斜杠查看左侧照片。")
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.setMinimumSize(220,180)

    def set_pair(self,before,after=None):
        self.before,self.after = before,after
        self.hold = False
        self.setCursor(Qt.CursorShape.SplitHCursor if self.can_drag else Qt.CursorShape.ArrowCursor)
        self.update()

    @property
    def can_drag(self):
        return self.split and self.after is not None and self.before is not None

    def set_split(self,enabled):
        self.split = enabled
        self.setCursor(Qt.CursorShape.SplitHCursor if self.can_drag else Qt.CursorShape.ArrowCursor)
        self.update()

    def show_before(self,enabled):
        self.hold = enabled
        self.update()

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor("#101114"))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        image = self.before if self.hold or self.after is None else self.after
        if image is None:
            p.setPen(QColor("#9497a3"))
            p.drawText(self.rect(),CENTER,self.toolTip())
            p.end()
            return
        area = QRect(0,0,1,1)
        area.setSize(image.size().scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio))
        area.moveCenter(self.rect().center())
        self.rect_image = area
        p.drawImage(area,image)
        if self.can_drag and not self.hold:
            x = area.left()+round(area.width()*self.fraction)
            p.save()
            p.setClipRect(QRect(area.left(),area.top(),x-area.left(),area.height()))
            p.fillRect(area,QColor("#101114"))
            p.drawImage(area,self.before)
            p.restore()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            draw_split(p,x,area,self.hasFocus())
        p.end()

    def mousePressEvent(self,event):
        if self.can_drag and event.button()==Qt.MouseButton.LeftButton:
            self._move(event)

    def mouseMoveEvent(self,event):
        if self.can_drag and event.buttons() & Qt.MouseButton.LeftButton:
            self._move(event)

    def _move(self,event):
        self._set_fraction((event.position().x()-self.rect_image.left()) / max(1,self.rect_image.width()))

    def _set_fraction(self,fraction):
        margin=min(.25,16/max(1,self.rect_image.width()))
        self.fraction=max(margin,min(1-margin,fraction))
        self.update()

    def mouseDoubleClickEvent(self,event):
        if self.can_drag and event.button()==Qt.MouseButton.LeftButton:
            self._set_fraction(.5)
        else:
            super().mouseDoubleClickEvent(event)

    def keyPressEvent(self,event):
        key=event.key()
        if event.modifiers()==Qt.KeyboardModifier.NoModifier:
            if self.can_drag and key in (Qt.Key.Key_BracketLeft,Qt.Key.Key_BracketRight):
                self._set_fraction(self.fraction+(-.05 if key==Qt.Key.Key_BracketLeft else .05))
                return
            if key==Qt.Key.Key_Backslash and self.before is not None:
                self.show_before(True)
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self,event):
        if event.key()==Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self.show_before(False)
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self,event):
        self.show_before(False)
        super().focusOutEvent(event)
