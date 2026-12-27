"""Hold or drag to compare two read-only frames in a common photo viewport."""
from __future__ import annotations
from PySide6.QtCore import QRect,Qt
from PySide6.QtGui import QColor,QPainter,QPen
from PySide6.QtWidgets import QSizePolicy,QWidget

CENTER=Qt.AlignmentFlag.AlignCenter


class SplitPreview(QWidget):
    """Drag to compare two renders of the same current edit at the same zoom."""
    def __init__(self):
        super().__init__()
        self.before = self.after = None
        self.fraction = .5
        self.split = True
        self.hold = False
        self.rect_image = QRect()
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
            p.drawImage(area,self.before)
            p.restore()
            y = area.center().y()
            p.setPen(QPen(QColor(255,255,255,210),1))
            p.drawLine(x,area.top(),x,area.bottom())
            p.setBrush(QColor("#24262a"))
            p.drawEllipse(x-11,y-11,22,22)
            p.drawText(QRect(x-11,y-11,22,22),CENTER,"↔")
        p.end()

    def mousePressEvent(self,event):
        if self.can_drag and event.button()==Qt.MouseButton.LeftButton:
            self._move(event)

    def mouseMoveEvent(self,event):
        if self.can_drag and event.buttons() & Qt.MouseButton.LeftButton:
            self._move(event)

    def _move(self,event):
        self.fraction = max(.015,min(.985,(event.position().x()-self.rect_image.left()) /
                                       max(1,self.rect_image.width())))
        self.update()
