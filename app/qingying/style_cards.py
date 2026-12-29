"""Colour-faithful full-frame filter and legacy preset grids for the inspector."""
from __future__ import annotations

from PySide6.QtCore import Qt,QSize,QRectF,QPointF
from PySide6.QtGui import QColor,QPainter,QPainterPath,QPen,QFont
from PySide6.QtWidgets import QListWidget,QStyle,QStyledItemDelegate,QFrame

IMAGE=Qt.ItemDataRole.UserRole+2
MONITOR=IMAGE+1
APPLIED=MONITOR+1
TRIAL=APPLIED+1


class _Cell(QStyledItemDelegate):
    def sizeHint(self,option,index):
        return self.parent().gridSize()

    def paint(self,p,o,index):
        # Never draw the OS selection overlay over a colour preview.
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r=QRectF(o.rect).adjusted(2.5,2.5,-2.5,-2.5)
        checked=bool(index.data(APPLIED))
        trial=bool(index.data(TRIAL))
        focus=bool(o.state&QStyle.StateFlag.State_HasFocus)
        hot=bool(o.state&QStyle.StateFlag.State_MouseOver) or focus
        if checked or hot or trial:
            p.setPen(QPen(QColor("#a8b9ff" if checked or trial else "#8f9bbe"),1.7 if checked or trial or focus else 1.))
            p.setBrush(QColor("#303a57" if checked or trial else "#2b2e36"))
            p.drawRoundedRect(r,4,4)
        photo=r.adjusted(2.,2.,-2.,-23.)
        path=QPainterPath()
        path.addRoundedRect(photo,2,2)
        p.save()
        p.setClipPath(path)
        p.fillRect(photo,QColor("#131417"))
        frame=index.data(IMAGE)
        if frame is not None and not frame.isNull():
            # The image may be wide or include a border. Show all of it.
            scale=min(photo.width()/frame.width(),photo.height()/frame.height())
            fit=QRectF(0,0,frame.width()*scale,frame.height()*scale)
            fit.moveCenter(photo.center())
            p.drawImage(fit,frame)
        else:
            p.setPen(QColor("#a8adbd"))
            p.drawText(photo,Qt.AlignmentFlag.AlignCenter,"···")
        p.restore()
        f=QFont(o.font)
        f.setPixelSize(13 if r.width()>130 else 12)
        f.setWeight(QFont.Weight.DemiBold if checked or trial else QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(QColor("#f4f5ff" if checked or trial else "#d7d9df"))
        title=p.fontMetrics().elidedText(index.data(),Qt.TextElideMode.ElideRight,int(r.width()-6))
        p.drawText(QRectF(r.left(),r.bottom()-22,r.width(),21),Qt.AlignmentFlag.AlignCenter,title)
        if checked:
            pt=QPointF(r.right()-11,r.top()+11)
            p.setPen(QPen(QColor("#161d35"),1))
            p.setBrush(QColor("#b9c6ff"))
            p.drawEllipse(pt,7.,7.)
            p.setPen(QPen(QColor("#202845"),1.6,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
            p.drawLine(pt+QPointF(-3,0),pt+QPointF(-.6,2.3))
            p.drawLine(pt+QPointF(-.6,2.3),pt+QPointF(3.1,-2.1))
        p.restore()


class StyleCards(QListWidget):
    def __init__(self,kind,parent=None):
        super().__init__(parent)
        self.kind=kind
        self.setObjectName("styleCards")
        self.setAccessibleName("胶片即时预览" if kind=="film" else "全图滤镜" if kind=="filter" else "经典美颜")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setViewMode(self.ViewMode.IconMode)
        self.setResizeMode(self.ResizeMode.Adjust)
        self.setMovement(self.Movement.Static)
        self.setMouseTracking(True)
        self.setWordWrap(False)
        self.setUniformItemSizes(True)
        self.setItemDelegate(_Cell(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(self.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if kind=="film" else Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setSpacing(0)
        self.setGridSize(QSize(93,98))
        self.setFixedHeight(296)
        self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)

    def reflow(self):
        # A single active page at a time. Keep the strength controls reachable
        # on smaller Windows laptops without giving up the third column.
        w=max(180,self.viewport().width())
        n=3 if w<400 else 4
        compact=self.window().height()<850
        h=94 if compact else 110
        rows=3 if compact or self.kind=="portrait" else 4
        if self.kind=="film":
            # Taller workspaces have room for a contact sheet with two
            # larger columns. Keep landscape photos free of excessive matte.
            tall=self.window().height()>=1000
            n,rows=(2,3) if tall else (3,2)
            ratio=1.5
            canvas=getattr(self.window(),"canvas",None)
            if canvas is not None and canvas.after is not None and canvas.after.width():
                ratio=canvas.after.height()/canvas.after.width()
            preferred=round((w//n-9)*min(1.5,ratio))+30
            short=self.window().height()<650
            free=self.window().height()-(317 if short else 435)
            h=max(70 if short else 108,min(free//rows,preferred))
        requested=QSize((w-1)//n,h)
        if self.gridSize()!=requested:
            self.setGridSize(requested)
        tall=rows*h+2
        if self.height()!=tall:
            self.setFixedHeight(tall)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.reflow()

    def showEvent(self,event):
        super().showEvent(event)
        self.reflow()

    def keyPressEvent(self,event):
        if event.key() in (Qt.Key.Key_Enter,Qt.Key.Key_Return,Qt.Key.Key_Space):
            item=self.currentItem()
            if item is not None and not item.isHidden():
                self.itemClicked.emit(item)
                event.accept()
                return
        super().keyPressEvent(event)
