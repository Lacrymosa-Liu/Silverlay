"""Direct manipulation of lift/mid/high hue and saturation."""
from __future__ import annotations

import math
from PySide6.QtCore import QPointF,QRectF,Qt,Signal
from PySide6.QtGui import QColor,QPainter,QPen,QConicalGradient,QRadialGradient
from PySide6.QtWidgets import QWidget

class ColorWheel(QWidget):
    changing=Signal(float,float)
    committed=Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(154)
        self.setToolTip("拖动选择色相和饱和度，双击回到中性")
        self.hue=self.sat=0.

    def set_value(self,hue,sat):
        self.hue,self.sat=hue,sat
        self.update()

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c=QPointF(self.width()/2,self.height()/2)
        radius=62
        wheel=QConicalGradient(c,0)
        for i in range(13):
            wheel.setColorAt(i/12.,QColor.fromHsv(i*30%360,173,230))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(wheel)
        p.drawEllipse(c,radius,radius)
        gradient=QRadialGradient(c,radius)
        gradient.setColorAt(0,QColor(145,145,145,255))
        gradient.setColorAt(1,QColor(145,145,145,0))
        p.setBrush(gradient)
        p.drawEllipse(c,radius,radius)
        p.setPen(QPen(QColor(39,39,40,110),1))
        for a in range(0,360,90):
            p.drawLine(c,c+QPointF(radius*math.cos(math.radians(a)),radius*math.sin(math.radians(a))))
        a=math.radians(self.hue)
        loc=c+QPointF(radius*self.sat*.01*math.cos(a),-radius*self.sat*.01*math.sin(a))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#24242a"),3))
        p.drawEllipse(loc,6,6)
        p.setPen(QPen(QColor("white"),1.7))
        p.drawEllipse(loc,5.8,5.8)

    def _pick(self,e):
        d=e.position()-QPointF(self.width()/2,self.height()/2)
        s=min(100.,math.hypot(d.x(),d.y())/62*100)
        h=math.degrees(math.atan2(-d.y(),d.x()))%360.
        self.set_value(h,s)
        self.changing.emit(h,s)

    def mousePressEvent(self,e):
        if e.button()==Qt.MouseButton.LeftButton:
            self._pick(e)

    def mouseMoveEvent(self,e):
        if e.buttons()&Qt.MouseButton.LeftButton:
            self._pick(e)

    def mouseReleaseEvent(self,e):
        self.committed.emit()

    def mouseDoubleClickEvent(self,e):
        self.set_value(0.,0.)
        self.changing.emit(0.,0.)
        self.committed.emit()
