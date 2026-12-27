"""Editable source-space gradient pins, including a transformed canvas."""
from __future__ import annotations

from PySide6.QtCore import Qt,QPointF,QRectF
from PySide6.QtGui import QColor,QPen,QPainterPath,QTransform


class GradientHandles:
    gradient=None
    _handle=None
    _pending_gradient=None

    def _pins(self):
        value=self._pending_gradient or self.gradient
        if value and self.tool==value[0] and not self.original and not self.compare:
            kind,a,b=value
            return kind,a,b
        return None

    def _guide_point(self,q):
        uv=self.from_source(q)
        if uv is None:
            return None
        rect=self.image_rect()
        return QPointF(rect.x()+uv[0]*rect.width(),rect.y()+uv[1]*rect.height())

    def _gradient_controls(self):
        pins=self._pins()
        if not pins:
            return {}
        kind,a,b=pins
        center=[(a[0]+b[0])*.5,(a[1]+b[1])*.5]
        if kind=="radial":
            return {"move":self._guide_point(a),"end":self._guide_point(b)}
        return {"start":self._guide_point(a),"end":self._guide_point(b),"move":self._guide_point(center)}

    def _begin_handle(self,position):
        for role,pt in self._gradient_controls().items():
            if pt is not None and (position-pt).manhattanLength()<13:
                self._handle=(role,self.point_normalized(position,True),self.gradient)
                return True
        return False

    def _move_handle(self,position):
        role,origin,(kind,a,b)=self._handle
        pos=self.point_normalized(position,True)
        if role=="move":
            delta=[max(-min(a[i],b[i]),min(1.-max(a[i],b[i]),pos[i]-origin[i])) for i in (0,1)]
            a=[max(0.,min(1.,v+d)) for v,d in zip(a,delta)]
            b=[max(0.,min(1.,v+d)) for v,d in zip(b,delta)]
        elif role=="start":
            a=pos
        else:
            b=pos
        self._pending_gradient=(kind,a,b)
        self.update()

    def _end_handle(self,position):
        self._move_handle(position)
        kind,a,b=self._pending_gradient
        saved=self._handle[2]
        self._handle=None
        self._pending_gradient=None
        if a!=b and (kind,a,b)!=saved:
            self.stroke_finished.emit(dict(mode=kind,points=[a,b]))
        self.update()

    def _draw_handles(self,p,rect):
        pins=self._pins()
        if not pins or self.display_points:
            return
        kind,a,b=pins
        controls=self._gradient_controls()
        start=self._guide_point(a)
        end=controls["end"]
        p.save()
        p.setClipRect(rect)
        p.setBrush(Qt.BrushStyle.NoBrush)
        marks=QPainterPath()
        if start is not None and end is not None:
            marks.moveTo(start)
            marks.lineTo(end)
            if kind=="radial":
                x=self._guide_point([b[0],a[1]])
                y=self._guide_point([a[0],b[1]])
                if x is not None and y is not None:
                    u,v=x-start,y-start
                    basis=QTransform(u.x(),u.y(),v.x(),v.y(),start.x(),start.y())
                    circle=QPainterPath()
                    circle.addEllipse(QRectF(-1.,-1.,2.,2.))
                    marks.addPath(basis.map(circle))
            else:
                direction=end-start
                normal=QPointF(-direction.y(),direction.x())
                for origin in (start,end):
                    marks.moveTo(origin-normal*1.8)
                    marks.lineTo(origin+normal*1.8)
        for color,width in ((QColor(20,20,24,175),2.7),(QColor(255,255,255,207),1.1)):
            p.setPen(QPen(color,width))
            p.drawPath(marks)
        for name,pt in controls.items():
            if pt is None:
                continue
            p.setBrush(QColor("#A4B8FF" if name=="move" else "#F5F5FA"))
            p.setPen(QPen(QColor("#121521"),1.4))
            if name=="move":
                p.drawRoundedRect(QRectF(pt.x()-5.,pt.y()-5.,10.,10.),2.,2.)
            else:
                p.drawEllipse(pt,5.,5.)
                if name=="start":
                    p.setBrush(QColor("#1A1B20"))
                    p.drawEllipse(pt,2.,2.)
        p.restore()
