"""Crop, mirror and straighten on the actual edited preview."""
from __future__ import annotations

from PySide6.QtCore import QPointF,QRectF,Qt,Signal
from PySide6.QtGui import QColor,QPainter,QPainterPath,QPen
from PySide6.QtWidgets import QDialog,QHBoxLayout,QVBoxLayout,QWidget

from . import framing
from .canvas import rgb_image
from .dialogs import choice,dialog_height
from .shell import button,label,hline,box


class CropCanvas(QWidget):
    changed=Signal(object)
    def __init__(self):
        super().__init__()
        self.image=None
        self.bounds=list(framing.FULL)
        self.ratio=0.
        self.setMinimumSize(480,370)
        self.start=None
        self.mode=None
        self.setMouseTracking(True)

    def rect_image(self):
        if self.image is None:
            return QRectF()
        w,h=self.image.width(),self.image.height()
        factor=min((self.width()-50)/w,(self.height()-50)/h)
        return QRectF((self.width()-w*factor)/2,(self.height()-h*factor)/2,w*factor,h*factor)

    def rect_frame(self):
        x,y,r,b=self.bounds
        f=self.rect_image()
        return QRectF(f.x()+f.width()*x,f.y()+f.height()*y,f.width()*(r-x),f.height()*(b-y))

    def paintEvent(self,e):
        p=QPainter(self)
        p.fillRect(self.rect(),QColor("#101114"))
        if self.image is None:
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        full=self.rect_image()
        p.drawImage(full,self.image)
        r=self.rect_frame()
        path=QPainterPath()
        path.addRect(full)
        path.addRect(r)
        p.fillPath(path,QColor(6,7,8,173))
        p.setPen(QPen(QColor(255,255,255,130),1))
        for n in (1,2):
            x=r.x()+r.width()*n/3
            y=r.y()+r.height()*n/3
            p.drawLine(QPointF(x,r.top()),QPointF(x,r.bottom()))
            p.drawLine(QPointF(r.left(),y),QPointF(r.right(),y))
        p.setPen(QPen(QColor("#ffffff"),1.2))
        p.drawRect(r)
        for x in (r.left(),r.right()):
            for y in (r.top(),r.bottom()):
                p.fillRect(QRectF(x-4,y-4,8,8),QColor("#ffffff"))

    def at(self,pos):
        r=self.rect_frame()
        for i,x in enumerate((r.left(),r.right())):
            for j,y in enumerate((r.top(),r.bottom())):
                if (pos-QPointF(x,y)).manhattanLength()<23:
                    return (i,j)
        return "move" if r.contains(pos) else "draw"

    def normalized(self,p):
        r=self.rect_image()
        return [min(1.,max(0.,(p.x()-r.x())/r.width())),min(1.,max(0.,(p.y()-r.y())/r.height()))]

    def mousePressEvent(self,e):
        if self.image and e.button()==Qt.MouseButton.LeftButton:
            self.mode=self.at(e.position())
            self.start=self.normalized(e.position())
            self.original=self.bounds[:]

    def mouseMoveEvent(self,e):
        if self.image is None:
            return
        if not self.start:
            m=self.at(e.position())
            self.setCursor(Qt.CursorShape.SizeAllCursor if m=="move" else
                           Qt.CursorShape.CrossCursor if m=="draw" else
                           Qt.CursorShape.SizeFDiagCursor if m[0]==m[1] else Qt.CursorShape.SizeBDiagCursor)
            return
        x,y=self.normalized(e.position())
        l,t,r,b=self.original
        if self.mode=="move":
            dx=min(1.-r,max(-l,x-self.start[0]))
            dy=min(1.-b,max(-t,y-self.start[1]))
            rect=[l+dx,t+dy,r+dx,b+dy]
        else:
            if self.mode=="draw":
                ax,ay=self.start
            else:
                i,j=self.mode
                ax,ay=(l if i else r),(t if j else b)
            dx,dy=x-ax,y-ay
            if self.ratio:
                ratio=self.ratio*self.image.height()/self.image.width()
                max_w=1.-ax if dx>=0 else ax
                max_h=1.-ay if dy>=0 else ay
                scale=min(max_w,max_h*ratio,max(abs(dx),abs(dy)*ratio))
                x=ax+(scale if dx>=0 else -scale)
                y=ay+(scale if dy>=0 else -scale)/ratio
            if min(abs(x-ax),abs(y-ay))<.011:
                return
            rect=[min(x,ax),min(y,ay),max(x,ax),max(y,ay)]
        self.bounds=[min(1.,max(0.,v)) for v in rect]
        self.changed.emit(self.bounds)
        self.update()

    def mouseReleaseEvent(self,e):
        self.start=None


class FrameDialog(QDialog):
    def __init__(self,owner,rgb,alpha):
        super().__init__(owner)
        from .ui import Adjustment
        self.setWindowTitle("Silverlay  ·  裁剪与校平")
        available=dialog_height(owner)
        compact=available<565
        self.resize(min(1130,owner.width()-40),available if compact else min(760,owner.height()-50))
        self.source=(rgb,alpha)
        self.size_px=owner.source_size()
        self.frame=framing.validate_frame(owner.portrait.get("frame")) or framing.default_frame()
        row=QHBoxLayout(self)
        row.setContentsMargins(12,12,12,12)
        self.canvas=CropCanvas()
        self.canvas.changed.connect(self.crop_changed)
        row.addWidget(self.canvas,1)
        panel,col=box("panelbar",True,(16,8,16,8) if compact else (16,12,16,14),6 if compact else 10)
        panel.setFixedWidth(246)
        row.addWidget(panel)
        col.addWidget(label("裁剪与校平","sectionTitle"))
        self.out=label("","accent")
        col.addWidget(self.out)
        col.addWidget(hline())
        self.ratio=choice([(0.,"自由比例"),(-1.,"原始比例"),(1.,"1 ∶ 1"),(.8,"4 ∶ 5"),(2/3,"2 ∶ 3"),(.75,"3 ∶ 4"),
                           (9/16,"9 ∶ 16"),(1.5,"3 ∶ 2"),(4/3,"4 ∶ 3"),(16/9,"16 ∶ 9"),(2.39,"2.39 ∶ 1")])
        self.ratio.currentIndexChanged.connect(self.change_ratio)
        col.addWidget(self.ratio)
        controls=QHBoxLayout()
        controls.addWidget(button("左转",lambda:self.turn(False),"reset","normal"))
        controls.addWidget(button("右转",lambda:self.turn(True),"turn","normal"))
        col.addLayout(controls)
        self.flip=button("水平镜像",self.mirror,"flip","normal",check=True)
        self.flip.setChecked(self.frame["mirror"])
        col.addWidget(self.flip)
        self.angle=Adjustment("校平  °",-45,45,.1)
        self.angle.set_value(self.frame["angle"])
        self.angle.changing.connect(self.change_angle)
        col.addWidget(self.angle)
        note=label("拖动角点改变范围，拖动框内移动。校平时自动放大以避免空边。")
        note.setWordWrap(True)
        col.addWidget(note)
        col.addStretch()
        col.addWidget(button("重置构图",self.reset))
        actions=QHBoxLayout() if compact else col
        if compact:
            col.addLayout(actions)
        actions.addWidget(button("应用裁剪",self.accept,style="primary"))
        actions.addWidget(button("取消",self.reject))
        self.redraw()

    def crop_changed(self,bounds):
        self.frame["bounds"]=list(bounds)
        w,h=framing.final_size(*self.size_px,self.frame)
        self.out.setText(f"输出  {w} × {h}  px")

    def redraw(self):
        image,alpha=framing.apply(*self.source,{**self.frame,"bounds":list(framing.FULL)})
        self.canvas.image=rgb_image(image,alpha)
        self.canvas.bounds=self.frame["bounds"][:]
        self.crop_changed(self.canvas.bounds)
        self.canvas.update()

    def turn(self,clockwise):
        self.frame["turns"]=(self.frame["turns"]+(1 if clockwise!=self.frame["mirror"] else -1))%4
        self.frame["bounds"]=framing.rotate_bounds(self.frame["bounds"],clockwise)
        self.ratio.setCurrentIndex(0)
        self.redraw()

    def mirror(self):
        self.frame["mirror"]=self.flip.isChecked()
        self.frame["angle"]=-self.frame["angle"]
        self.angle.set_value(self.frame["angle"])
        l,t,r,b=self.frame["bounds"]
        self.frame["bounds"]=[1.-r,t,1.-l,b]
        self.redraw()

    def change_angle(self,value):
        self.frame["angle"]=value
        self.redraw()

    def change_ratio(self,*_):
        w,h=framing.oriented_size(*self.size_px,self.frame)
        ratio=self.ratio.currentData()
        self.canvas.ratio=w/h if ratio==-1 else ratio
        if self.canvas.ratio:
            self.frame["bounds"]=framing.centered_crop(w,h,self.canvas.ratio)
        self.redraw()

    def reset(self):
        self.frame=framing.default_frame()
        self.angle.set_value(0.)
        self.flip.setChecked(False)
        self.ratio.setCurrentIndex(0)
        self.redraw()
