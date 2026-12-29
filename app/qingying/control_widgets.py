"""Small desktop controls with fine numeric entry and explicit keyboard focus."""
from __future__ import annotations

from PySide6.QtCore import QEvent,Qt,QRectF,QPointF,QSize
from PySide6.QtGui import QColor,QLinearGradient,QPainter,QPainterPath,QPen,QFont
from PySide6.QtWidgets import QAbstractButton,QSlider,QLabel,QSizePolicy

ACCENT="#A5B6FF"
TRACKS={
    "warm":("#6689D8","#797D87","#E8BA61"),
    "temperature":("#7296EB","#8A8991","#E5BB66"),
    "tint":("#59BE85","#838587","#CC73B8"),
    "skin_tone":("#898BDB","#B39593","#DC9166"),
    "skin_clarity_tone":("#DB91A8","#B79C91","#D9A559"),
    "skin_chroma":("#69676C","#BB8D7C","#E39370"),
    "grade_hue":("#DC6868","#DCC56A","#71B875","#5EC1D2","#6A7DDB","#D474BE","#DC6868"),
    "exposure":("#393B40","#999CA2","#DEDDE0"),
    "blacks":("#27292E","#555860","#92969F"),
    "whites":("#7D8087","#AEB1B7","#ECEFF4"),
    "lip_hue":("#C5657C","#B55D42","#BF793E"),
}


class _PointerDrag:
    """Accumulate unrounded deltas so changing Shift never moves a stationary knob."""
    def __init__(self,slider,event,*,label=False):
        self.slider=slider
        self.x=event.position().x()
        self.level=slider.value()
        self.active=False
        self.steps=1. if label else (slider.maximum()-slider.minimum())/max(1,slider.width()-12)
        if not label:
            self._start()
            if not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._set(slider.minimum()+(self.x-6)*self.steps)

    def _start(self):
        self.active=True
        self.slider.setSliderDown(True)

    def _set(self,level):
        self.level=min(self.slider.maximum(),max(self.slider.minimum(),level))
        self.slider.setSliderPosition(round(self.level))

    def move(self,event):
        x=event.position().x()
        delta=x-self.x
        if not self.active:
            if abs(delta)<2:
                return
            self._start()
        self.x=x
        speed=.2 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.
        self._set(self.level+delta*self.steps*speed)

    def finish(self):
        if self.active:
            self.active=False
            self.slider.setSliderDown(False)


class _DragControl:
    _drag=None

    def _end_drag(self):
        drag,self._drag=self._drag,None
        if drag is not None:
            drag.finish()

    def mouseMoveEvent(self,event):
        if self._drag is not None:
            self._drag.move(event)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self._drag is not None:
            self._drag.move(event)
            self._end_drag()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def event(self,event):
        if self._drag is not None and event.type() in (
            QEvent.Type.UngrabMouse,QEvent.Type.WindowDeactivate,QEvent.Type.Hide,QEvent.Type.EnabledChange
        ):
            self._end_drag()
        return super().event(event)


class ParameterLabel(_DragControl,QLabel):
    """Scrub from the current value, independent of track width or range."""
    def __init__(self,title,slider):
        super().__init__(title)
        self.slider=slider
        self.setBuddy(slider)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip(title+"   ·   左右拖动调节   ·   Shift 微调   ·   双击复位")

    def mousePressEvent(self,event):
        if event.button()!=Qt.MouseButton.LeftButton or not self.slider.isEnabled():
            return super().mousePressEvent(event)
        self.slider.setFocus(Qt.FocusReason.MouseFocusReason)
        self._drag=_PointerDrag(self.slider,event,label=True)
        event.accept()


class ParameterTrack(_DragControl,QSlider):
    """Click-to-position slider. Shift while dragging for 1/5 speed."""
    key=""

    def __init__(self,*args):
        super().__init__(*args)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("点击定位  ·  Shift 拖动微调  ·  双击复位")

    def _normal(self,value):
        return max(0.,min(1.,(value-self.minimum())/max(self.maximum()-self.minimum(),1)))

    def mousePressEvent(self,event):
        if event.button()!=Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self._drag=_PointerDrag(self,event)
        event.accept()

    def enterEvent(self,event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self,event):
        super().leaveEvent(event)
        self.update()

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(.38)
        left,right=6.,self.width()-6.
        y=self.height()*.5
        zero=left+(right-left)*self._normal(0)
        x=left+(right-left)*self._normal(self.value())
        key="grade_hue" if self.key.endswith("_hue") and self.key.startswith("grade_") else self.key
        stops=TRACKS.get(key,TRACKS.get(self.objectName()))
        thick=3.2 if stops else 2.7
        line=QRectF(left-3,y-thick*.5,right-left+6,thick)
        p.setPen(Qt.PenStyle.NoPen)
        if stops:
            ramp=QLinearGradient(left,y,right,y)
            for i,stop in enumerate(stops):
                ramp.setColorAt(i/(len(stops)-1),QColor(stop))
            p.setBrush(ramp)
        else:
            p.setBrush(QColor("#4B4D55" if self.underMouse() else "#44464D"))
        p.drawRoundedRect(line,1.5,1.5)
        if not stops and abs(x-zero)>.5:
            p.setBrush(QColor(ACCENT if self.isSliderDown() or self.underMouse() else "#96A9E0"))
            p.drawRoundedRect(QRectF(min(x,zero),y-thick*.5,abs(x-zero),thick),1.,1.)
        if self.minimum()<0<self.maximum() and abs(x-zero)>8.:
            p.setPen(QPen(QColor("#9C9EA9"),1.1))
            p.drawLine(QPointF(zero,y-3),QPointF(zero,y+3))
        focus=self.hasFocus() or self.isSliderDown()
        r=5.5 if focus or self.underMouse() else 4.8
        if focus:
            p.setPen(QPen(QColor(ACCENT),1.))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(x,y),r+1.8,r+1.8)
        p.setPen(QPen(QColor("#191A20"),1.))
        p.setBrush(QColor("#F3F4FA"))
        p.drawEllipse(QPointF(x,y),r,r)


class PresetButton(QAbstractButton):
    """The image is never tinted on selection. Show borders, captions and a check."""
    def __init__(self,title,description,identity,parent=None):
        super().__init__(parent)
        self.identity=identity
        self.setText(title)
        self.setToolTip(description)
        self.setAccessibleName(title)
        self.setAccessibleDescription(description)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setCheckable(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
        self.thumbnail=None
        self.pending=True
        self.error=None
        self.tile_height=113
        self.preview_only=False

    def sizeHint(self):
        return QSize(86,self.tile_height)

    def minimumSizeHint(self):
        return QSize(68,self.sizeHint().height())

    def set_image(self,img=None,*,error=None,pending=False):
        self.thumbnail=img
        self.pending=pending
        self.error=error
        self.update()

    def enterEvent(self,e):
        super().enterEvent(e)
        self.update()

    def leaveEvent(self,e):
        super().leaveEvent(e)
        self.update()

    def keyPressEvent(self,e):
        if e.key() in (Qt.Key.Key_Return,Qt.Key.Key_Enter):
            self.click()
            return
        super().keyPressEvent(e)

    def paintEvent(self,e):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        on=self.isChecked()
        hot=(self.underMouse() or self.hasFocus()) and self.isEnabled()
        proposed=self.preview_only and not on
        rect=QRectF(1.5,1.5,self.width()-3,self.height()-3)
        if not self.isEnabled():
            p.setOpacity(.46)
        if on or hot or proposed:
            p.setPen(QPen(QColor(ACCENT if on or proposed else "#8796B6"),
                          1.8 if on or self.hasFocus() else 1.2))
            p.setBrush(QColor("#323C5E" if on else "#292D35" if hot else "#1c1d20"))
            p.drawRoundedRect(rect,4,4)
        inline=self.height()<64
        image=rect.adjusted(2,2,-2,-23)
        if inline:
            image=rect.adjusted(2,2,-38,-2)
        p.save()
        path=QPainterPath()
        path.addRoundedRect(image,2,2)
        p.setClipPath(path)
        if self.thumbnail is not None and not self.thumbnail.isNull():
            pix=self.thumbnail
            # The source includes a safety margin around the face. A short
            # laptop tile should still show the eyes and jaw together.
            sx,sy=image.width()/pix.width(),image.height()/pix.height()
            factor=min(max(sx,sy),1.22*min(sx,sy))
            dest=QRectF(0,0,pix.width()*factor,pix.height()*factor)
            dest.moveCenter(image.center())
            p.fillRect(image,QColor("#15161a"))
            p.drawImage(dest,pix)
        else:
            p.fillRect(image,QColor("#15161A"))
            p.setPen(QColor("#9EA5B8"))
            p.drawText(image,Qt.AlignmentFlag.AlignCenter,"不可用" if self.error else "···" if self.pending else "—")
        p.restore()
        if self.pending and self.thumbnail is not None:
            p.setPen(QPen(QColor("#C6D3FF"),2.,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(rect.left()+6,rect.bottom()-2),QPointF(rect.left()+18,rect.bottom()-2))
        font=QFont(self.font())
        font.setPixelSize(13 if self.width()>130 else 12)
        font.setWeight(QFont.Weight.DemiBold if on else QFont.Weight.Normal)
        p.setFont(font)
        p.setPen(QColor("#F3F5FF" if on else "#D4D8E2"))
        caption=self.text()
        bounds=QRectF(1,self.height()-24,self.width()-2,21)
        if inline:
            if len(caption)>2:
                caption=caption[:2]+"\n"+caption[2:]
            bounds=QRectF(image.right(),1,37,self.height()-2)
        p.drawText(bounds,Qt.AlignmentFlag.AlignCenter,caption)
        if on:
            corner=QPointF(image.left()+6. if inline else rect.right()-10.,rect.top()+10.)
            p.setPen(QPen(QColor("#162038"),1.))
            p.setBrush(QColor("#B8C5FF"))
            p.drawEllipse(corner,7.,7.)
            p.setPen(QPen(QColor("#222A43"),1.6,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
            p.drawLine(corner+QPointF(-3.,0.),corner+QPointF(-.6,2.3))
            p.drawLine(corner+QPointF(-.6,2.3),corner+QPointF(3.1,-2.1))
