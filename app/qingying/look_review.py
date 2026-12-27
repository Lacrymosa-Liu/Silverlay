"""Side by side on the same person, measured from the same session baseline.

The six small previews appear immediately. The two visible frames are then
refined on the regular edit-size proxy with a private bounded preview cache.
Nothing here changes a recipe until one of the Apply buttons is pressed.
"""
from __future__ import annotations

from copy import deepcopy
from threading import Event

from PySide6.QtCore import Qt,QRectF,QPointF,Slot
from PySide6.QtGui import QPainter,QColor,QPainterPath
from PySide6.QtWidgets import QDialog,QVBoxLayout,QStackedWidget,QGridLayout,QWidget,QButtonGroup

from . import display_color,engine
from .canvas import rgb_image
from .control_widgets import PresetButton
from .dialogs import choice
from .direction_ui import _cropped,_example,NAMES
from .preview_cache import PreviewCache
from .shell import box,label,button


class LinkedFaces(QWidget):
    """One normalized zoom and pan transform shared by both source crops."""
    def __init__(self,parent):
        super().__init__(parent)
        self.center=QPointF(.5,.5)
        self.factor=1.
        self.drag=None
        self.frames=None,None
        self.setAccessibleName("双图同步查看")
        self.setToolTip("滚轮缩放，两张图同步移动。双击恢复完整取景。")
        self.setMouseTracking(True)
        self.setMinimumHeight(160)

    def side(self):
        return max(1.,min((self.width()-10.)*.5,self.height()-2.))

    def set_zoom(self,value):
        self.factor=min(max(value,1.),4.)
        self.limit()
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.factor>1 else Qt.CursorShape.ArrowCursor)
        self.update()

    def limit(self):
        d=.5/self.factor
        self.center=QPointF(*[min(1.-d,max(v,d)) for v in (self.center.x(),self.center.y())])

    def wheelEvent(self,event):
        dv=event.angleDelta().y()/120 or event.pixelDelta().y()/80
        self.set_zoom(self.factor*1.22**max(-4,min(4,dv)))
        event.accept()

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.factor>1:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.drag=event.position(),QPointF(self.center)

    def mouseDoubleClickEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            self.drag=None
            self.set_zoom(1.)

    def mouseMoveEvent(self,event):
        if self.drag is None or not event.buttons()&Qt.MouseButton.LeftButton:
            return
        start,center=self.drag
        self.center=center-(event.position()-start)/(self.side()*self.factor)
        self.limit()
        self.update()

    def mouseReleaseEvent(self,event):
        self.drag=None
        self.set_zoom(self.factor)

    def paintEvent(self,_):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        size=self.side()
        for i,photo in enumerate(self.frames):
            image=QRectF(0.,0.,size,size)
            image.moveCenter(QPointF((self.width()+10.)*(i*.5+.25)-5.,self.height()*.5))
            if photo is None:
                p.fillRect(image,QColor("#15161A"))
                p.setPen(QColor("#adb6cc"))
                p.drawText(image,Qt.AlignmentFlag.AlignCenter,"准备清晰预览…")
                continue
            crop=QRectF(0,0,photo.width()/self.factor,photo.height()/self.factor)
            crop.moveCenter(QPointF(self.center.x()*photo.width(),self.center.y()*photo.height()))
            path=QPainterPath()
            path.addRoundedRect(image,4,4)
            p.save()
            p.setClipPath(path)
            p.fillRect(image,QColor("#121318"))
            p.drawImage(image,photo,crop)
            p.restore()
        p.end()


class LookReview(QDialog):
    def __init__(self,owner):
        super().__init__(owner)
        self._cancel=Event()
        self._job=None
        self._needed=()
        self._shown=[None,None]
        self._owner=owner
        self.master=owner.preview
        self.profile=owner.display_profile
        self.baseline=deepcopy(owner._dir_baseline)
        self.faces=deepcopy(owner.faces)
        self.requests=[deepcopy(o) for _,o in owner._dir_requests]
        self.cache=PreviewCache(max_bytes=48*1024**2,extra_bytes=84*1024**2)
        face=self.baseline[1]["face"]
        bare=owner.original_cache.get(id(self.master))
        if bare is None:
            bare=rgb_image(engine.linear_to_srgb(self.master.rgb),self.master.alpha)
        self.sharp={-1:display_color.preview_image(_cropped(bare,face),self.profile)}
        self.proxies={i:c.thumbnail for i,c in enumerate(owner.tiles)}
        self.failed={}
        self.setWindowTitle("Silverlay  ·  "+NAMES[owner.direction_tab])
        col=QVBoxLayout(self)
        col.setSpacing(10)
        col.setContentsMargins(16,14,16,14)
        head,row=box("directionHeader",gap=8)
        row.addWidget(label(NAMES[owner.direction_tab],"modeTitle"))
        row.addSpacing(12)
        self.mode_group=QButtonGroup(self)
        self.modes=[]
        for i,t in enumerate(("六款预览","双图对比")):
            b=button(t,lambda i=i:self.mode(i),None,"directionTab",check=True)
            b.setFixedSize(90,30)
            self.mode_group.addButton(b)
            row.addWidget(b)
            self.modes.append(b)
        self.modes[0].setChecked(True)
        row.addStretch()
        self.press_original=button("按住看原片",None,"compare","normal")
        self.press_original.pressed.connect(lambda:self.original(True))
        self.press_original.released.connect(lambda:self.original(False))
        row.addWidget(self.press_original)
        row.addWidget(button("取消",self.reject))
        col.addWidget(head)
        self.stack=QStackedWidget()
        col.addWidget(self.stack,1)
        choices=QWidget()
        grid=QGridLayout(choices)
        grid.setContentsMargins(0,0,0,0)
        grid.setSpacing(6)
        self.stack.addWidget(choices)
        available=self.screen().availableGeometry()
        n=max(126,min(338,(available.height()-214)//2,(available.width()-96)//3))
        selected=0
        self.grid=[]
        for i,src in enumerate(owner.tiles):
            c=PresetButton(src.text(),src.toolTip(),src.identity)
            if src.isChecked() or src.preview_only:
                selected=i
            c.preview_only=src.preview_only
            c.setChecked(src.isChecked())
            c.set_image(src.thumbnail)
            c.setFixedSize(n,n+22)
            c.clicked.connect(lambda checked=False,i=i:self.done(10+i))
            grid.addWidget(c,i//3,i%3)
            self.grid.append(c)
        view,content=box("twoPhotos",True,gap=8)
        self.stack.addWidget(view)
        tools,buttons=box("panelbar",gap=8)
        content.addWidget(tools)
        self.sides=[]
        self.use=[]
        values=[(-1,"原片")]+[(i,b.text()) for i,b in enumerate(self.grid)]
        for i,initial in enumerate((-1,selected)):
            selector=choice(values)
            selector.setAccessibleName(("左图","右图")[i])
            selector.setCurrentIndex(selector.findData(initial))
            selector.currentIndexChanged.connect(self.refresh)
            buttons.addWidget(selector,1)
            self.sides.append(selector)
            b=button("应用左图" if i==0 else "应用右图",lambda i=i:self.choose(i),style="normal")
            self.use.append(b)
            buttons.addWidget(b)
            if i==0:
                buttons.addSpacing(12)
        self.canvas=LinkedFaces(self)
        content.addWidget(self.canvas,1)
        self.footer,bar=box("panelbar",gap=8)
        self.feedback=label("统一取景，点击任一款应用。","hint")
        bar.addWidget(self.feedback,1)
        self.zoom_panel,z=box("panelbar",gap=2)
        for scale,t in [(1.,"适合"),(1.75,"1.75×"),(2.5,"2.5×")]:
            z.addWidget(button(t,lambda scale=scale:self.canvas.set_zoom(scale)))
        bar.addWidget(self.zoom_panel)
        self.zoom_panel.hide()
        col.addWidget(self.footer)
        self.finished.connect(lambda *_:self._cancel.set())
        # Prevent Enter on a combo box from selecting the first grid tile.
        from PySide6.QtWidgets import QPushButton
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)

    def mode(self,index):
        self.stack.setCurrentIndex(index)
        self.zoom_panel.setVisible(index==1)
        self.press_original.setVisible(index==0)
        if index:
            self.refresh()
        else:
            self._needed=()
            self.feedback.setText("统一取景，点击任一款应用。")

    def original(self,pressed):
        for i,tile in enumerate(self.grid):
            tile.set_image(self.sharp[-1] if pressed else self.sharp.get(i,self.proxies[i]))
        self.feedback.setText("原片    ·    松开恢复" if pressed else "统一取景，点击任一款应用。")

    def choose(self,side):
        i=self.sides[side].currentData()
        if i>=0 and self._shown[side]==i and i in self.sharp:
            self.done(10+i)

    def refresh(self,*_):
        if self._cancel.is_set() or self.stack.currentIndex()!=1:
            return
        ids=tuple(w.currentData() for w in self.sides)
        self._needed=ids
        # Never upscale thumbnail proxies after showing a detailed crop.
        # Hold each side's last completed frame, and require an exact match
        # between the visible result and the button before accepting it.
        for j,i in enumerate(ids):
            if i in self.sharp:
                self._shown[j]=i
            self.use[j].setEnabled(i>=0 and self._shown[j]==i and i in self.sharp)
        self.canvas.frames=tuple(self.sharp.get(i) for i in self._shown)
        self.canvas.update()
        missing=[i for i in ids if i not in self.sharp and i not in self.failed]
        if any(i in self.failed for i in ids):
            self.feedback.setText("清晰预览失败，请重新选择。当前画面未替换。")
            self.feedback.setToolTip("\n".join(self.failed.get(i,"") for i in ids))
        elif missing:
            prior=["原片" if i==-1 else self.grid[i].text() if i is not None else "等待首帧"
                   for i in self._shown]
            self.feedback.setText("更新中    ·    左图 "+prior[0]+"    /    右图 "+prior[1])
            self.feedback.setToolTip("保留上一张清晰结果，新画面完成后再应用。")
        else:
            self.feedback.setText("清晰预览   ·   滚轮缩放，按住拖动两张图。")
            self.feedback.setToolTip("")
        if not missing or self._job is not None:
            return
        from .ui import Job
        key=missing[0]
        master,cache,profile=self.master,self.cache,self.profile
        faces,baseline,options=self.faces,self.baseline,self.requests[key]
        stop=self._cancel
        def work():
            if stop.is_set():
                raise engine.RenderCancelled()
            return _example(master,master,cache,baseline,faces,options,profile,stop.is_set)
        job=Job(key,work)
        self._job=job
        job.signals.result.connect(self._arrived)
        self._owner.thumbnail_pool.start(job)

    @Slot(object,object,object)
    def _arrived(self,key,photo,error):
        self._job=None
        if self._cancel.is_set():
            return
        if error:
            self.failed[key]=error[0]
        else:
            self.sharp[key]=photo
            if not self.press_original.isDown():
                self.grid[key].set_image(photo)
        self.refresh()
