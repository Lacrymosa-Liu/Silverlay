"""Filmstrip and contact sheet. A single set of paths backs both Qt views."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import traceback

from PySide6.QtCore import (QAbstractListModel,QEvent,QItemSelection,QItemSelectionModel,QObject,QPointF,QRect,
                            QRectF,QRunnable,QSize,Qt,QThreadPool,QTimer,Signal)
from PySide6.QtGui import QColor,QFont,QImage,QKeySequence,QPainter,QPainterPath,QPen,QPixmap,QPolygonF
from PySide6.QtWidgets import (QAbstractItemView,QListWidget,QListWidgetItem,QStyledItemDelegate,
                               QStyle,QWidget)

from . import theme
from .catalog import SWATCHES,check_source
from .canvas import rgb_image

ROLE = Qt.ItemDataRole.UserRole
CENTER = Qt.AlignmentFlag.AlignCenter
ASPECT = Qt.AspectRatioMode.KeepAspectRatio


def font_for(widget,pixels,bold=False):
    font = QFont(widget.font())
    font.setPixelSize(pixels)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return font


def pil_qimage(raster):
    if raster.mode not in ("RGB","RGBA"):
        raster = raster.convert("RGBA")
    fmt = QImage.Format.Format_RGB888 if raster.mode=="RGB" else QImage.Format.Format_RGBA8888
    return QImage(raster.tobytes(),raster.width,raster.height,raster.width*len(raster.getbands()),fmt).copy()


class Signals(QObject):
    ready=Signal(object,object,object)


class Decode(QRunnable):
    def __init__(self,key,pair,digest,edge):
        super().__init__()
        self.signals=Signals()
        self.key,self.pair,self.digest,self.edge=key,pair,digest,edge
        self.profile=None

    def run(self):
        from . import engine
        path=self.key[0]
        try:
            if self.pair:
                doc=engine.load_proxy(path,max_edge=self.edge)
                check_source(doc,self.digest)
                rgb,a=engine.render_with_alpha(doc,self.pair[0],portrait_state=self.pair[1])
                result=rgb_image(rgb,a)
            else:
                result=pil_qimage(engine.load_thumbnail(path,max_edge=self.edge))
            if self.profile is not None and self.profile.active:
                from .display_color import preview_image
                result=preview_image(result,self.profile)
        except Exception as exc:
            self.signals.ready.emit(self.key,None,str(exc) or type(exc).__name__)
        else:
            self.signals.ready.emit(self.key,result,"")


class Thumbnails(QObject):
    """Run only one background decode. Promote photos as they enter the viewport."""
    changed=Signal(str)
    def __init__(self,owner,*,pool=None):
        super().__init__(owner)
        self.owner=owner
        self.pool=pool
        if self.pool is None:
            self.pool=QThreadPool(self)
            self.pool.setMaxThreadCount(1)
        self.pending=OrderedDict()
        self.cache=OrderedDict()
        self.size_bytes=0
        self.errors={}
        self.revisions={}
        self.active=None
        self.stopped=False
        self.epoch=0
        self.kick=QTimer(self)
        self.kick.setSingleShot(True)
        self.kick.timeout.connect(self._start)

    def key(self,path,large=False):
        return (path,self.epoch,self.revisions.get(path,0),large)

    def get(self,path,large=False):
        key=self.key(path,large)
        pix=self.cache.get(key)
        if pix is not None:
            self.cache.move_to_end(key)
            return pix
        if not self.stopped and path not in self.errors and key!=getattr(self.active,"key",None):
            if key not in self.pending:
                self.pending[key]=True
                if len(self.pending)>360:
                    self.pending.popitem(last=False)
            if large:
                self.pending.move_to_end(key,last=False)
            if not self.active and not self.kick.isActive():
                self.kick.start(8)
        return self.cache.get(self.key(path)) if large else None

    def _start(self):
        if self.active or self.stopped:
            return
        while self.pending:
            key=self.pending.popitem(last=False)[0]
            path=key[0]
            if key!=self.key(path,key[-1]) or key in self.cache or path not in self.owner.records:
                continue
            pair=None
            if path in self.owner.edited or key[-1]:
                if path==self.owner.current_path and self.owner.doc is not None:
                    pair=self.owner.snapshot()
                elif path in self.owner.states:
                    pair=self.owner.states[path]["snapshot"]
                elif key[-1]:
                    pair=({},None)
            job=Decode(key,pair,self.owner.records[path].get("sha256",""),1800 if key[-1] else 396)
            job.profile=getattr(self.owner,"display_profile",None)
            job.signals.ready.connect(self._finish)
            self.active=job
            self.pool.start(job)
            break

    def _finish(self,key,image,error):
        self.active=None
        path=key[0]
        if not self.stopped and key==self.key(path,key[-1]) and path in self.owner.records:
            if error:
                self.invalidate(path,signal=False)
                self.errors[path]=error
            elif key not in self.cache:
                self._put(key,QPixmap.fromImage(image))
            self.changed.emit(path)
        if self.pending and not self.stopped:
            self.kick.start(5)

    def _put(self,key,pix):
        old=self.cache.pop(key,None)
        if old is not None:
            self.size_bytes-=old.width()*old.height()*4
        self.cache[key]=pix
        self.size_bytes+=pix.width()*pix.height()*4
        while self.size_bytes>148*1024*1024 and len(self.cache)>5:
            old=self.cache.popitem(last=False)[1]
            self.size_bytes-=old.width()*old.height()*4

    def edited_frame(self,path,image):
        # The editor may still own a valid in-memory decode after a source
        # was moved or replaced. Its pixels cannot certify the file on disk.
        if not path or image.isNull() or path in self.errors:
            return
        self.invalidate(path,signal=False)
        small=image.scaled(396,396,ASPECT,Qt.TransformationMode.SmoothTransformation)
        profile=getattr(self.owner,"display_profile",None)
        if profile is not None and profile.active:
            from .display_color import preview_image
            small=preview_image(small,profile)
        self._put(self.key(path),QPixmap.fromImage(small))
        self.changed.emit(path)

    def invalidate(self,path,signal=True):
        self.revisions[path]=self.revisions.get(path,0)+1
        self.errors.pop(path,None)
        if signal:
            self.changed.emit(path)

    def reset(self):
        self.epoch+=1
        self.pending.clear()
        self.cache.clear()
        self.size_bytes=0
        self.errors.clear()
        self.revisions.clear()

    def stop(self):
        if hasattr(self.owner,"pairs"):
            self.owner.pairs.stop()
        self.stopped=True
        self.kick.stop()
        self.reset()


def paint_star(p,x,y,r,color):
    from math import sin,cos,pi
    pts=[]
    for j in range(10):
        a=j*pi/5
        length=r*(.46 if j%2 else 1.)
        pts.append(QPointF(x+length*sin(a),y-length*cos(a)))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPolygon(QPolygonF(pts))


class Rating(QWidget):
    changed=Signal(int)
    def __init__(self,parent=None):
        super().__init__(parent)
        self.value=0
        self.hover=0
        self.setFixedSize(88,25)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("星级  1–5  ·  重按或按 0 清除")
        self.setAccessibleName("选中照片星级")

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i in range(5):
            color="#FFA481" if self.hover and i<self.hover else "#F4CB75" if i<self.value else "#555860"
            paint_star(p,9+i*17.5,12.5,7.2,color)

    def mouseMoveEvent(self,e):
        self.hover=min(5,1+int(e.position().x()/17.6))
        self.update()

    def leaveEvent(self,e):
        self.hover=0
        self.update()

    def mousePressEvent(self,e):
        value=min(5,1+int(e.position().x()/17.6))
        self.changed.emit(value if value!=self.value else 0)


class ContactDelegate(QStyledItemDelegate):
    def __init__(self,view,owner,large):
        super().__init__(view)
        self.owner,self.view,self.large=owner,view,large

    def sizeHint(self,option,index):
        return self.view.gridSize()

    def paint(self,p,option,index):
        path=index.data(ROLE)
        if not path:
            return
        o=self.owner
        meta=o.records.get(path,{})
        large=self.large
        active=path==o.current_path
        selected=bool(option.state&QStyle.StateFlag.State_Selected)
        hover=bool(option.state&QStyle.StateFlag.State_MouseOver)
        box=option.rect.adjusted(4,4,-4,-4) if large else option.rect.adjusted(3,3,-3,-3)
        p.save()
        p.setClipRect(box)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bg="#343336" if selected else "#27292d" if hover else "#1D1F22" if large else "#111215"
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(bg))
        p.drawRoundedRect(box,5,5)
        frame=box.adjusted(6,6,-6,-46) if large else box.adjusted(3,3,-3,-3)
        p.fillRect(frame,QColor("#111214"))
        pix=o.thumbs.get(path)
        if pix is not None:
            size=pix.size().scaled(frame.size(),ASPECT)
            area=QRect(0,0,size.width(),size.height())
            area.moveCenter(frame.center())
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if meta.get("flag")=="reject":
                p.setOpacity(.39)
            p.drawPixmap(area,pix)
            p.setOpacity(1.)
        else:
            p.setPen(QColor("#E48F77" if path in o.thumbs.errors else "#686A70"))
            p.setFont(font_for(self.view,12))
            p.drawText(frame,CENTER,"需检查" if path in o.thumbs.errors else "···")
        # Index badges stay clear of faces. Category marks do not change saturation.
        if large:
            p.setFont(font_for(self.view,12,True))
            p.setPen(QColor("#F0F0F1" if selected or active else "#D3D4DA"))
            text=QRect(box.x()+10,box.bottom()-43,box.width()-20,22)
            p.drawText(text,Qt.AlignmentFlag.AlignVCenter,p.fontMetrics().elidedText(Path(path).name,Qt.TextElideMode.ElideMiddle,text.width()))
            y=box.bottom()-12
            for i in range(5):
                paint_star(p,text.left()+6+i*14,y,5.8,"#E8C16E" if i<meta.get("rating",0) else "#41434B")
            p.setFont(font_for(self.view,10,True))
            p.setPen(QColor("#9B9EA7"))
            p.drawText(QRect(text.x(),y-8,text.width(),16),
                       Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignRight,Path(path).suffix[1:].upper())
        elif meta.get("rating"):
            p.fillRect(QRect(frame.left(),frame.bottom()-12,meta["rating"]*10+3,13),QColor(16,16,18,185))
            for i in range(meta["rating"]):
                paint_star(p,frame.left()+6+i*10,frame.bottom()-5,4.4,"#F2D184")
        if getattr(o,"pairs",None) and path in o.pairs.index:
            pair=o.pairs.index[path]
            caption=("RAW + JPEG" if path==pair.raw else "JPEG + RAW") if large else ("R+J" if path==pair.raw else "J+R")
            p.setFont(font_for(self.view,10 if large else 9,True))
            width=p.fontMetrics().horizontalAdvance(caption)+10
            badge=QRect(frame.left()+3,frame.bottom()-20,width,18) if large else QRect(
                frame.center().x()-width//2,frame.top()+2,width,15)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(25,31,53,232))
            p.drawRoundedRect(badge,3,3)
            p.setPen(QColor("#C0CDFF"))
            p.drawText(badge,CENTER,caption)
        flag=meta.get("flag")
        if flag in ("keep","reject"):
            r=QRect(frame.left()+2,frame.top()+2,18,18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#206755" if flag=="keep" else "#7B3B3E"))
            p.drawRoundedRect(r,3,3)
            p.setPen(QPen(QColor("#EDF8F1"),1.6))
            x,y=r.x(),r.y()
            if flag=="keep":
                p.drawLine(x+4,y+9,x+7,y+12)
                p.drawLine(x+7,y+12,x+14,y+5)
            else:
                p.drawLine(x+5,y+5,x+13,y+13)
                p.drawLine(x+5,y+13,x+13,y+5)
        if path in o.edited:
            r=QRect(frame.right()-19,frame.top()+2,18,18)
            p.fillRect(r,QColor(18,20,23,207))
            p.setPen(QPen(QColor("#ECECF0"),1))
            for i,x in enumerate((6,11,8)):
                y=r.y()+5+4*i
                p.drawLine(r.x()+4,y,r.x()+14,y)
                p.drawLine(r.x()+x,y-1,r.x()+x,y+1)
        if meta.get("label",0):
            p.setBrush(QColor(SWATCHES[meta["label"]]))
            p.setPen(QPen(QColor("#23242A"),.8))
            p.drawEllipse(QPointF(frame.right()-7,frame.bottom()-7),5,5)
        if selected or active or hover:
            color=theme.ACCENT if active else "#EEECE7" if selected else "#686A70"
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(color),2 if active else 1.3))
            p.drawRoundedRect(QRectF(box).adjusted(1,1,-1,-1),4,4)
        p.restore()


class PhotoView(QListWidget):
    """Gallery/filmstrip selection. Modifier clicks preserve the primary image."""
    def __init__(self,owner,large):
        super().__init__()
        self.owner,self.large=owner,large
        self.setObjectName("contactSheet" if large else "filmstrip")
        self.setMouseTracking(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setMovement(QListWidget.Movement.Static)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setFlow(QListWidget.Flow.LeftToRight)
        self.setWrapping(large)
        self.setUniformItemSizes(True)
        self.setSpacing(0)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.tile=240
        self.setItemDelegate(ContactDelegate(self,owner,large))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if large else Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        if not large:
            self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.setFixedHeight(92)
            self.setGridSize(QSize(88,82))
        else:
            self.setGridSize(QSize(240,259))
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda pos:owner.photo_menu(self,pos))
        self.itemSelectionChanged.connect(lambda:owner.selection_changed(self))
        self.itemDoubleClicked.connect(lambda item:owner.focus_path(item.data(ROLE),preserve=True))
        self.setAccessibleName("图库" if large else "底部照片列表")
        self.modifying=False

    def add_path(self,path):
        item=QListWidgetItem()
        item.setData(ROLE,path)
        item.setData(Qt.ItemDataRole.AccessibleTextRole,Path(path).name)
        item.setToolTip(path)
        self.addItem(item)
        return item

    def select_rows(self, rows):
        """Synchronize a sorted list of visible rows in one Qt transaction.

        Calling item.setSelected for every addition/removal makes Qt split
        and re-merge thousands of ranges. Contiguous shoots need one range.
        """
        selection = self.selectionModel()
        if not rows:
            selection.clearSelection()
            return
        model = self.model()
        groups = QItemSelection()
        start = end = rows[0]
        for row in rows[1:]:
            if row != end + 1:
                groups.select(model.index(start, 0), model.index(end, 0))
                start = row
            end = row
        groups.select(model.index(start, 0), model.index(end, 0))
        selection.select(groups, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.update_grid()

    def update_grid(self):
        if self.large:
            room=max(100,self.viewport().width()-18)
            count=max(1,round(room/self.tile))
            width=room//count
            self.setGridSize(QSize(width,round(width*.99)+47))

    def wheelEvent(self,event):
        if self.large:
            return super().wheelEvent(event)
        bar=self.horizontalScrollBar()
        delta=event.pixelDelta().y() or event.angleDelta().y() or event.angleDelta().x()
        bar.setValue(bar.value()-int(delta))
        event.accept()

    def mousePressEvent(self,event):
        pos=event.position().toPoint()
        item=self.itemAt(pos)
        if (item and event.button()==Qt.MouseButton.LeftButton and self.large):
            box=self.visualItemRect(item).adjusted(4,4,-4,-4)
            if 0<=box.bottom()-pos.y()<=21 and 8<=pos.x()-box.left()<=81:
                value=min(5,max(1,(pos.x()-box.left()-9)//14+1))
                path=item.data(ROLE)
                self.owner.mark_photos("rating",0 if self.owner.records[path]["rating"]==value else value,[path])
                return
        self.modifying=bool(event.modifiers()&(Qt.KeyboardModifier.ShiftModifier|Qt.KeyboardModifier.ControlModifier))
        try:
            super().mousePressEvent(event)
        finally:
            self.modifying=False
        if item and not self.large and not event.modifiers() and event.button()==Qt.MouseButton.LeftButton:
            if self.owner.current_path!=item.data(ROLE) and not self.owner.locked():
                self.owner.focus_path(item.data(ROLE))

    def keyPressEvent(self,event):
        # QListWidget's prefix search consumes printable shortcuts even when
        # items have no visible text. Route culling keys before Qt sees them.
        K=Qt.Key
        if event.matches(QKeySequence.StandardKey.SelectAll):
            self.owner.select_visible(force=True)
            return
        if not event.modifiers() and event.key() in (
                *range(K.Key_0,K.Key_9+1),K.Key_P,K.Key_U,K.Key_X,K.Key_G,K.Key_E,K.Key_C,
                K.Key_F,K.Key_Z,K.Key_H,K.Key_L,K.Key_J,K.Key_S,K.Key_R,K.Key_I,K.Key_M,
                K.Key_Y,K.Key_V,K.Key_Backslash):
            self.owner.keyPressEvent(event)
            return
        if event.key() in (K.Key_Enter,K.Key_Return):
            item=self.currentItem()
            if item and not item.isHidden():
                self.owner.focus_path(item.data(ROLE),preserve=True)
            elif self.owner.shown:
                # Filtering can leave Qt's current index on a hidden row.
                self.owner.focus_path((self.owner.selected_paths() or self.owner.shown)[0],preserve=True)
            return
        # Ctrl/Shift navigation moves or expands the selection, just like
        # a modifier click. Don't replace the editing master during that move.
        self.modifying=bool(event.modifiers()&(Qt.KeyboardModifier.ShiftModifier|Qt.KeyboardModifier.ControlModifier))
        try:
            super().keyPressEvent(event)
        finally:
            self.modifying=False


class Survey(QWidget):
    """Inspect up to four selected frames at a common relative zoom."""
    def __init__(self,owner):
        super().__init__()
        self.owner=owner
        self.zoom=1.
        self.anchor=QPointF(.5,.5)
        self.targets=[]
        self.rectangles=[]
        self.drag=None
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def set_targets(self,paths):
        self.targets=paths[:4]
        self.reset_view()

    def reset_view(self):
        self.zoom=1.
        self.anchor=QPointF(.5,.5)
        self.update()

    def paintEvent(self,event):
        p=QPainter(self)
        p.fillRect(self.rect(),QColor("#111214"))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.rectangles=[]
        count=len(self.targets)
        if count<2:
            p.setPen(QColor("#B8BAC0"))
            p.drawText(self.rect(),CENTER,"在图库或底栏按住 Ctrl 选择 2 至 4 张照片")
            return
        cols=count if count<=3 and (count==2 or self.width()/max(1,self.height())>1.65) else 2
        rows=(count+cols-1)//cols
        for i,path in enumerate(self.targets):
            rect=QRectF(i%cols*self.width()/cols,i//cols*self.height()/rows,self.width()/cols,self.height()/rows)
            rect.adjust(5,5,-5,-5)
            self.rectangles.append(rect)
            frame=rect.adjusted(0,0,0,-30)
            p.save()
            p.setClipRect(frame)
            pm=self.owner.thumbs.get(path,True)
            if pm:
                scale=min(frame.width()/pm.width(),frame.height()/pm.height())*self.zoom
                w,h=pm.width()*scale,pm.height()*scale
                p.drawPixmap(QRectF(frame.center().x()-self.anchor.x()*w,frame.center().y()-self.anchor.y()*h,w,h),pm,QRectF(pm.rect()))
            else:
                p.setPen(QColor("#A5A6AC"))
                p.drawText(frame,CENTER,"读取失败" if path in self.owner.thumbs.errors else "正在准备预览…")
            p.restore()
            p.setPen(QColor("#E8E8ED"))
            p.drawText(rect.adjusted(0,rect.height()-29,0,0),CENTER,Path(path).name)
        p.end()

    def mouseDoubleClickEvent(self,e):
        for path,r in zip(self.targets,self.rectangles):
            if r.contains(e.position()):
                self.owner.focus_path(path,preserve=True)
                return

    def wheelEvent(self,e):
        self.zoom=max(1.,min(6.,self.zoom*1.2**(e.angleDelta().y()/120)))
        if self.zoom==1.:
            self.anchor=QPointF(.5,.5)
        self.update()

    def mousePressEvent(self,e):
        self.drag=e.position()

    def mouseReleaseEvent(self,e):
        self.drag=None

    def mouseMoveEvent(self,e):
        if self.drag is None or not self.rectangles:
            return
        diff=e.position()-self.drag
        self.drag=e.position()
        s=self.rectangles[0]
        self.anchor=QPointF(max(0,min(1,self.anchor.x()-diff.x()/s.width()/self.zoom)),
                            max(0,min(1,self.anchor.y()-diff.y()/s.height()/self.zoom)))
        self.update()
