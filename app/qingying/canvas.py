from __future__ import annotations

import json
import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget
from .gradient_handles import GradientHandles
from .split_preview import draw_split

LIQUIFY_TOOLS = ("push", "grow", "shrink", "restore", "protect", "unprotect")
WARP_TOOLS = ("push", "grow", "shrink")
LIVE_LONG_SIDE = 720  # displacement is solved at this size during a drag
RADIAL_MIN_SECONDS = .4  # a click still makes a small visible step
RADIAL_MAX_SECONDS = 3.


def rgb_image(rgb, alpha=None):
    if rgb.shape[0]*rgb.shape[1]>900_000:
        return _tiled_image(rgb,alpha)
    arr = np.ascontiguousarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    h, w = arr.shape[:2]
    if alpha is not None:
        a = np.ascontiguousarray(np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8))
        arr = np.dstack((arr, a))
        return QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _tiled_image(rgb,alpha=None,*,linear=False,check=None):
    """Create an owned QImage with bounded float scratch for camera-size frames."""
    from .engine import linear_to_srgb
    h,w=rgb.shape[:2]
    channels=3 if alpha is None else 4
    image=QImage(w,h,QImage.Format.Format_RGB888 if channels==3 else QImage.Format.Format_RGBA8888)
    if image.isNull():
        raise MemoryError("无法为照片预览分配内存")
    storage=np.frombuffer(image.bits(),np.uint8).reshape(h,image.bytesPerLine())
    storage[:,w*channels:]=0
    out=storage[:,:w*channels].reshape(h,w,channels)
    rows=max(1,320_000//w)
    for start in range(0,h,rows):
        if check is not None:
            check()
        at=slice(start,start+rows)
        block=linear_to_srgb(rgb[at]) if linear else np.clip(rgb[at],0.,1.)
        if linear:
            np.clip(block,0.,1.,out=block)
        np.multiply(block,255.,out=block)
        np.rint(block,out=block)
        out[at,:,:3]=block
        if alpha is not None:
            out[at,:,3]=np.rint(np.clip(alpha[at],0.,1.)*255.)
    return image


def mask_image(mask):
    h, w = mask.shape
    arr = np.zeros((h, w, 4), np.uint8)
    arr[..., 0] = 65
    arr[..., 1] = 208
    arr[..., 2] = 180
    arr[..., 3] = np.rint(np.clip(mask, 0, 1) * 110).astype(np.uint8)
    return QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


class PhotoCanvas(GradientHandles,QWidget):
    stroke_finished = Signal(dict)
    spot_finished = Signal(dict)
    liquify_finished = Signal(dict)
    protect_finished = Signal(dict)
    hint = Signal(str)
    zoom_changed = Signal(bool)
    point_picked = Signal(str,object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 320)
        self.setMouseTracking(True)
        self.source_before = self.source_after = None
        self.precise_origin = None
        self.interaction = None
        self.loading_name = ""
        self.before = self.after = self.overlay = None
        self.hair_guide = None
        self.show_hair_guide = False
        self.logical_size = (1, 1)
        self.pixel_pending=False
        self.zoom_scale = None
        self.offset = QPointF()
        self.compare = False
        self.comparison_labels = ("原图", "调整后")
        self.original = False
        self.show_mask = False
        self.split = .5
        self.face_bookmark = None
        self.inspected_person = None
        self._tool = "pan"
        self.radius = .025
        self.radius_scale=1.
        self.show_grid=False
        self.frame=None
        self.source_size=(1,1)
        self.full_zoom_factor=1.
        self.pixel_pending=False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.strength = .7
        self.source_map = None
        self.sample_point = self.sample_display = None
        self.spot_preview=None
        self._point_cache={}
        self.points = []
        self.display_points = []
        self.cursor_pos = None
        self.drag_origin = None
        self.drag_split = False
        self._pan_button = None
        self._gesture_tool = None
        self._gesture_radius = self.radius
        self._gesture_strength = self.strength
        self.edit_ready = True
        # Liquify: live preview patch over `after`, protection overlay, hold time.
        self.protect_strokes = []
        self.show_protect = False
        self._protect_cache = (None, None)
        self._live_patch = None
        self._after_np = None
        self._after_key = None
        self._press_time = None
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._update_live)
        self._hold_timer = QTimer(self)
        self._hold_timer.setInterval(40)
        self._hold_timer.timeout.connect(self._hold_tick)

    @property
    def tool(self):
        return self._tool

    @tool.setter
    def tool(self, value):
        if value != self._tool:
            # UI buttons assign this property directly. A half-finished stroke
            # must never be committed as the newly selected tool.
            self._cancel_gesture()
            if self._tool in ("heal","clone","hair_fill"):
                self.sample_point=self.sample_display=None
            self._tool = value
            self.update()

    def _cancel_gesture(self, keep_live=False):
        self._handle=self._pending_gradient=None
        self.points = []
        self.display_points = []
        self.drag_origin = None
        self.drag_split = False
        self._pan_button = None
        self._gesture_tool = None
        self._press_time = None
        if hasattr(self, "_live_timer"):
            self._live_timer.stop()
            self._hold_timer.stop()
            if not keep_live:
                self._live_patch = None

    def drop_live(self):
        """The window rejected the edit: stop showing its preview."""
        self._live_patch = None
        self.update()

    def set_feedback(self,patch):
        """Only the painter sees this patch. Sampling always uses source_after."""
        self.interaction=patch
        self.update()

    def set_loading(self,name):
        self.loading_name=name
        self.interaction=None
        self.update()

    def set_protect(self, strokes):
        self.protect_strokes = list(strokes or [])
        self.update()

    def _hold_seconds(self):
        if self._press_time is None:
            return RADIAL_MIN_SECONDS
        return max(RADIAL_MIN_SECONDS, min(RADIAL_MAX_SECONDS, time.monotonic() - self._press_time))

    def _hold_tick(self):
        if self.points and self._gesture_tool in ("grow", "shrink"):
            self._schedule_live()
        else:
            self._hold_timer.stop()

    def _schedule_live(self):
        if not self._live_timer.isActive():
            self._live_timer.start(16)

    def _after_array(self):
        key = self.after.cacheKey()
        if self._after_np is None or self._after_key != key:
            image = self.after.convertToFormat(QImage.Format.Format_RGB888)
            w, h, line = image.width(), image.height(), image.bytesPerLine()
            raw = np.frombuffer(image.constBits(), np.uint8, count=line * h).reshape(h, line)
            self._after_np = np.ascontiguousarray(raw[:, :w * 3].reshape(h, w, 3))
            self._after_key = key
        return self._after_np

    def _live_operation(self):
        tool, radius, strength = self._gesture_tool, self._gesture_radius*self.radius_scale, self._gesture_strength
        if radius>.3:return None
        if tool == "push":
            if len(self.display_points) < 2:
                return None
            return {"mode": "push_path", "points": [list(p) for p in self.display_points],
                    "radius": radius, "strength": strength, "hardness": .6}
        return {"mode": tool, "points": [list(self.display_points[0])], "radius": radius,
                "strength": strength, "duration": self._hold_seconds()}

    def _update_live(self):
        """Warp only the touched region of the shown image while dragging.

        This is a preview of the pending stroke on top of what is already
        rendered; the saved record and the final render come from the engine.
        """
        if not self.points or self._gesture_tool not in WARP_TOOLS or self.after is None or self.original:
            return
        operation = self._live_operation()
        if operation is None:
            return
        import cv2
        from .geometry import liquify_displacement
        source = self._after_array()
        H, W = source.shape[:2]
        scale = min(1., LIVE_LONG_SIDE / max(W, H))
        w, h = max(2, round(W * scale)), max(2, round(H * scale))
        try:
            dx, dy = liquify_displacement([operation], self.protect_strokes, w, h)
        except ValueError:
            return
        touched = (np.abs(dx) > .02) | (np.abs(dy) > .02)
        if not touched.any():
            self._live_patch = None
            self.update()
            return
        ys, xs = np.nonzero(touched)
        x0 = max(0, int((xs.min() - 1) / scale)); x1 = min(W, int(math.ceil((xs.max() + 2) / scale)))
        y0 = max(0, int((ys.min() - 1) / scale)); y1 = min(H, int(math.ceil((ys.max() + 2) / scale)))
        if scale < 1:
            dx = cv2.resize(dx, (W, H), interpolation=cv2.INTER_LINEAR) / scale
            dy = cv2.resize(dy, (W, H), interpolation=cv2.INTER_LINEAR) / scale
        xx = np.arange(x0, x1, dtype=np.float32)[None, :]
        yy = np.arange(y0, y1, dtype=np.float32)[:, None]
        mx = np.clip(dx[y0:y1, x0:x1] + xx, 0, W - 1).astype(np.float32)
        my = np.clip(dy[y0:y1, x0:x1] + yy, 0, H - 1).astype(np.float32)
        patch = np.ascontiguousarray(cv2.remap(source, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        ph, pw = patch.shape[:2]
        image = QImage(patch.data, pw, ph, pw * 3, QImage.Format.Format_RGB888).copy()
        self._live_patch = (image, (x0 / W, y0 / H, x1 / W, y1 / H))
        self.update()

    def _protect_overlay(self):
        key = json.dumps((self.protect_strokes,self.frame,self.logical_size), sort_keys=True)
        if self._protect_cache[0] != key:
            image = None
            if self.protect_strokes:
                from .geometry import _protection_mask
                lw, lh = self.source_size if self.frame else self.logical_size
                scale = min(1., 640 / max(lw, lh, 1))
                w, h = max(2, round(lw * scale)), max(2, round(lh * scale))
                mask = _protection_mask(self.protect_strokes, w, h)
                if self.frame:
                    from .framing import transform
                    mask=transform(mask,self.frame,linear=True)
                    h,w=mask.shape
                arr = np.zeros((h, w, 4), np.uint8)
                arr[..., 0], arr[..., 1], arr[..., 2] = 255, 90, 54
                arr[..., 3] = np.rint(np.clip(mask, 0, 1) * 95).astype(np.uint8)
                image = QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            self._protect_cache = (key, image)
        return self._protect_cache[1]

    def _start_stroke(self, pos):
        self._gesture_tool = self.tool
        self._gesture_radius = self.radius
        self._gesture_strength = self.strength
        self.points = [self.point_normalized(pos, True)]
        self.display_points = [self.point_normalized(pos)]

    def _append_stroke_point(self, pos):
        point, display = self.point_normalized(pos, True), self.point_normalized(pos)
        if point == self.points[-1] and display == self.display_points[-1]:
            return
        if len(self.points) < 2000:
            self.points.append(point)
            self.display_points.append(display)
        else:
            # Keep the actual release endpoint even after a long gesture.
            self.points[-1], self.display_points[-1] = point, display

    def set_images(self, before, after, size, overlay=None, source_map=None, hair_guide=None):
        self.before, self.after = before, after
        self.loading_name=""
        self.interaction=None
        self._live_patch = None
        if self.points and self._gesture_tool in WARP_TOOLS:
            self._schedule_live()
        if self.logical_size!=size and self.face_bookmark is not None:
            self.inspected_person=None
        self.logical_size = size
        self._clamp_offset()
        self.overlay = overlay
        if self.source_map is not source_map:
            self._point_cache.clear()
        self.source_map = source_map
        self.hair_guide = hair_guide
        self.update()

    def clear(self):
        self._cancel_gesture()
        self.precise_origin=None
        self.loading_name=""
        self.interaction=None
        self.cursor_pos = None
        self.source_before = self.source_after = None
        self.before = self.after = self.overlay = None
        self.hair_guide = None
        self.logical_size = (1, 1)
        self.pixel_pending=False
        self.face_bookmark = self.inspected_person = None
        self.split = .5
        self.zoom_scale = None
        self.offset = QPointF()
        self.source_map = self.sample_point = self.sample_display = None
        self.spot_preview=None
        self._point_cache.clear()
        self.update()

    def _visible_face(self,box):
        from .projection import visible_face
        return visible_face(box,self.source_map)

    def inspect_person(self,box,*,follow=False):
        """Toggle the face loupe. A new sitter follows without losing the saved view."""
        if self.after is None:
            return False
        if self.face_bookmark is not None and not follow:
            self._cancel_gesture()
            self.zoom_scale,self.offset,self.split=self.face_bookmark
            self.face_bookmark=self.inspected_person=None
            self._clamp_offset()
            self.update()
            self.zoom_changed.emit(self.zoom_native)
            return True
        if not box:
            return False
        if follow and (self.face_bookmark is None or tuple(box)==self.inspected_person):
            return False
        region=self._visible_face(box)
        if region is None:
            if self.face_bookmark is not None:
                self.inspect_person(None)
            self.hint.emit("当前人物在裁剪范围外，保留原来的视图。")
            return False
        l,t,r,b=region
        w,h=self.logical_size
        factor=min(max(1,self.width()-30)/max(1,w*(r-l)*1.32),
                   max(1,self.height()-30)/max(1,h*(b-t)*1.32))
        fit=self.fit_scale
        self._cancel_gesture()
        if self.face_bookmark is None:
            self.face_bookmark=(self.zoom_scale,QPointF(self.offset),self.split)
        self.inspected_person=tuple(box)
        self.zoom_scale=min(4.,max(fit,factor)*self.devicePixelRatioF())
        self.split=float((l+r)/2)
        self.offset=QPointF((.5-self.split)*w*self.scale,(.5-(t+b)/2)*h*self.scale)
        self._clamp_offset()
        self.update()
        self.zoom_changed.emit(self.zoom_native)
        return True

    def _end_face_view(self):
        if self.face_bookmark is not None:
            self.split=self.face_bookmark[2]
        self.face_bookmark=self.inspected_person=None

    def set_zoom(self,ratio,*,keep_detail=False,centre=None):
        """A toolbar magnification changes the scale of the current inspection.

        Fitting the frame or setting an absolute view exits the face loupe.
        Pass a normalized centre on a double click to inspect that point.
        """
        self._cancel_gesture()
        if ratio is None or not keep_detail:
            self._end_face_view()
            centre=None
        elif centre is None and self.after is not None:
            centre=self.point_normalized(QPointF(self.width()/2,self.height()/2))
        self.zoom_scale=ratio
        if centre is None:
            self.offset=QPointF()
        else:
            w,h=self.logical_size
            self.offset=QPointF((.5-centre[0])*w*self.scale,(.5-centre[1])*h*self.scale)
        self._clamp_offset()
        self.update()
        self.zoom_changed.emit(self.zoom_native)

    def set_native(self, native):
        self.set_zoom(1. if native else None,keep_detail=True)

    @property
    def zoom_native(self):
        return self.zoom_scale is not None and abs(self.zoom_scale - 1.) < .0001

    @property
    def fit_scale(self):
        w, h = self.logical_size
        return max(.001, min((self.width()-28)/w, (self.height()-28)/h))

    @property
    def scale(self):
        return self.zoom_scale/self.devicePixelRatioF() if self.zoom_scale is not None else self.fit_scale

    @property
    def display_scale(self):
        # Device pixels per source pixel. Logical Qt points are not sensor
        # pixels at 125%, 150%, or when moving the window between monitors.
        return self.scale*self.devicePixelRatioF()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if getattr(self,"after",None) is not None:
            self._clamp_offset()
            self.zoom_changed.emit(self.zoom_native)

    @property
    def uses_full_resolution(self):
        return self.display_scale * max(self.logical_size) * self.full_zoom_factor > 1800

    def wheelEvent(self, event):
        if self.after is None:
            event.ignore(); return
        delta = event.angleDelta().y()/120 if event.angleDelta().y() else event.pixelDelta().y()/100
        if not delta:
            event.accept(); return
        self._cancel_gesture()
        pos = event.position()
        old = self.image_rect()
        anchor = QPointF((pos.x()-old.x())/old.width(), (pos.y()-old.y())/old.height())
        fit = self.fit_scale
        self.zoom_scale = max(min(.05, fit*self.devicePixelRatioF()), min(8., self.display_scale * 1.2**max(-5., min(5., delta))))
        dw, dh = self.logical_size[0]*self.scale, self.logical_size[1]*self.scale
        self.offset = QPointF(pos.x()-self.width()/2-(anchor.x()-.5)*dw,
                              pos.y()-self.height()/2-(anchor.y()-.5)*dh)
        self._clamp_offset()
        self.update(); self.zoom_changed.emit(self.zoom_native); event.accept()

    def _clamp_offset(self):
        # Keep an edge visible while still allowing comfortable detail inspection.
        w, h = self.logical_size
        if self.face_bookmark is not None:
            # A face near a frame edge must remain centred even when one
            # dimension fits. Keep at least the canvas centre on the photo.
            dx,dy=w*self.scale/2,h*self.scale/2
        else:
            dx, dy = max(0., (w*self.scale-self.width())/2+52), max(0., (h*self.scale-self.height())/2+52)
        self.offset.setX(max(-dx, min(dx, self.offset.x())))
        self.offset.setY(max(-dy, min(dy, self.offset.y())))
        self.keep_split_visible()

    def move_split(self, x=None, *, step=0.):
        """Keep the handle in reach. Sampling still uses full image coordinates."""
        if self.after is None or not self.compare:
            return
        rect = self.image_rect()
        visible = rect.intersected(QRectF(self.rect()))
        if visible.isEmpty():
            return
        if step:
            x = rect.left() + self.split * rect.width() + visible.width() * step
        if x is None:
            x = visible.center().x()
        margin = min(16., visible.width()/4)
        x = min(visible.right()-margin, max(visible.left()+margin, x))
        self.split = (x - rect.left()) / rect.width()
        self.update()

    def keep_split_visible(self):
        if self.compare and self.after is not None:
            rect = self.image_rect()
            self.move_split(rect.left() + rect.width()*self.split)

    def _on_split(self, pos):
        if not self.compare or self.original or self.tool!="pan":
            return False
        rect = self.image_rect()
        return rect.top() <= pos.y() <= rect.bottom() and abs(pos.x()-rect.left()-rect.width()*self.split)<16

    def image_rect(self):
        w, h = self.logical_size
        scale = self.scale
        dw, dh = w * scale, h * scale
        return QRectF((self.width() - dw) / 2 + self.offset.x(),
                      (self.height() - dh) / 2 + self.offset.y(), dw, dh)

    def point_normalized(self, p, source=False):
        rect = self.image_rect()
        point = [max(0., min(1., (p.x() - rect.x()) / rect.width())),
                max(0., min(1., (p.y() - rect.y()) / rect.height()))]
        if source and self.source_map is not None and not self.original and not (self.compare and point[0]<self.split):
            h,w=self.source_map.shape[:2]; x,y=point[0]*(w-1),point[1]*(h-1)
            x0,y0=int(x),int(y); x1,y1=min(w-1,x0+1),min(h-1,y0+1)
            fx,fy=x-x0,y-y0
            point=((self.source_map[y0,x0]*(1-fx)+self.source_map[y0,x1]*fx)*(1-fy)+(self.source_map[y1,x0]*(1-fx)+self.source_map[y1,x1]*fx)*fy).tolist()
        return [max(0.,min(float(v),1.)) for v in point]

    def from_source(self,point):
        """Invert the preview coordinate field for infrequent guide changes."""
        if self.source_map is None:
            return tuple(point)
        key=tuple(point)
        if key not in self._point_cache:
            grid=self.source_map
            h,w=grid.shape[:2]
            err=(grid[...,0]-point[0])**2+(grid[...,1]-point[1])**2
            n=int(err.argmin())
            iy,ix=divmod(n,w)
            visible=err[iy,ix]<=max(.00001,5./max(1,min(h,w))**2)
            if len(self._point_cache)>=48:
                self._point_cache.clear()
            self._point_cache[key]=(ix/max(w-1,1),iy/max(h-1,1)) if visible else None
        return self._point_cache[key]

    def _paint_spot(self,p,rect):
        if self.spot_preview is None or self.original or self.compare or self.tool not in ("heal","clone"):
            return
        spot=self.spot_preview
        def scene(location):
            q=self.from_source(location)
            if q is None:
                return None
            return QPointF(rect.x()+q[0]*rect.width(),rect.y()+q[1]*rect.height())
        target=scene(spot["target"])
        donor=scene(spot["source"])
        r=max(4.,spot["radius"]*rect.width()*self.radius_scale)
        p.save()
        p.setClipRect(rect)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for color,width in (("#151619",3.0),("#D6DFFF",1.4)):
            p.setPen(QPen(QColor(color),width))
            if target is not None:
                p.drawEllipse(target,r,r)
            if donor is not None:
                p.setPen(QPen(QColor(color),width,Qt.PenStyle.DashLine))
                p.drawEllipse(donor,r,r)
                if target is not None:
                    d=donor-target
                    length=float(np.hypot(d.x(),d.y()))
                    if length>2*r:
                        p.drawLine(target+d*(r/length),donor-d*(r/length))
        p.restore()

    def _badge_rect(self, photo, right):
        # Prefer the matte. If the entire label cannot fit there, place it
        # inside the photograph, never across a high-contrast frame edge.
        visible = photo.intersected(QRectF(self.rect()))
        width = self.fontMetrics().horizontalAdvance(self.comparison_labels[right]) + 16
        gap = 8
        space = self.width()-visible.right() if right else visible.left()
        inset = gap if space < width+2*gap else -width-gap
        x = visible.right()-inset-width if right else visible.left()+inset
        y = visible.top() + (gap if visible.top() < 24+2*gap else -24-gap)
        return QRectF(x, y, width, 24)

    def _compare_label(self, painter, photo, right=False, split=None):
        badge = self._badge_rect(photo, right)
        if split is not None and (badge.left() <= split+4 if right else badge.right() >= split-4):
            return
        painter.save()
        if badge.intersects(photo):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(17, 17, 19, 210))
            painter.drawRoundedRect(badge, 3, 3)
        painter.setPen(QColor("#ECEBE8"))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, self.comparison_labels[right])
        painter.restore()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101113"))
        if self.loading_name:
            p.setPen(QColor("#DCE4FF"))
            name=p.fontMetrics().elidedText(self.loading_name,Qt.TextElideMode.ElideMiddle,self.width()-64)
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"正在准备照片\n"+name)
            return
        if self.after is None:
            p.setPen(QColor("#CFCDC8"))
            font = p.font(); font.setPointSize(23); p.setFont(font)
            p.drawText(self.rect().adjusted(10, -45, -10, -45), Qt.AlignmentFlag.AlignCenter, "让照片，回到你的感觉")
            font.setPointSize(11); p.setFont(font); p.setPen(QColor("#8E8E96"))
            p.drawText(self.rect().adjusted(10, 40, -10, 40), Qt.AlignmentFlag.AlignCenter,
                       "打开或拖入照片开始编辑\n所有调整都保存在独立的编辑记录中")
            return
        rect = self.image_rect()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self.zoom_native)
        p.fillRect(rect, QColor("#c1c7ce"))
        if self.interaction is not None and not self.original:
            x0,y0,x1,y1=self.interaction.area
            sx,sy=rect.width()/self.after.width(),rect.height()/self.after.height()
            dest=QRectF(rect.x()+x0*sx,rect.y()+y0*sy,(x1-x0)*sx,(y1-y0)*sy)
            # A pan may reveal an area outside the gesture's visible tile.
            # Never leave an exposure seam between the two render states.
            if dest.adjusted(-.01,-.01,.01,.01).contains(rect.intersected(QRectF(self.rect()))):
                p.drawImage(dest,self.interaction.image)
            else:
                p.drawImage(rect,self.after)
        else:
            p.drawImage(rect, self.before if self.original else self.after)
        if self._live_patch is not None and not self.original:
            image, (x0, y0, x1, y1) = self._live_patch
            p.drawImage(QRectF(rect.x()+x0*rect.width(), rect.y()+y0*rect.height(),
                               (x1-x0)*rect.width(), (y1-y0)*rect.height()), image)
        if self.show_protect and self.protect_strokes and not self.original:
            overlay = self._protect_overlay()
            if overlay is not None:
                p.drawImage(rect, overlay)
        if self.show_mask and self.overlay is not None and not self.original:
            p.drawImage(rect, self.overlay)
        if self.compare and not self.original:
            visible = rect.intersected(QRectF(self.rect()))
            x = rect.left() + rect.width() * self.split
            p.save()
            p.setClipRect(QRectF(rect.left(), rect.top(), rect.width() * self.split, rect.height()))
            p.fillRect(rect, QColor("#c1c7ce"))
            p.drawImage(rect, self.before)
            p.restore()
            draw_split(p,x,visible)
        if self.show_hair_guide and self.hair_guide is not None and not self.original and not self.compare:
            p.drawImage(rect, self.hair_guide)
        if self.original:
            self._compare_label(p, rect)
            return
        if self.compare:
            self._compare_label(p, rect, split=x)
            self._compare_label(p, rect, right=True, split=x)
        if self.pixel_pending and not self.original:
            p.fillRect(QRectF(16,self.height()-40,160,25),QColor(16,17,24,200))
            p.setPen(QColor("#DCE4FF"))
            p.drawText(QRectF(16,self.height()-40,160,25),Qt.AlignmentFlag.AlignCenter,"原尺寸细节加载中…")
        if self.show_grid:
            p.setPen(QPen(QColor(245,245,245,135),1))
            for k in (1,2):
                xx=rect.x()+rect.width()*k/3
                yy=rect.y()+rect.height()*k/3
                p.drawLine(QPointF(xx,rect.top()),QPointF(xx,rect.bottom()))
                p.drawLine(QPointF(rect.left(),yy),QPointF(rect.right(),yy))
        self._draw_handles(p,rect)
        if self.tool in ("radial","linear") and self.display_points:
            a,b=self.display_points[0],self.display_points[-1]
            start=QPointF(rect.x()+a[0]*rect.width(),rect.y()+a[1]*rect.height())
            end=QPointF(rect.x()+b[0]*rect.width(),rect.y()+b[1]*rect.height())
            p.setPen(QPen(QColor("#fffafa"),1.4));p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawLine(start,end)
            if self.tool=="radial":p.drawEllipse(start,abs(start.x()-end.x()),abs(start.y()-end.y()))
        if self.tool not in ("pan","picker","color_pick","linear","radial") and self.cursor_pos is not None:
            r = rect.width() * self.radius * self.radius_scale
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#F4F2EE") if self.tool == "add" else QColor("#BECAFF"), 1.5))
            p.drawEllipse(self.cursor_pos, r, r)
        self._paint_spot(p,rect)
        if self.tool in ("heal","clone","hair_fill") and self.sample_display is not None:
            x,y=self.sample_display; pt=QPointF(rect.x()+x*rect.width(),rect.y()+y*rect.height())
            p.setPen(QPen(QColor("#99ACFF"),1.5));p.drawLine(pt-QPointF(7,0),pt+QPointF(7,0));p.drawLine(pt-QPointF(0,7),pt+QPointF(0,7))
        if self.points and self.tool in ("grow", "shrink"):
            self._paint_liquify_guide(p, rect)
        elif self.points and self.tool == "push":
            pass  # the live warp itself is the feedback
        elif self.points and self.tool in ("restore", "protect", "unprotect"):
            color = {"restore": QColor(244, 242, 238, 70), "protect": QColor(255, 90, 54, 110),
                     "unprotect": QColor(120, 170, 255, 90)}[self.tool]
            p.setPen(QPen(color, max(1, rect.width()*self._gesture_radius*self.radius_scale*2), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            prev = None
            for x, y in self.display_points:
                pt = QPointF(rect.x() + x*rect.width(), rect.y()+y*rect.height())
                if prev is not None: p.drawLine(prev, pt)
                else: p.drawPoint(pt)
                prev = pt
        elif self.points:
            p.setPen(QPen(QColor(83, 226, 188, 130) if self.tool == "add" else QColor(255, 160, 90, 130),
                         2 if self.tool == "hairline" else max(1,rect.width() * self.radius * self.radius_scale * 2), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            prev = None
            for x, y in self.display_points:
                pt = QPointF(rect.x() + x*rect.width(), rect.y()+y*rect.height())
                if prev is not None: p.drawLine(prev, pt)
                else: p.drawPoint(pt)
                prev = pt

    def _paint_liquify_guide(self, painter, rect):
        """Show the operation's direction/center, never an opaque paint stroke.

        The saved protocol is one local operation, not a curved brush path.
        Its guide deliberately describes that same start/end operation.
        """
        start, end = self.display_points[0], self.display_points[-1]
        origin = QPointF(rect.x()+start[0]*rect.width(), rect.y()+start[1]*rect.height())
        target = QPointF(rect.x()+end[0]*rect.width(), rect.y()+end[1]*rect.height())
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#F4F2EE"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        def arrow(a, b):
            painter.drawLine(a, b)
            dx, dy = b.x()-a.x(), b.y()-a.y()
            length = (dx*dx+dy*dy)**.5
            if length < 3:
                return
            ux, uy = dx/length, dy/length
            head = min(8., length*.35)
            painter.drawLine(b, b-QPointF(ux*head-uy*head*.45, uy*head+ux*head*.45))
            painter.drawLine(b, b-QPointF(ux*head+uy*head*.45, uy*head-ux*head*.45))

        painter.drawEllipse(origin, 3, 3)
        if self.tool == "push":
            arrow(origin, target)
        else:
            radius = rect.width()*self._gesture_radius*self.radius_scale
            painter.drawEllipse(origin, radius, radius)
            held = (self._hold_seconds()-RADIAL_MIN_SECONDS)/(RADIAL_MAX_SECONDS-RADIAL_MIN_SECONDS)
            if held > 0:
                ring = QPen(QColor("#99ACFF"), 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap); ring.setCosmetic(True)
                painter.setPen(ring)
                painter.drawArc(QRectF(origin.x()-radius-4, origin.y()-radius-4, 2*radius+8, 2*radius+8), 90*16, -round(360*16*held))
                painter.setPen(pen)
            inner, outer = max(5., radius*.22), max(11., radius*.6)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = origin+QPointF(dx*inner, dy*inner), origin+QPointF(dx*outer, dy*outer)
                arrow(a, b) if self.tool == "grow" else arrow(b, a)
        painter.restore()

    def mousePressEvent(self, event):
        if event.button()==Qt.MouseButton.RightButton and self.tool in ("heal","clone","hair_fill"):
            self.sample_point=self.sample_display=None
            self.hint.emit("已恢复智能取样" if self.tool=="heal" else "已取消取样")
            self.update()
            event.accept()
            return
        if self.after is not None and event.button() == Qt.MouseButton.MiddleButton:
            self._cancel_gesture()
            self.drag_origin = event.position();self._pan_button = Qt.MouseButton.MiddleButton;self.update();return
        if self.after is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        self._cancel_gesture()
        if self.original and self.tool!="pan":
            self.hint.emit("松开原图对比后再取样或涂抹")
            return
        pos = event.position()
        self.cursor_pos = pos
        if self.tool in ("picker","color_pick") and self.image_rect().contains(pos):
            if self.edit_ready:self.point_picked.emit(self.tool,self.point_normalized(pos,True))
            return
        if self.tool != "pan" and self.image_rect().contains(pos):
            if not self.edit_ready:
                self.hint.emit("正在更新画面，请待预览完成后再取样或涂抹");return
            if (self.tool in ("radial","linear") and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                    and self._begin_handle(pos)):
                self.update()
                return
            if self.tool in ("push", "grow", "shrink", "restore") and (self.strength <= 0 or self.radius*self.logical_size[0] < 1):
                self.update();return
            if self.tool in ("protect", "unprotect") and self.radius*self.logical_size[0] < 1:
                self.update();return
            if self.tool == "hair_fill":
                if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                    self.sample_point=self.point_normalized(pos,True);self.sample_display=self.point_normalized(pos)
                    self.hint.emit("已取头发纹理；在发缝上涂抹填充，可随时 Alt 重新取样")
                elif self.sample_point is not None:
                    self._start_stroke(pos)
                else:self.hint.emit("先按住 Alt 点击附近浓密、走向相似的头发取样，再沿发缝涂抹")
                self.update();return
            if self.tool in ("heal","clone"):
                if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                    self.sample_point=self.point_normalized(pos,True);self.sample_display=self.point_normalized(pos)
                    self.hint.emit("已选取样区域，点击需要修复的位置")
                elif self.sample_point is not None:
                    self.spot_finished.emit({"mode":self.tool,"source":list(self.sample_point),"target":self.point_normalized(pos,True),"radius":min(.2,self.radius),"strength":self.strength})
                elif self.tool=="heal":
                    self.spot_finished.emit({"mode":"smart","target":self.point_normalized(pos,True),
                                             "radius":min(.2,self.radius),"strength":self.strength})
                else:self.hint.emit("请先按住 Alt 并点击干净区域取样，再点击需要修复的位置")
            else:
                self._start_stroke(pos)
                if self.tool in ("grow", "shrink"):
                    self._press_time = time.monotonic()
                    self._hold_timer.start()
                    self._schedule_live()
        elif self._on_split(pos):
            self.drag_split = True
        else:
            self.drag_origin = pos
            self._pan_button = Qt.MouseButton.LeftButton
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position(); self.cursor_pos = pos
        over_split = self.drag_split or self._on_split(pos)
        if over_split and self.cursor().shape()!=Qt.CursorShape.SizeHorCursor:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif not over_split and self.cursor().shape()==Qt.CursorShape.SizeHorCursor:
            self.unsetCursor()
        if self._handle is not None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._move_handle(pos)
            else:
                self._cancel_gesture()
            return
        if self.points:
            if event.buttons() & Qt.MouseButton.LeftButton:
                if self._gesture_tool not in ("grow", "shrink"):  # radial keeps its centre
                    self._append_stroke_point(pos)
                if self._gesture_tool == "push":
                    self._schedule_live()
            else:
                self._cancel_gesture()
        elif self.drag_split:
            if event.buttons() & Qt.MouseButton.LeftButton:self.move_split(pos.x())
            else:self._cancel_gesture()
        elif self.drag_origin is not None:
            if event.buttons() & self._pan_button:
                self.offset += pos - self.drag_origin
                self.drag_origin = pos
                self._clamp_offset()
            else:self._cancel_gesture()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            if self._pan_button == Qt.MouseButton.MiddleButton:self._cancel_gesture();self.update()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._handle is not None:
            self._end_handle(event.position())
            return
        operation = stroke = protect = None
        if self.points and self._gesture_tool == self.tool:
            if self.tool not in ("grow", "shrink"):
                self._append_stroke_point(event.position())
            points = [list(point) for point in self.points]
            radius, strength = self._gesture_radius, self._gesture_strength
            if self.tool == "push":
                if strength > 0 and any(point != points[0] for point in points):
                    operation = {"mode": "push_path", "points": points, "radius": radius,
                                 "strength": strength, "hardness": .6}
            elif self.tool in ("grow", "shrink"):
                if strength > 0:
                    operation = {"mode": self.tool, "points": [points[0]], "radius": radius,
                                 "strength": strength, "duration": round(self._hold_seconds(), 3)}
            elif self.tool == "restore":
                if strength > 0:
                    operation = {"mode": "restore", "points": points, "radius": radius, "strength": strength}
            elif self.tool in ("protect", "unprotect"):
                protect = {"mode": "add" if self.tool == "protect" else "erase", "points": points, "radius": radius}
            else:
                stroke={"mode": self.tool, "points": [list(point) for point in self.points], "radius": self._gesture_radius}
                if self.tool not in ("add","erase"):stroke["strength"]=self._gesture_strength
                if self.tool == "hair_fill":stroke["source"]=list(self.sample_point)
        if operation is not None and operation["mode"] != "restore":
            self._update_live()  # keep showing the final shape until the render lands
        self._cancel_gesture(keep_live=operation is not None)
        self.update()
        if operation is not None:self.liquify_finished.emit(operation)
        elif protect is not None:self.protect_finished.emit(protect)
        elif stroke is not None:self.stroke_finished.emit(stroke)

    def leaveEvent(self, event):
        self.unsetCursor()
        self.cursor_pos = None; self.update()

    def mouseDoubleClickEvent(self, event):
        if self.after is None or self.tool!="pan" or event.button()!=Qt.MouseButton.LeftButton:
            return
        if self._on_split(event.position()):
            self._cancel_gesture()
            self.move_split()
            return
        if self.zoom_native:
            self.set_native(False)
            return
        self.set_zoom(1.,keep_detail=True,centre=self.point_normalized(event.position()))
