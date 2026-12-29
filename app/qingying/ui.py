from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QObject, QPoint, QPointF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFrame, QHBoxLayout, QGridLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from .canvas import LIQUIFY_TOOLS, PhotoCanvas, mask_image, rgb_image, _tiled_image
from .engine import load_document, prepare_preview, render, render_with_alpha, export_document, RenderCancelled, RenderCache
from .recipe import default_params, save_recipe, load_recipe, validate_portrait_state, PORTRAIT_SKIN_PARAMS, PORTRAIT_FACE_PARAMS, GEOMETRY_PARAMS, SKIN_TONE_PARAMS
from .styles import PORTRAIT_STYLES, FILTER_STYLES, resolve_style_params
from . import theme, shell, people, framing, engine, catalog, recipe as recipes
from .workspace import Workspace
from .hair_workspace import HairWorkspace
from . import lut_recovery
from .production import Production
from .commands import Commands
from .inspector import Inspector
from .monitor import Monitor
from .control_widgets import ParameterLabel,ParameterTrack
from . import display_color,style_cards
from .studio_theme import STYLE as STUDIO_STYLE
from .portrait_specs import EXTRA_RANGES, EXTRA_SKIN, EXTRA_FACE, EXTRA_GEOMETRY, EXTRA_BODY, SIDE_PAIRS, POSE_KEYS
from .dialogs import choice
from .portrait_features import LIP_SHADES


STYLE = STUDIO_STYLE
HAIR_PROTECT_REASON={"no_face":"没有检测到人脸","partial":"有的人脸关键点不可靠","invalid":"人脸关键点不可靠"}


class JobSignals(QObject):
    result = Signal(object, object, object)


class ScrollControl:
    def wheelEvent(self,event):
        parent=self.parentWidget()
        while parent is not None:
            if isinstance(parent,QScrollArea):
                bar=parent.verticalScrollBar()
                delta=event.pixelDelta().y() or event.angleDelta().y()/120*bar.singleStep()*QApplication.wheelScrollLines()
                bar.setValue(bar.value()-round(delta));event.accept();return
            parent=parent.parentWidget()
        event.ignore()


class ScrollComboBox(ScrollControl,QComboBox):
    pass


class ScrollSpinBox(ScrollControl,QDoubleSpinBox):
    pass


class ScrollIntegerBox(ScrollControl,QSpinBox):
    pass


class ScrollSlider(ScrollControl,ParameterTrack):
    pass


class CardColumn(QVBoxLayout):
    """Vertical layout that groups controls into rounded cards.

    ``begin_card(title)`` opens a card; later addWidget/addLayout calls land in
    it until another card starts, ``end_card()`` or ``addStretch()``.
    """
    def __init__(self, parent=None):
        super().__init__(parent); self._card = None

    def begin_card(self, title):
        frame = QFrame()
        frame.setObjectName("card")
        box = QVBoxLayout(frame)
        box.setContentsMargins(0,0,0,0)
        box.setSpacing(0)
        body=QWidget()
        inner=QVBoxLayout(body)
        inner.setContentsMargins(12,7,12,9)
        inner.setSpacing(3)
        if title:
            header=QPushButton(title)
            header.setObjectName("section")
            header.setCheckable(True)
            header.setChecked(True)
            header.setCursor(Qt.CursorShape.PointingHandCursor)
            header.setIcon(theme.icon("chevron"))
            header.setIconSize(QSize(13,13))
            header.toggled.connect(body.setVisible)
            header.toggled.connect(lambda v:header.setIcon(theme.icon("chevron" if v else "right")))
            body.section_header=header
            box.addWidget(header)
        box.addWidget(body)
        super().addWidget(frame)
        self._card=inner
        return inner

    def end_card(self):
        self._card = None

    def addWidget(self, widget, *args, **kwargs):
        if self._card is not None: return self._card.addWidget(widget, *args, **kwargs)
        return super().addWidget(widget, *args, **kwargs)

    def addLayout(self, layout, *args, **kwargs):
        if self._card is not None: return self._card.addLayout(layout, *args, **kwargs)
        return super().addLayout(layout, *args, **kwargs)

    def addStretch(self, *args):
        self._card = None
        return super().addStretch(*args)


class Job(QRunnable):
    def __init__(self, kind, fn):
        super().__init__()
        self.kind, self.fn = kind, fn
        self.signals = JobSignals()

    def run(self):
        try:
            result = self.fn()
            self.signals.result.emit(self.kind, result, None)
        except RenderCancelled:
            self.signals.result.emit(self.kind, None, ("cancelled", ""))
        except Exception as exc:
            self.signals.result.emit(self.kind, None, (str(exc), traceback.format_exc()))


class Adjustment(QWidget):
    changing = Signal(float)
    committed = Signal()

    def __init__(self, title, low=-100, high=100, step=1, parent=None, *, inline=False):
        super().__init__(parent)
        self.factor = 1 / step
        self.inline=inline
        self.compact=False
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 2, 0, 2); outer.setSpacing(0)
        self.reset_value=0. if low<=0<=high else low
        row = QHBoxLayout(); self.header=row; row.setSpacing(2)
        self.slider = ScrollSlider(Qt.Orientation.Horizontal)
        self.label = ParameterLabel(title,self.slider)
        self.label.setStyleSheet("QLabel{color:#D5D6DB;font-size:12px;font-weight:400;} QLabel:hover:enabled{color:#B8C7FF;}")
        self.label.setMinimumWidth(0)
        self.label.mouseDoubleClickEvent=lambda _:self.reset_default() if self.slider.isEnabled() else None
        row.addWidget(self.label)
        if inline:
            outer.setContentsMargins(0,0,0,0)
            row.setSpacing(8)
            self.label.setMinimumWidth(52)
        else:
            row.addStretch()
        self.number = ScrollSpinBox(); self.number.setDecimals(2 if step < 1 else 0)
        self.number.setRange(low, high); self.number.setSingleStep(step); self.number.setFixedWidth(53)
        self.number.setFixedHeight(23);self.number.setAccessibleName(title)
        self.number.setKeyboardTracking(False)
        self.number.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.number); outer.addLayout(row)
        self.slider.setFixedHeight(23 if inline else 17)
        self.slider.setAccessibleName(title)
        self.slider.mouseDoubleClickEvent=lambda _:self.reset_default()
        self.slider.setRange(round(low*self.factor), round(high*self.factor))
        if inline:
            row.insertWidget(1,self.slider,1)
        else:
            outer.addWidget(self.slider)
        self.slider.valueChanged.connect(self._slide)
        self.slider.sliderReleased.connect(self.committed)
        self.slider.actionTriggered.connect(self._queue_keyboard_commit)
        self._number_pending=False
        self.number.valueChanged.connect(self._spin)
        self.number.editingFinished.connect(self._finish_number)

    def set_compact(self,enabled):
        """Reflow the existing track. Keep narrow trims and long labels intact."""
        parent=self.parentWidget()
        if self.inline or self.compact==enabled or (parent and parent.objectName()=="sideTrim"):
            return
        outer,row=self.layout(),self.header
        if enabled:
            width=76
            if self.label.fontMetrics().horizontalAdvance(self.label.text())>width:
                return
            self._wide_label=self.label.maximumWidth()
            row.takeAt(1)  # The stretch between the name and numeric controls.
            outer.removeWidget(self.slider)
            row.insertWidget(1,self.slider,1)
            self.label.setFixedWidth(width)
        else:
            row.removeWidget(self.slider)
            row.insertStretch(1)
            outer.addWidget(self.slider)
            self.label.setMinimumWidth(0)
            self.label.setMaximumWidth(self._wide_label)
        self.compact=enabled
        row.setSpacing(4 if enabled else 2)
        self.slider.setFixedHeight(25 if enabled else 17)
        margin=1 if enabled else 2
        outer.setContentsMargins(0,margin,0,margin)

    def reset_default(self):
        self.set_value(self.reset_value)
        self.changing.emit(self.reset_value)
        self.committed.emit()

    def _queue_keyboard_commit(self,action):
        # setSliderPosition emits actionTriggered on every pointer move.
        # The drag already has its own final sliderReleased signal.
        if not self.slider.isSliderDown():
            QTimer.singleShot(0, self._keyboard_commit)

    def _keyboard_commit(self):
        if not self.slider.isSliderDown(): self.committed.emit()

    def _slide(self, value):
        self.number.blockSignals(True); self.number.setValue(value/self.factor); self.number.blockSignals(False)
        self.changing.emit(value/self.factor)

    def _spin(self, value):
        self._number_pending=True
        self.slider.blockSignals(True); self.slider.setValue(round(value*self.factor)); self.slider.blockSignals(False)
        self.changing.emit(value)

    def _finish_number(self):
        if self._number_pending:
            self._number_pending=False
            self.committed.emit()

    def set_value(self, value):
        changed=abs(float(value)-self.reset_value)>1.e-5
        if self.number.property("changed")!=changed:
            self.number.setProperty("changed",changed)
            self.number.style().unpolish(self.number)
            self.number.style().polish(self.number)
        self.slider.blockSignals(True); self.number.blockSignals(True)
        self.slider.setValue(round(value*self.factor)); self.number.setValue(value)
        self.slider.blockSignals(False); self.number.blockSignals(False)


class CurveWidget(QWidget):
    changed = Signal(object)
    committed = Signal()

    def __init__(self):
        super().__init__(); self.setFixedHeight(168)
        self.points = [[0.,0.],[.25,.25],[.5,.5],[.75,.75],[1.,1.]]
        self.active = None

    def rect_inner(self): return self.rect().adjusted(10, 10, -10, -10)

    def paintEvent(self, event):
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect_inner(); p.fillRect(r, QColor("#141416")); p.setPen(QPen(QColor("#2E2E35"), 1))
        for i in range(5):
            p.drawLine(QPointF(r.left()+r.width()*i/4, r.top()), QPointF(r.left()+r.width()*i/4, r.bottom()))
            p.drawLine(QPointF(r.left(), r.top()+r.height()*i/4), QPointF(r.right(), r.top()+r.height()*i/4))
        p.setPen(QPen(QColor("#55555E"), 1, Qt.PenStyle.DotLine)); p.drawLine(r.bottomLeft(), r.topRight())
        pts = [QPointF(r.left()+x*r.width(), r.bottom()-y*r.height()) for x,y in self.points]
        p.setPen(QPen(QColor("#F4F2EE"), 2))
        for a,b in zip(pts,pts[1:]): p.drawLine(a,b)
        p.setBrush(QColor("#99ACFF"))
        for pt in pts: p.drawEllipse(pt, 4, 4)

    def mousePressEvent(self, event):
        r=self.rect_inner(); pos=event.position()
        self.active=min(range(len(self.points)), key=lambda i: abs(pos.x()-(r.left()+self.points[i][0]*r.width())))
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event):
        if self.active is None: return
        r=self.rect_inner(); i=self.active; y=max(0.,min(1.,(r.bottom()-event.position().y())/r.height()))
        lo=self.points[i-1][1] if i>0 else 0.; hi=self.points[i+1][1] if i<len(self.points)-1 else 1.
        self.points[i][1]=max(lo,min(hi,y)); self.changed.emit(copy.deepcopy(self.points)); self.update()

    def mouseReleaseEvent(self,event): self.active=None; self.committed.emit()


class Histogram(QWidget):
    def __init__(self):
        super().__init__(); self.setFixedHeight(70); self.data=None

    def set_rgb(self, rgb):
        arr = np.clip(rgb[::max(1,rgb.shape[0]//180), ::max(1,rgb.shape[1]//250)], 0, 1)
        self.data=[np.histogram(arr[...,i],bins=128,range=(0,1))[0] for i in range(3)]; self.update()

    def paintEvent(self,event):
        p=QPainter(self); p.fillRect(self.rect(),QColor("#141416"))
        if self.data is None:return
        ymax=max(float(np.percentile(d,98)) for d in self.data)+1
        for data,color in zip(self.data,["#c68481","#7fbc9f","#83a6d1"]):
            p.setPen(QPen(QColor(color),1))
            prev=None
            for i,v in enumerate(data):
                pt=QPointF(i*self.width()/127,self.height()-min(v/ymax,1)*self.height())
                if prev is not None:p.drawLine(prev,pt)
                prev=pt


class MainWindow(Workspace, Production, Commands, Inspector, Monitor, HairWorkspace, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Silverlay")
        self.resize(1520, 950); self.setMinimumSize(900, 420); self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        self._single_drop=False
        self.doc = self.preview = self.fast_preview = None
        self.original_cache = {}; self.mask_cache = {}; self.render_tier = None
        from .preview_cache import PreviewCache
        self.render_cache=PreviewCache()
        self._native_view=None
        self._want_native=False
        self.native_cache_hits=0
        self.geometry_preview_cache=OrderedDict()
        self.display_revision = -1; self.last_edit_time = 0.
        self._proof_revision = None
        self.params = default_params()
        self.portrait = validate_portrait_state(None)
        self.faces=[];self.card_lists={}
        self.thumbnail_cache=OrderedDict();self.thumbnail_errors={};self.thumbnail_context=None
        self.thumbnail_generation=0;self.thumbnail_job=None;self.thumbnail_requests=[]
        self.thumbnail_proxy=None;self.thumbnails_active=False;self.thumbnail_closing=False
        self.thumbnail_pool=QThreadPool(self);self.thumbnail_pool.setMaxThreadCount(1)
        self.thumbnail_timer=QTimer(self);self.thumbnail_timer.setSingleShot(True)
        self.thumbnail_timer.timeout.connect(self._start_thumbnail)
        self.histories = {}; self.history = []; self.history_index = -1
        self.states = {}; self.paths = []; self.current_path = None; self.recipe_path = None
        self.saved_signature = None
        self.revision = 0; self.needs_render = False; self.active_job = None; self.jobs = []
        self.pool = QThreadPool(self); self.pool.setMaxThreadCount(1)
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(110)
        self.timer.timeout.connect(self._render_ready)
        self.refine_timer = QTimer(self); self.refine_timer.setSingleShot(True); self.refine_timer.setInterval(40)
        self.refine_timer.timeout.connect(self._refine_preview)
        self.controls = {};self.quick_controls={};self.subnav_buttons={}; self.syncing = False
        self.setup_workspace()
        self.trim_buttons={};self.control_pages={};self.analysis_error=""
        self._drag_session=None
        self._build_ui(); self.setup_monitor(); self.install_keys(); self._sync_controls()
        for item in self.findChildren(Adjustment):
            item.slider.sliderPressed.connect(self._start_drag)
            item.slider.sliderReleased.connect(self._stop_drag)
        self.statusBar().showMessage("准备就绪 · 本地处理，原图不变")

    def _build_ui(self):
        shell.build(self)
        quick=self._tab("肤质")
        self.mask_check=QCheckBox("显示皮肤蒙版")
        self.mask_check.toggled.connect(self._mask_toggle)
        quick.addWidget(self.mask_check)
        skin,eyearea,bodypage=self._subpages(quick,["肤质肤色","眼周与纹理","身体"])
        self._section(skin,"磨皮与质感")
        for key,title in [("skin_smooth","柔滑磨皮"),("skin_detail","保留皮肤质感"),("skin_shine","去油光"),("skin_uniform","均匀肤色"),("skin_blemish","减淡细小瑕疵"),("skin_brighten","皮肤提亮"),("skin_redness","减淡泛红"),("skin_yellow","去黄气")]:self._add_control(skin,key,title,0,100)
        self._section(skin,"肤色")
        self._add_control(skin,"skin_tone","冷  ←  肤色冷暖  →  暖",-100,100);self.controls["skin_tone"].slider.setObjectName("warm")
        self.body_sync_check=QCheckBox("身体跟随脸部提亮与冷暖")
        self.body_sync_check.setToolTip("脖子、耳朵、手臂等跟随脸部的提亮与冷暖，避免脸和身体色差。\n只作用于当前人脸所属的人物；可勾选“显示皮肤作用范围”检查。")
        self.body_sync_check.clicked.connect(lambda value:self._choice_param("body_skin_sync",bool(value)));skin.addWidget(self.body_sync_check)
        note=QLabel("保留皮肤质感越高，保留的纹理越多；它不增加磨皮力度。");note.setWordWrap(True);skin.addWidget(note)
        for k,t in [("under_eye","淡化黑眼圈"),("skin_wrinkles","淡化细纹"),("nasolabial","淡化法令纹阴影")]:self._add_control(eyearea,k,t,0,100)
        self.extra_group(skin,"瑕疵分区")
        self.extra_group(skin,"肤质光影")
        self.extra_group(skin,"面部布光")
        self.extra_group(eyearea,"局部淡纹")
        self.extra_group(bodypage,"身体肤质")
        quick.addStretch()
        self._build_hair()
        style_root=self._tab("智能精修")
        styles,filters=self.build_auto(style_root)
        self.portrait_mode=ScrollComboBox()
        for label,value in [("无妆美颜 · 肤质与五官","neutral"),("女性人像 · 按风格搭配妆感","female"),("男性人像 · 肤质、眼神与轮廓","male")]:self.portrait_mode.addItem(label,value)
        self.portrait_mode.activated.connect(lambda _:self._choice_param("portrait_mode",self.portrait_mode.currentData()));styles.addWidget(self.portrait_mode)
        self.style_description=QLabel("选择你想要的人像感觉");self.style_description.setWordWrap(True);styles.addWidget(self.style_description)
        self._style_cards(styles,"portrait",PORTRAIT_STYLES)
        self.style_effects=QLabel("选择方案后，这里显示实际叠加的肤质与五官调整。");self.style_effects.setWordWrap(True);styles.addWidget(self.style_effects)
        self._add_control(styles,"portrait_style_amount","整套美颜强度",0,100)
        styles.addWidget(self._button("关闭一键美颜",lambda:self._select_style("portrait","none")))
        film_page=self.film_presets_layout
        self.film_note=shell.label("保留人像精修和手动调色，替换创意滤镜。","muted")
        film_page.addWidget(self.film_note)
        self._style_cards(film_page,"film",self._style_catalog("film"))
        self.smart_film_presets=self._film_preset_combo(film_page)
        self.smart_film_strength=Adjustment("胶片混合强度",0,100)
        self.smart_film_strength.setToolTip(self.film_note.text())
        self.smart_film_strength.slider.key="film_amount"
        self.smart_film_strength.reset_value=default_params()["film_amount"]
        self.smart_film_strength.changing.connect(lambda value:self._param("film_amount",value))
        self.smart_film_strength.committed.connect(self.commit)
        self.extra_controls=getattr(self,"extra_controls",[])+[("film_amount",self.smart_film_strength)]
        film_page.addWidget(self.smart_film_strength)
        actions,row=shell.box("panelbar",gap=6)
        self.film_review=shell.button("放大试片",self._review_film,"compare","normal",
                                      "放大比较两款胶片，确认后才应用")
        row.addWidget(self.film_review,1)
        self.film_details=shell.button("冲印参数",self._show_film_details,"tune","normal")
        row.addWidget(self.film_details,1)
        self.film_off=shell.button("关闭胶片",lambda:self._choice_param("film_enabled",False),style="normal")
        row.addWidget(self.film_off,1)
        film_page.addWidget(actions)
        styles=filters
        self._section(styles,"数字创意滤镜")
        self.filter_category=ScrollComboBox();self.filter_category.addItem("全部滤镜")
        self.filter_category.addItems(list(dict.fromkeys(v["category"] for k,v in FILTER_STYLES.items() if k!="none")))
        self.filter_category.currentTextChanged.connect(self._filter_cards);styles.addWidget(self.filter_category)
        self._style_cards(styles,"filter",FILTER_STYLES)
        self._add_control(styles,"filter_amount","滤镜强度",0,100)
        styles.addWidget(self._button("关闭滤镜",lambda:self._select_style("filter","none")))
        self.thumbnail_status=QLabel("打开照片后自动预览整张照片");self.thumbnail_status.setWordWrap(True)
        self.thumbnail_status.setObjectName("hint")
        self.thumbnail_status.hide()
        style_root.addWidget(self.thumbnail_status);style_root.addStretch()
        self.tabs.widget(2).verticalScrollBar().valueChanged.connect(self._schedule_thumbnails)
        basic=self._tab("光线"); self._section(basic,"基础调整")
        self._add_control(basic,"exposure","曝光 · EV",-3,3,.05)
        for key,title in [("contrast","对比度"),("highlights","高光"),("shadows","阴影"),("whites","白色色阶"),("blacks","黑色色阶")]: self._add_control(basic,key,title)
        self._add_control(basic,"highlight_rolloff","高光滚降",0,100)
        self.build_optics(basic)
        self._section(basic,"清晰度与氛围")
        self._add_control(basic,"clarity","清晰度")
        self._add_control(basic,"dehaze","去雾")
        self._add_control(basic,"texture","纹理")
        self._add_control(basic,"vignette","暗角",0,100)
        self._section(basic,"降噪与锐化")
        for k,t in (("denoise_luma","明度降噪"),("denoise_chroma","色彩降噪"),("sharpness","锐化"),("sharp_mask","锐化蒙版")):
            self._add_control(basic,k,t,0,100)
        self.controls["sharp_mask"].setToolTip("锐化的边缘限制。先提升锐化，再调蒙版以保护平坦区域。")
        basic.addWidget(shell.button("切到 100% 检查细节",lambda:self.canvas.set_native(True),"zoom","normal"))
        self.build_scene(basic)
        basic.addStretch()
        color=self._tab("色彩")
        self._section(color,"白平衡")
        self.build_white_balance(color)
        self._add_control(color,"temperature","色温  冷 ← → 暖",step=.1)
        self._add_control(color,"tint","色调  绿 ← → 洋红",step=.1)
        for key in ("temperature","tint"):
            self.controls[key].number.setDecimals(1)
        self._add_control(color,"vibrance","自然饱和度"); self._add_control(color,"saturation","饱和度")
        self._section(color,"曲线 · 拖动控制点")
        self.curve_band=choice(zip(("curve",*recipes.CHANNELS),("RGB 主曲线","红色通道","绿色通道","蓝色通道")))
        self.curve_band.currentIndexChanged.connect(self.sync_curve)
        color.addWidget(self.curve_band)
        self.curve=CurveWidget(); color.addWidget(self.curve); self.curve.changed.connect(lambda v:self._param(self.curve_band.currentData(),v)); self.curve.committed.connect(self.commit)
        color.addWidget(self._button("重置曲线",self._reset_curve))
        self._section(color,"HSL · 分色调整")
        self.hsl_select=ScrollComboBox(); self.hsl_names=["red","orange","yellow","green","aqua","blue","purple","magenta"]
        self.hsl_select.addItems(["红色","橙色 / 肤色","黄色","绿色","青色","蓝色","紫色","洋红"]); self.hsl_select.currentIndexChanged.connect(self._sync_hsl); color.addWidget(self.hsl_select)
        self.hsl_controls={}
        for key,title in [("h","色相"),("s","饱和度"),("l","明亮度")]:
            control=Adjustment(title); self.hsl_controls[key]=control; color.addWidget(control)
            control.changing.connect(lambda value,k=key:self._hsl(k,value)); control.committed.connect(self.commit)
        self.build_color_extras(color)
        self._region_cards(color,with_background=True)
        self._section(color,"LUT · sRGB .cube")
        self.lut_label=QLabel("尚未加载"); self.lut_label.setWordWrap(True); self.lut_label.setStyleSheet("color:#7e8d9c;font-size:11px;"); color.addWidget(self.lut_label)
        lr=QHBoxLayout(); self.lut_load=self._button("加载 LUT",self._load_lut); lr.addWidget(self.lut_load); lr.addWidget(self._button("移除",self._remove_lut)); color.addLayout(lr)
        self._add_control(color,"lut_amount","LUT 强度",0,100); color.addStretch()
        portrait=self._tab("五官")
        self.geometry_style_note=QLabel("滑杆显示实际调整值，可直接精细调整。");self.geometry_style_note.setWordWrap(True);portrait.addWidget(self.geometry_style_note)
        shape,features,makeup,bodyshape=self._subpages(portrait,["脸型","眼鼻唇","妆容","体型"])
        def view_direction(name):
            self.tabs.setCurrentIndex(2)
            self.change_direction_tab(name)
        shape.addWidget(shell.button("选择脸型预设",lambda:view_direction("shape"),"features","normal"))
        makeup.addWidget(shell.button("选择妆容预设",lambda:view_direction("makeup"),"auto","normal"))
        self.lip_color=ScrollComboBox()
        from .portrait_features import LIP_SHADES
        for label,value in [("保留原唇色","original"),*[(f"色号 · {name}",sid) for sid,name in LIP_SHADES],("旧版 · 随风格搭配","auto"),("自定义（色相/浓度）","custom")]:self.lip_color.addItem(label,value)
        self.lip_color.activated.connect(lambda _:self._choice_param("lip_color",self.lip_color.currentData()))
        self._section(makeup,"口红色号")
        self.lip_shade_name=QLabel();self.lip_shade_name.setObjectName("muted");makeup.addWidget(self.lip_shade_name)
        grid=QGridLayout();grid.setSpacing(4);self.lip_swatches={}
        for i,(sid,name) in enumerate([("original","原唇色"),*LIP_SHADES]):
            b=QToolButton();b.setObjectName("swatch");b.setText(name);b.setToolTip(name);b.setCheckable(True);b.setAutoRaise(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon);b.setIconSize(QSize(38,38));b.setFixedSize(46,57)
            b.setStyleSheet(f"QToolButton{{border:0;background:transparent;color:{theme.TEXT_3};font-size:11px;}}QToolButton:checked{{color:{theme.TEXT};}}")
            b.clicked.connect(lambda checked=False,v=sid:self._choice_param("lip_color",v))
            self.lip_swatches[sid]=b;grid.addWidget(b,i//5,i%5)
        makeup.addLayout(grid);makeup.addWidget(self.lip_color)
        self._add_control(makeup,"lip_hue","自定唇色色相",0,360)
        self._add_control(makeup,"lip_chroma","自定唇色浓度",0,50)
        for k,t in [("lip_tint","口红浓度"),("lip_brighten","唇部提亮"),("lip_saturation","原唇色增艳")]:self._add_control(makeup,k,t,0,100)
        from .portrait_specs import EYE_MAKEUP,EXTRA_LABELS
        self._section(makeup,"眼妆与眉形")
        for key in EYE_MAKEUP:
            self._add_control(makeup,key,EXTRA_LABELS[key],*EXTRA_RANGES[key])
        self._section(makeup,"腮红与眉")
        for k,t in [("blush","粉嫩腮红"),("brow_define","眉毛清晰")]:self._add_control(makeup,k,t,0,100)
        self._section(features,"眼神与牙齿")
        for k,t in [("eye_brighten","眼部明亮"),("eye_detail","眼神清晰"),("teeth_whiten","牙齿美白")]:self._add_control(features,k,t,0,100)
        self._add_control(shape,"face_slim","瘦脸",0,100)
        self._add_control(shape,"face_length","脸部长度")
        for k,t in [("face_width","脸部宽度"),("jaw_width","下颌宽度"),("chin_length","下巴长度"),("forehead_height","额头高度")]:self._add_control(shape,k,t)
        self._section(features,"五官比例")
        for k,t in [("eye_size","眼睛大小"),("eye_spacing","眼间距"),("eye_tilt","眼角倾斜"),("nose_width","鼻翼宽度"),("nose_length","鼻子长度"),("mouth_width","嘴部宽度"),("lip_size","嘴唇厚度")]:self._add_control(features,k,t)
        self.extra_group(features,"眼睛增强")
        self.extra_group(shape,"轮廓精调")
        self.extra_group(features,"眉眼形态")
        self.extra_group(features,"鼻唇形态")
        self.extra_group(bodyshape,"身体形态")
        portrait.addStretch()
        retouch=self._tab("局部")
        self.build_masks(retouch)
        self._section(retouch,"画笔与修复")
        self.brush_mode=ScrollComboBox(); self.brush_mode.addItems(["移动照片","添加皮肤区域","擦除皮肤区域","智能修复 · 单击或 Alt 取样","仿制图章 · Alt 取样","局部加光","局部压暗","局部增艳","局部柔化","液化 · 推拉","液化 · 膨胀","液化 · 收缩","描出发际线","去碎发","填充发缝 · Alt 取样","液化 · 还原","液化 · 保护","液化 · 擦除保护","头发 · 擦回原有发丝"]); self.brush_mode.currentIndexChanged.connect(self._brush_mode); retouch.addWidget(self.brush_mode)
        # Keep stable tool indices for the dedicated hair-page buttons, while
        # removing duplicate mouse and keyboard entries from local retouching.
        for index in (9,10,11,12,13,14,15,16,17,18):
            self.brush_mode.view().setRowHidden(index,True)
            self.brush_mode.model().item(index).setEnabled(False)
        self.brush_size=Adjustment("画笔半径 · 图宽 %",.2,15,.1); self.brush_size.set_value(2.5); self.brush_size.changing.connect(lambda _:self._update_brush_settings()); retouch.addWidget(self.brush_size)
        self.brush_strength=Adjustment("画笔力度",0,100);self.brush_strength.set_value(70);self.brush_strength.changing.connect(lambda _:self._update_brush_settings());retouch.addWidget(self.brush_strength)
        self.retouch_hint=QLabel("选择工具后在照片上操作。修复与图章：按住 Alt 点击干净位置取样，再点击瑕疵。所有操作支持撤销。");self.retouch_hint.setWordWrap(True);retouch.addWidget(self.retouch_hint)
        self.build_spot_controls(retouch)
        self._section(retouch,"清理记录")
        retouch.addWidget(self._button("清除蒙版画笔",self._clear_strokes))
        retouch.addWidget(self._button("清除修复点与局部修饰",lambda:self._clear_manual(("spots","local_strokes"))))
        retouch.addWidget(self._button("清除手动液化",lambda:self._clear_manual(("liquify",))))
        retouch.addStretch()
        self.film_layout=self._tab("胶片")
        self._build_film_ui(self.film_layout)
        liquify=self._tab("液化");self._section(liquify,"工具")
        self.liquify_buttons={}
        box=QWidget();box.setObjectName("segbox");grid=QGridLayout(box);grid.setContentsMargins(3,3,3,3);grid.setSpacing(2)
        for index,label,r,c in [(9,"推拉",0,0),(15,"还原",0,1),(16,"保护",0,2),(10,"膨胀",1,0),(11,"收缩",1,1),(17,"擦保护",1,2)]:
            button=self._button(label,lambda checked=False,i=index:self.brush_mode.setCurrentIndex(i));button.setCheckable(True);button.setObjectName("seg")
            self.liquify_buttons[index]=button;grid.addWidget(button,r,c)
        liquify.addWidget(box)
        self.liquify_hint=QLabel(self.LIQUIFY_HINTS[0]);self.liquify_hint.setWordWrap(True);self.liquify_hint.setObjectName("muted");liquify.addWidget(self.liquify_hint)
        self._section(liquify,"画笔")
        self.liquify_size=Adjustment("大小 · 图宽 %",.2,15,.1);self.liquify_size.set_value(2.5)
        self.liquify_size.changing.connect(lambda _:self._update_brush_settings());liquify.addWidget(self.liquify_size)
        self.liquify_strength=Adjustment("力度",0,100);self.liquify_strength.set_value(35)
        self.liquify_strength.changing.connect(lambda _:self._update_brush_settings());liquify.addWidget(self.liquify_strength)
        self._section(liquify,"记录")
        self.liquify_count=QLabel("");self.liquify_count.setObjectName("muted");liquify.addWidget(self.liquify_count)
        liquify.addWidget(self._button("清除手动液化",lambda:self._clear_manual(("liquify",))))
        liquify.addWidget(self._button("清除保护区",lambda:self._clear_manual(("liquify_protect",))))
        liquify.addWidget(self._button("完成液化",lambda:self.brush_mode.setCurrentIndex(0)))
        liquify.addStretch()
        self.tabs.currentChanged.connect(self._tab_changed)
        self.tabs.setCurrentIndex(2)

    def _button(self,text,fn):
        b=QPushButton(text); b.clicked.connect(fn); return b

    MODE_TEXT={2:("一键","选一个起点，再细调"),0:("肤质","磨皮 · 肤色 · 身体跟随"),5:("五官","脸型 · 眼鼻唇 · 口红色号"),
               1:("头发","发缝 · 碎发 · 发际线"),3:("光线","曝光 · 高光阴影 · 质感"),4:("色彩","白平衡 · 曲线 · HSL · LUT"),
               6:("局部","修复 · 仿制 · 局部画笔"),8:("液化","推拉 · 膨胀收缩 · 还原 · 保护区"),7:("胶片","你的胶片与颗粒，独立于人像精修")}

    LIQUIFY_HINTS={0:"选一个工具开始。中键拖动画面，滚轮缩放，做错了就撤销。",
                   9:"按住拖动，边拖边看效果；松开才算一笔。",
                   10:"按住不动，按得越久越鼓；点一下是轻微一下。",
                   11:"按住不动，按得越久越收；点一下是轻微一下。",
                   15:"在推过头的地方涂抹，慢慢变回原样。只还原手动液化，不动五官滑块。",
                   16:"把不想被带歪的地方涂红（比如门框、手臂旁的背景），推拉时它不会动。",
                   17:"擦掉多涂的保护区。"}

    def _adjustment_density(self):
        panel=self.tabs.currentWidget()
        if self.tabs.currentIndex()==2 or panel is None:
            return
        enabled=self.density_button.isChecked()
        if panel.property("compact")==enabled:
            return
        panel.setProperty("compact",enabled)
        controls=panel.findChildren(Adjustment)
        bar=panel.verticalScrollBar()
        anchor=None
        if bar.value():
            visible=[c for c in controls if c.isVisible() and c.visibleRegion().boundingRect().height()]
            anchor=min(visible,key=lambda c:c.mapTo(panel.viewport(),QPoint()).y(),default=None)
        if anchor:
            offset=anchor.mapTo(panel.viewport(),QPoint()).y()
            def preserve_position(*_):
                if panel==self.tabs.currentWidget() and anchor.isVisible() and panel.property("compact")==enabled:
                    bar.setValue(anchor.mapTo(panel.widget(),QPoint()).y()-offset)
            # Nested cards finish laying out several events after a click.
            # A zero-delay timer still sees the old widget positions.
            bar.rangeChanged.connect(preserve_position,Qt.ConnectionType.SingleShotConnection)
        for c in controls:
            c.set_compact(enabled)

    def _tab_changed(self,index):
        if self._drag_session is not None:
            self._stop_drag()
        self.set_focus_view(False)
        self.density_button.setVisible(index!=2)
        self._adjustment_density()
        for i,button in self.nav_buttons.items():button.setChecked(i==index)
        if index in self.nav_buttons:
            self.tool_rail.ensureWidgetVisible(self.nav_buttons[index],0,4)
        title,hint=self.MODE_TEXT.get(index,("",""));self.mode_title.setText(title);self.mode_hint.setText(hint)
        if index!=1 and self.canvas.tool in ("hairline","hair_cleanup","hair_fill","hair_restore"):
            self.brush_mode.setCurrentIndex(0)
        elif index!=8 and self.canvas.tool in LIQUIFY_TOOLS:
            self.brush_mode.setCurrentIndex(0)
        elif index!=6 and self.canvas.tool not in ("pan","hairline","hair_cleanup","hair_fill","hair_restore",*LIQUIFY_TOOLS):
            self.brush_mode.setCurrentIndex(0)
        self.canvas.show_protect=index==8;self.canvas.update()
        self._hair_guide_toggle()
        self._sync_hair()
        self._display_tools()
        self._workspace_chrome()
        self.sync_tool_buttons()
        self.thumbnails_active=index==2 and self.workspace_stack.currentIndex()==1
        self._auto_configure()
        if self.thumbnails_active:self._refresh_style_thumbnails()
        else:
            self.thumbnail_generation+=1;self.thumbnail_timer.stop()

    def _hair_guide_toggle(self,*_):
        self.canvas.show_hair_guide=self.tabs.currentIndex()==1 and self.hair_show.isChecked()
        self.canvas.update()

    def _update_brush_settings(self):
        if self.canvas.tool=="hairline":
            self.canvas.radius=self.hairline_radius.number.value()/100.;self.canvas.strength=1.
        elif self.canvas.tool=="hair_restore":
            self.canvas.radius=self.recover_size.number.value()*.01
            self.canvas.strength=self.recover_amount.number.value()*.01
        elif self.canvas.tool=="hair_cleanup":
            self.canvas.radius=float(np.clip(self.cleanup_size.number.value()/max(1,self.source_size()[0] if self.doc else 1800),.0001,.02))
            self.canvas.strength=1.
        elif self.canvas.tool=="hair_fill":
            self.canvas.radius=float(np.clip(self.fill_size.number.value()/max(1,self.source_size()[0] if self.doc else 1800),.0001,.02))
            self.canvas.strength=self.fill_strength.number.value()/100.
        elif self.canvas.tool in ("heal","clone"):
            self.canvas.radius=self.spot_size.number.value()/100.
            self.canvas.strength=self.spot_force.number.value()/100.
        elif self.canvas.tool in LIQUIFY_TOOLS:
            self.canvas.radius=self.liquify_size.number.value()/100.
            self.canvas.strength=self.liquify_strength.number.value()/100.
        else:
            self.canvas.radius=self.brush_size.number.value()/100.
            self.canvas.strength=self.brush_strength.number.value()/100.
        self.canvas.update()

    def _hair_radius(self,value):
        if self.syncing or self.locked():return
        if self.portrait.get("hairline"):
            self.portrait["hairline"]["radius"]=value/100.;self.request_render()
        self._update_brush_settings()

    def _clear_hairline(self):
        if self.doc is None or self.locked():return
        self.portrait["hairline"]=None;self.params["hairline_shift"]=0.
        self._sync_controls();self.commit();self.request_render()

    def _finish_hair_tool(self):
        self.brush_mode.setCurrentIndex(0);self.hair_show.setChecked(False)

    @staticmethod
    def _style_catalog(kind):
        if kind=="portrait":return PORTRAIT_STYLES
        if kind=="filter":return FILTER_STYLES
        from .film_presets import catalog
        return {v["id"]:{"name":v["name"].split(" · ")[-1],
                         "description":v["name"]+"\n"+v["description"]} for v in catalog()}

    def _style_cards(self,layout,kind,catalog):
        cards=style_cards.StyleCards(kind)
        for identifier,info in catalog.items():
            if identifier=="none":continue
            item=QListWidgetItem(self._thumbnail_icon(),info["name"]);item.setData(Qt.ItemDataRole.UserRole,identifier)
            item.setToolTip(info.get("description",""));cards.addItem(item)
        cards.itemClicked.connect(lambda item,k=kind:self._select_style(k,item.data(Qt.ItemDataRole.UserRole)))
        cards.verticalScrollBar().valueChanged.connect(self._schedule_thumbnails)
        self.card_lists[kind]=cards;layout.addWidget(cards)

    def _filter_cards(self,category):
        cards=self.card_lists["filter"]
        for i in range(cards.count()):
            item=cards.item(i);info=FILTER_STYLES[item.data(Qt.ItemDataRole.UserRole)]
            item.setHidden(category!="全部滤镜" and info["category"]!=category)
        cards.scrollToTop()
        self._apply_thumbnail_cache()
        self._schedule_thumbnails()

    def _choice_param(self,key,value):
        self._param(key,value);self.commit();self._sync_controls()

    def _set_skin_pipeline(self,checked):
        if self.syncing or self.doc is None or self.locked():return
        self.params["skin_algorithm_version"]=3 if checked else 2
        self.commit();self._sync_controls();self.request_render()

    def _apply_balanced(self):
        if self.doc is None or self.locked():return
        if not self.portrait.get("face"):
            self.detect_portrait(after=self._apply_balanced,show_mask=False);return
        from .balanced import balanced_params
        from .portrait import make_skin_mask
        from .styles import materialize_portrait_style
        self.commit()
        current=materialize_portrait_style(self.params)
        mask=make_skin_mask((self.preview.height,self.preview.width),self.portrait["face"],self.portrait.get("strokes",[]))
        proposed,_=balanced_params(self.preview,mask,self.balanced_strength.number.value(),0)
        keys=("skin_algorithm_version","skin_smooth","skin_detail","skin_brighten",
              "skin_uniform","skin_redness","skin_shine","skin_blemish","skin_wrinkles",
              "under_eye","nasolabial","eye_detail","exposure","highlights","shadows","vibrance")
        for key in keys:current[key]=proposed[key]
        self.params=current
        self._sync_controls();self.commit();self.request_render()

    def _params_for_style(self,kind,identifier):
        if kind=="film":
            from .film_presets import patch
            from .recipe import validate_params
            return validate_params({**self.params,**patch(identifier)})
        replace=kind=="portrait" and identifier!="none" and self._auto_current() and self._auto_origin
        params=self._with_current_look(self._auto_origin)[0] if replace else copy.deepcopy(self.params)
        key="portrait_style" if kind=="portrait" else "filter_style"
        amount="portrait_style_amount" if kind=="portrait" else "filter_amount"
        params[key]=identifier
        if kind=="portrait":params["portrait_style_version"]=2;params["skin_algorithm_version"]=2
        if identifier!="none" and params.get(amount,0)==0:params[amount]=100. if kind=="portrait" else 80.
        return params

    def _select_style(self,kind,identifier):
        if self.doc is None or self.locked():return
        if kind=="film":
            self._apply_film_preset(identifier)
            return
        if kind=="portrait" and identifier!="none" and not self.portrait.get("face"):
            self.detect_portrait(after=lambda:self._select_style(kind,identifier),show_mask=False);return
        self.params=self._params_for_style(kind,identifier)
        self.mask_check.setChecked(False);self.brush_mode.setCurrentIndex(0)
        self._sync_controls();self.commit();self.request_render()

    def _sync_style_effects(self):
        from .styles import portrait_style_effects
        report=portrait_style_effects(self.params)
        active=report["style_id"]!="none" and report["amount"]>0
        if not active:
            defaults=default_params()
            custom=any(self.params.get(k)!=defaults.get(k) for k in (*self.controls,"curve","hsl") if k not in self._layer_controls())
            self.style_effects.setText("自定义调整 · 继续用滑杆精细调整" if custom else "本套调整：未叠加一键美颜。")
            if custom:self.style_description.setText("自定义调整")
            self.geometry_style_note.setText("当前为自定义调整，滑杆显示实际值。" if custom else "滑杆显示实际调整值，可直接精细调整。")
            self.style_effects.setToolTip("");return
        label=f"{report['style_name']} · {report['amount']:g}%"
        if self.params.get("portrait_style_version",2)==1:label+=" · 旧版方案"
        if not self.portrait.get("face"):
            self.style_effects.setText("本套调整：尚未定位可靠人脸，五官与肤质效果未生效。")
            self.style_effects.setToolTip("")
            self.geometry_style_note.setText("当前方案 "+label+" 尚未生效，请先打开可识别人脸的照片。")
            return
        details=[item["text"] for item in report["effects"]]
        geometry=[item["text"] for item in report["effects"] if item["group"]=="五官轮廓"]
        skin=[item["text"] for item in report["effects"] if item["group"]=="肤质"]
        shown=geometry[:3]+skin[:2]
        if not shown:shown=details[:4]
        self.style_effects.setText("本套调整 · "+label+"\n"+"\n".join(shown)+("\n悬停查看全部实际参数" if len(details)>len(shown) else ""))
        self.style_effects.setToolTip("\n".join(details+report["notes"])+"\n数值为参数点，不是五官尺寸变化百分比。")
        note="已叠加" if report["geometry_changed"] else "已叠加肤质，保留五官比例"
        self.geometry_style_note.setText("当前一键方案："+label+" "+note+"。滑杆显示实际值，拖动将转为自定义调整。")

    @staticmethod
    def _layer_controls():
        return {"portrait_style_amount","filter_amount","portrait_mode","lip_color",
                "film_enabled","film_stock","film_paper","film_amount","film_exposure",
                "film_grain","film_halation","film_format_mm","body_skin_sync","grade_scope",
                "film_auto_paper","film_auto_exposure","film_print_warmth","film_print_tint","film_contrast",
                "film_leak","film_leak_seed","film_border","film_date"}

    def _materialize_style_for_edit(self,key):
        if key in self._layer_controls() or self.params["portrait_style"]=="none" or self.params["portrait_style_amount"]==0:
            return False
        from .styles import materialize_portrait_style
        self.commit()  # The previous recipe, including its manual basis and style, remains one undo away.
        self.params=materialize_portrait_style(self.params)
        return True

    @staticmethod
    def _thumbnail_icon(image=None):
        # Letterbox the whole frame; portrait photos must not be cropped to a face.
        pix=QPixmap(145,92);pix.fill(QColor("#171d24"));painter=QPainter(pix)
        if image is None:
            painter.setPen(QColor("#85939f"));painter.drawText(pix.rect(),Qt.AlignmentFlag.AlignCenter,"照片预览")
        else:
            fitted=image.scaled(145,92,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            painter.drawImage((145-fitted.width())//2,(92-fitted.height())//2,fitted)
        painter.end();return QIcon(pix)

    def _thumbnail_source(self):
        return (self.doc.path,self.doc.source_hash,self.doc.width,self.doc.height)

    @staticmethod
    def _thumbnail_digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()

    def _refresh_style_thumbnails(self):
        # Off-page edits need no card hashing, icon rebuilding, or background work.
        # Entering the page compares the current recipe with the last displayed one.
        if self.doc is None or not self.thumbnails_active or self.thumbnail_closing:return
        self._dir_dirty=True
        self._queue_directions()
        if self.direction_tab in ("full","shape","makeup") and self.portrait.get("face"):
            self.thumbnail_context=None
            self.thumbnail_generation+=1
            self.thumbnail_requests=[]
            self.thumbnail_timer.stop()
            return
        source=self._thumbnail_source()
        basis=self.params
        if self.direction_tab=="film":
            # Every film card replaces these fields. Adjusting the active
            # print cannot change the six canonical example renders.
            from .film import FILM_DEFAULTS
            basis={k:v for k,v in basis.items() if k not in FILM_DEFAULTS and k not in ("filter_style","filter_amount")}
        context=self._thumbnail_digest((source,basis,self.portrait,self.direction_tab=="film"))
        if context!=self.thumbnail_context:
            self.thumbnail_context=context;self.thumbnail_generation+=1;self.thumbnail_requests=[]
            if self.direction_tab=="film":
                self.card_lists["film"].reflow()
            self.thumbnail_eligible=time.monotonic()+.17
            state_digest=self._thumbnail_digest((source,self.portrait))
            for kind,cards in self.card_lists.items():
                # Film previews run only on the visible film page. A
                # separate quick selector never stalls portrait rendering.
                if kind=="film" and (self.direction_tab!="film" or not self.film_available):
                    continue
                if self.direction_tab=="film" and kind!="film":
                    continue
                for i in range(cards.count()):
                    item=cards.item(i);identifier=item.data(Qt.ItemDataRole.UserRole)
                    params=self._params_for_style(kind,identifier)
                    available=kind!="portrait" or bool(self.portrait.get("face"))
                    if not available:
                        # Show the current whole photo, explicitly without claiming face effects.
                        params["portrait_style"]="none"
                    key=self._thumbnail_digest((state_digest,params,available))
                    self.thumbnail_requests.append((kind,identifier,key,params,available))
                    item.setData(Qt.ItemDataRole.UserRole+1,None)
                    item.setData(style_cards.IMAGE,None)
                    item.setIcon(self._thumbnail_icon())
        self._apply_thumbnail_cache();self._schedule_thumbnails()

    def _apply_thumbnail_cache(self):
        ready=failed=count=0
        page={"classic":"portrait","filter":"filter","film":"film"}.get(self.direction_tab)
        profile=self.display_profile
        for kind,identifier,key,params,available in self.thumbnail_requests:
            cards=self.card_lists[kind]
            item=next(cards.item(i) for i in range(cards.count()) if cards.item(i).data(Qt.ItemDataRole.UserRole)==identifier)
            info=self._style_catalog(kind)[identifier]
            note="" if available else "\n未检测到可靠人脸；此图仅展示当前整张照片，未应用美颜。"
            shown=(kind==page and not item.isHidden())
            count+=int(shown)
            if key in self.thumbnail_cache:
                ready+=int(shown)
                if item.data(Qt.ItemDataRole.UserRole+1)!=key or item.data(style_cards.MONITOR)!=profile.key:
                    # Keep the LRU in sRGB and convert only the presentation copy.
                    view=display_color.preview_image(self.thumbnail_cache[key],profile)
                    item.setIcon(self._thumbnail_icon(view))
                    item.setData(style_cards.IMAGE,view)
                    item.setData(style_cards.MONITOR,profile.key)
                    item.setData(Qt.ItemDataRole.UserRole+1,key)
                item.setToolTip(info.get("description","")+note)
            elif key in self.thumbnail_errors:
                failed+=int(shown);item.setToolTip(info.get("description","")+"\n预览暂不可用："+self.thumbnail_errors[key])
            else:item.setToolTip(info.get("description","")+note+"\n整图预览待更新")
        if hasattr(self,"thumbnail_status"):
            suffix=f" · {failed} 项暂不可预览" if failed else ""
            text="胶片预览" if page=="film" else "整图预览" if page=="filter" else "经典美颜"
            self.thumbnail_status.setText(f"{text}   {ready} / {count}"+suffix)

    def _schedule_thumbnails(self,*_):
        if self.thumbnails_active and self.doc is not None and not self.thumbnail_closing:
            self.thumbnail_timer.start(8 if self.direction_tab=="film" else 40)

    def _preview_busy(self):
        # Both thumbnail workers can read these flags without touching Qt widgets.
        return (self._drag_session is not None or self.active_job is not None
                or bool(self.jobs) or self.needs_render)

    def _thumbnail_cancelled(self,generation):
        return (generation!=self.thumbnail_generation or not self.thumbnails_active or self.thumbnail_closing
                or self._preview_busy())

    def _start_thumbnail(self):
        if (not self.thumbnails_active or self.thumbnail_closing or self.doc is None or
                self.thumbnail_job is not None or self._drag_session is not None):return
        # The six canonical stocks do not depend on the active print strength.
        # Start them as soon as the main image settles, without the background
        # grid's half-second inactivity threshold. A gesture still preempts them.
        film=self.direction_tab=="film"
        now=time.monotonic()
        defer=not film and (now-self.last_edit_time<.5 or now<getattr(self,"thumbnail_eligible",0))
        if (self.active_job is not None or self.jobs or self.needs_render or self.timer.isActive()
                or self.refine_timer.isActive() or defer):
            self.thumbnail_timer.start(40 if film else 80);return
        self.thumbnail_timer.stop()
        candidates=[];outer=self.tabs.widget(2).viewport()
        for order,request in enumerate(self.thumbnail_requests):
            kind,identifier,key,params,available=request
            if key in self.thumbnail_cache or key in self.thumbnail_errors:continue
            cards=self.card_lists[kind]
            item=next(cards.item(i) for i in range(cards.count()) if cards.item(i).data(Qt.ItemDataRole.UserRole)==identifier)
            if item.isHidden():continue
            rect=cards.visualItemRect(item).intersected(cards.viewport().rect())
            in_list=not rect.isEmpty()
            mapped=rect.translated(cards.viewport().mapTo(outer,rect.topLeft())-rect.topLeft())
            # A sliver at the viewport edge is not "visible": require a third of the card.
            shown=mapped.intersected(outer.rect())
            visible=(cards.isVisibleTo(outer) and in_list and not shown.isEmpty()
                     and shown.height()*3>=max(1,cards.visualItemRect(item).height()))
            page={"classic":"portrait","filter":"filter","film":"film"}.get(self.direction_tab)
            if page:
                priority=0 if visible else 1 if kind==page else 2
                if film and visible and item.data(style_cards.APPLIED):
                    priority=-1
            else:
                priority=0 if kind=="filter" else 1
            candidates.append((priority,order,request))
        if not candidates:return
        _,_,request=min(candidates,key=lambda row:row[:2]);kind,identifier,key,params,available=request
        generation=self.thumbnail_generation;source=self._thumbnail_source()
        base=self.fast_preview or self.doc;state=copy.deepcopy(self.portrait)
        proxy=self.thumbnail_proxy[1] if self.thumbnail_proxy and self.thumbnail_proxy[0]==source else None
        def work():
            if self._thumbnail_cancelled(generation):raise RenderCancelled()
            doc=proxy if proxy is not None else prepare_preview(base,320)
            rgb,alpha=render_with_alpha(doc,params,portrait_state=state,cancel_check=lambda:self._thumbnail_cancelled(generation))
            if self._thumbnail_cancelled(generation):raise RenderCancelled()
            return doc,rgb_image(rgb,alpha)
        job=Job("thumbnail",work);self.thumbnail_job=(job,generation,key,source)
        job.signals.result.connect(self._thumbnail_finished);self.thumbnail_pool.start(job)

    def _thumbnail_finished(self,kind,result,error):
        job,generation,key,source=self.thumbnail_job;self.thumbnail_job=None
        if (self.thumbnail_closing or generation!=self.thumbnail_generation or self.doc is None or source!=self._thumbnail_source()):
            self._schedule_thumbnails()
            return
        if error is None:
            proxy,image=result
            self.thumbnail_cache[key]=image;self.thumbnail_cache.move_to_end(key)
            while len(self.thumbnail_cache)>104:self.thumbnail_cache.popitem(last=False)
            if self.doc is not None and source==self._thumbnail_source():self.thumbnail_proxy=(source,proxy)
        elif error[0]!="cancelled":
            self.thumbnail_errors[key]=error[0]
            if len(self.thumbnail_errors)>104:self.thumbnail_errors.pop(next(iter(self.thumbnail_errors)))
        if generation==self.thumbnail_generation and self.thumbnails_active:self._apply_thumbnail_cache()
        self._schedule_thumbnails()

    def _review_film(self):
        if not self.doc or not self.film_available or self.locked() or self._drag_session is not None:
            return
        from .film_review import FilmReview
        dialog=FilmReview(self)
        try:
            if dialog.exec():
                if dialog.matches(self):
                    self._apply_film_preset(dialog.stock)
                else:
                    self.statusBar().showMessage("照片、调整或屏幕配置已变化，请重新试片。",5500)
        finally:
            dialog.deleteLater()

    def _show_film_details(self):
        self.tabs.setCurrentIndex(7)
        self.tabs.widget(7).verticalScrollBar().setValue(0)

    def _show_film_contact(self):
        self.tabs.setCurrentIndex(2)
        self.change_direction_tab("film")
        self.card_lists["film"].setFocus(Qt.FocusReason.OtherFocusReason)

    def _build_film_ui(self,layout):
        # Keep the same six choices and amount one step away from either
        # workspace. Paper and local colour scope remain separately editable.
        strip,row=shell.box("panelbar",gap=5)
        self.film_presets_combo=self._film_preset_combo(row)
        self.film_presets_combo.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        row.setStretch(0,1)
        self.film_contact=shell.button("预览六款",self._show_film_contact,"film","normal",
                                       "在当前照片上并排预览六款胶片")
        row.addWidget(self.film_contact)
        layout.addWidget(strip)
        self._section(layout,"胶卷与相纸")
        self.film_available=False
        self.direct_stocks=set()
        self.film_backend_text=""
        self.film_check=QCheckBox("启用胶片模拟");self.film_check.clicked.connect(lambda value:self._choice_param("film_enabled",value));layout.addWidget(self.film_check)
        self._add_control(layout,"film_amount","胶片混合强度",0,100)
        self.film_stock=ScrollComboBox();self.film_paper=ScrollComboBox();self.film_papers_for={}
        try:
            from .film import list_profiles
            profiles=list_profiles()
            from .film import engine_info
            self.film_backend_text="本地胶片  ·  "+engine_info()["backend"].upper()
            self.film_available=True
            self.direct_stocks={f["id"] for f in profiles["films"] if f.get("type")=="positive"}
            groups=[("柯达负片",lambda i:i.startswith("kodak_") and "vision3" not in i and i not in ("kodak_ektachrome_100","kodak_kodachrome_64")),
                    ("富士负片",lambda i:i.startswith("fujifilm_") and i not in ("fujifilm_provia_100f","fujifilm_velvia_100")),
                    ("电影卷",lambda i:"vision3" in i),
                    ("反转片 · 直扫",lambda i:i in ("kodak_ektachrome_100","kodak_kodachrome_64","fujifilm_provia_100f","fujifilm_velvia_100"))]
            films=profiles["films"];used=set()
            for title,test in groups:
                rows=[f for f in films if test(f["id"])]
                if not rows:continue
                self.film_stock.addItem(f"— {title} —");self.film_stock.model().item(self.film_stock.count()-1).setEnabled(False)
                for f in rows:self.film_stock.addItem("   "+f["name"],f["id"]);used.add(f["id"]);self.film_papers_for[f["id"]]=f.get("target_print")
            for f in films:
                if f["id"] not in used:self.film_stock.addItem(f["name"],f["id"]);self.film_papers_for[f["id"]]=f.get("target_print")
            for p in profiles["papers"]:self.film_paper.addItem(p["name"],p["id"])
        except (ImportError,OSError,RuntimeError,ValueError) as exc:
            self.film_backend_text=str(exc)
            self.film_stock.addItem("本地胶片资料不可用")
            self.film_paper.addItem("未载入相纸")
            note=QLabel(self.film_backend_text);note.setWordWrap(True);layout.addWidget(note)
        layout.addWidget(self.film_stock)
        self.film_auto_paper=QCheckBox("自动配原配相纸（推荐）");self.film_auto_paper.clicked.connect(lambda value:self._choice_param("film_auto_paper",bool(value)));layout.addWidget(self.film_auto_paper)
        layout.addWidget(self.film_paper)
        self.film_auto_exposure=QCheckBox("冲印中心加权测光");self.film_auto_exposure.clicked.connect(lambda value:self._choice_param("film_auto_exposure",bool(value)));layout.addWidget(self.film_auto_exposure)
        self.film_stock.activated.connect(lambda _:self._film_selected())
        self.film_paper.activated.connect(lambda _:self._choice_param("film_paper",self.film_paper.currentData()))
        self._add_control(layout,"film_exposure","胶片曝光 · EV",-4,4,.05)
        self._region_cards(layout,with_background=False)
        self._section(layout,"冲印 · 暗房滤光与相纸反差")
        self._add_control(layout,"film_print_warmth","冷  ←  冲印冷暖  →  暖");self.controls["film_print_warmth"].slider.setObjectName("warm")
        self._add_control(layout,"film_print_tint","绿  ←  →  品红")
        self._add_control(layout,"film_contrast","输出反差")
        self._section(layout,"颗粒与光晕")
        self._add_control(layout,"film_grain","颗粒强度",0,100)
        self.grain_size=Adjustment("颗粒大小",0,100);self.grain_size.reset_value=50.;self.grain_size.changing.connect(self._grain_size);self.grain_size.committed.connect(self.commit);layout.addWidget(self.grain_size)
        self._add_control(layout,"film_halation","高光光晕",0,100)
        self._section(layout,"暗角 · 漏光 · 边框")
        vignette=Adjustment("暗角",0,100);vignette.changing.connect(lambda value:self._param("vignette",value));vignette.committed.connect(self.commit)
        self.extra_controls=getattr(self,"extra_controls",[])+[("vignette",vignette)];layout.addWidget(vignette)
        self._add_control(layout,"film_leak","漏光",0,100)
        layout.addWidget(self._button("换一种漏光",lambda:self._choice_param("film_leak_seed",float((int(self.params.get("film_leak_seed",0))+1)%100))))
        box=QWidget();box.setObjectName("segbox");row=QHBoxLayout(box);row.setContentsMargins(3,3,3,3);row.setSpacing(2);self.border_buttons=[]
        for value,label in (("none","无边框"),("white","白边"),("black","黑边"),("135","135 齿孔")):
            b=self._button(label,lambda checked=False,v=value:self._choice_param("film_border",v));b.setObjectName("seg");b.setCheckable(True);row.addWidget(b,1);self.border_buttons.append((value,b))
        layout.addWidget(box)
        self.film_date=QCheckBox("拍摄日期戳（缺失时取文件时间）");self.film_date.clicked.connect(lambda value:self._choice_param("film_date",bool(value)));layout.addWidget(self.film_date)
        note=QLabel("胶片、相纸与光学效果都在本机处理。边框与日期画在画面内，不改变照片尺寸。");note.setWordWrap(True);note.setObjectName("muted");layout.addWidget(note);layout.addStretch()

    def _film_preset_combo(self,layout):
        from .film_presets import catalog
        combo=ScrollComboBox()
        combo.addItem("选择一套真实胶片冲印方案",None)
        for item in catalog():
            combo.addItem(item["name"],item["id"])
            combo.setItemData(combo.count()-1,item["description"],Qt.ItemDataRole.ToolTipRole)
        combo.setToolTip("调用真实胶片响应；替换数字滤镜，保留原有手动调色与人像精修。")
        combo.activated.connect(lambda _:self._apply_film_preset(combo.currentData()))
        layout.addWidget(combo)
        return combo

    def _apply_film_preset(self,identifier):
        if not identifier or not self.film_available or not self.doc or self.locked():
            return
        from .film_presets import patch
        from .recipe import validate_params
        self.commit()
        self.params=validate_params({**self.params,**patch(identifier)})
        self._sync_controls()
        self.commit()
        self.request_render()

    def _film_selected(self):
        if self.locked() or not self.film_stock.currentData():return
        self.params["film_enabled"]=True
        self._choice_param("film_stock",self.film_stock.currentData())

    def _grain_size(self,value):
        # Smaller film formats show coarser grain at the same print size.
        self._param("film_format_mm",float(np.clip(36.0*2**((50.0-value)/25.0),3.,300.)))

    def _region_cards(self,layout,with_background):
        """Scope + skin protection (shared params), optionally the background card."""
        self._section(layout,"调色作用范围")
        hint=QLabel("色彩、曲线、HSL、胶片、LUT、滤镜都按这里的范围生效。人物用本地分割自动识别。");hint.setObjectName("muted");hint.setWordWrap(True);layout.addWidget(hint)
        box=QWidget();box.setObjectName("segbox");row=QHBoxLayout(box);row.setContentsMargins(3,3,3,3);row.setSpacing(2)
        group=[]
        for value,label in (("all","全图"),("background","只背景"),("subject","只人物")):
            b=self._button(label,lambda checked=False,v=value:self._choice_param("grade_scope",v));b.setObjectName("seg");b.setCheckable(True)
            row.addWidget(b,1);group.append((value,b))
        self.scope_groups=getattr(self,"scope_groups",[])+[group];layout.addWidget(box)
        control=Adjustment("保护肤色",0,100)
        control.changing.connect(lambda value:self._param("skin_protect",value));control.committed.connect(self.commit)
        if "skin_protect" in self.controls:self.extra_controls=getattr(self,"extra_controls",[])+[("skin_protect",control)]
        else:self.controls["skin_protect"]=control
        layout.addWidget(control)
        if with_background:
            self._section(layout,"背景调整 · 只动人物以外")
            self._add_control(layout,"bg_exposure","背景曝光 · EV",-2,2,.05)
            for key,title in (("bg_contrast","背景对比度"),("bg_temperature","背景色温  冷 ← → 暖"),("bg_saturation","背景饱和度")):self._add_control(layout,key,title)

    def _tab(self,name):
        content=QWidget(); layout=CardColumn(content); layout.setContentsMargins(0,3,5,10); layout.setSpacing(6)
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(content); self.tabs.addTab(scroll,name); return layout

    def _section(self,layout,text):
        if isinstance(layout,CardColumn):layout.begin_card(text);return
        label=QLabel(text); label.setObjectName("cardTitle"); label.setStyleSheet("padding-top:10px;"); layout.addWidget(label)

    def _subpages(self,layout,names,stop_tool=False):
        if isinstance(layout,CardColumn):layout.end_card()
        bar=QWidget();bar.setStyleSheet(f"border-bottom:1px solid {theme.LINE_SOFT};")
        row=QHBoxLayout(bar);row.setSpacing(2);row.setContentsMargins(0,0,0,0);layout.addWidget(bar)
        pages=[];buttons=[];layouts=[]
        def select(index):
            if stop_tool and hasattr(self,"brush_mode"):self.brush_mode.setCurrentIndex(0)
            for i,(page,button) in enumerate(zip(pages,buttons)):
                page.setVisible(i==index);button.setChecked(i==index)
        for i,name in enumerate(names):
            button=self._button(name,lambda checked=False,index=i:select(index));button.setCheckable(True)
            button.setObjectName("subtab");row.addWidget(button,1);buttons.append(button);self.subnav_buttons[name]=button
            page=QWidget();page.page_button=button;part=CardColumn(page);part.setContentsMargins(0,3,0,0);part.setSpacing(6)
            layout.addWidget(page);pages.append(page);layouts.append(part)
        select(0)
        return layouts

    def _add_control(self,layout,key,title,low=-100,high=100,step=1):
        if key in self.controls:raise KeyError("重复的调整控件 "+key)
        c=Adjustment(title,low,high,step)
        c.slider.key=key
        c.reset_value=default_params()[key]
        self.controls[key]=c
        self.control_pages[key]=self.tabs.count()-1
        layout.addWidget(c)
        c.changing.connect(lambda value,k=key:self._param(k,value))
        c.committed.connect(self.commit)
        if key in SIDE_PAIRS:
            self.add_pair(c,layout,key)
            for side in SIDE_PAIRS[key]:
                self.control_pages[side]=self.control_pages[key]

    def locked(self):
        return (self.active_job is not None and self.active_job[0].kind!="render") or any(job[0]!="render" for job in self.jobs)

    def signature(self): return json.dumps({"params":self.params,"portrait":self.portrait},sort_keys=True,ensure_ascii=False)
    def snapshot(self): return copy.deepcopy((self.params,self.portrait))
    def dirty(self): return self.doc is not None and self.signature()!=self.saved_signature

    def _param(self,key,value):
        if self.syncing or self.doc is None or self.locked():return
        materialized=self._materialize_style_for_edit(key)
        self.params[key]=value
        self._hair_changed(key,value)
        if key in ("skin_smooth","skin_detail","skin_brighten","skin_shine","skin_blemish"):self.params["skin_algorithm_version"]=3 if self.skin_v3_check.isChecked() else 2
        for mapping in (self.controls,self.quick_controls):
            if key in mapping:mapping[key].set_value(value)
        for extra_key,control in getattr(self,"extra_controls",[]):
            if extra_key==key:control.set_value(value)
        if key in recipes.GRADE_RANGES:self.refresh_wheel()
        if key in recipes.OPTICS_RANGES:self._sync_optics()
        if key=="lut_amount":self._set_lut_caption()
        if key in ("film_amount","film_exposure","film_print_warmth","film_print_tint",
                   "film_contrast","film_grain","film_halation"):
            # Both slider copies are current. Only selection and custom-film
            # labels depend on these values. Rebuilding every face control
            # here used to stall the main thread on each mouse move.
            self._sync_film_selection()
        elif materialized or key in self._layer_controls():self._sync_controls()
        else:self._sync_style_effects()
        self.request_render()

    def _hsl(self,key,value):
        if self.syncing or self.doc is None or self.locked():return
        name=self.hsl_names[self.hsl_select.currentIndex()]
        materialized=self._materialize_style_for_edit("hsl")
        self.params["hsl"][name][key]=value
        if materialized:self._sync_controls()
        else:self._sync_style_effects()
        self.request_render()

    def commit(self):
        if self.doc is None or self.syncing or not self.current_path:return
        # Recovery snapshots must not split a continuous drag into history steps.
        if (self._drag_session is not None and isinstance(self._drag_session.slider,QSlider)
                and self._drag_session.slider.isSliderDown()):
            return
        snap=self.snapshot()
        if self.history_index>=0 and self._matches_history(snap):return
        # A gesture already scheduled its newest value. A direct commit
        # (e.g. a preset applied without a slider) still needs an exact pass.
        if not self.needs_render and self._drag_session is None:
            self.refine_timer.start()
        self.history=self.history[:self.history_index+1]+[snap]
        if len(self.history)>80:self.history=self.history[-80:]
        self.history_index=len(self.history)-1
        self._remember_direction()
        if self.current_path:
            if catalog.has_edits(snap):self.edited.add(self.current_path)
            else:self.edited.discard(self.current_path)
        self._state_changed()
        if self.active_filter=="edited":self.filter_photos()
        self._history_buttons()

    def undo(self):
        if self.locked():return
        self._drag_session=None
        self.commit()
        if self.history_index>0:
            self._restore_edit(self.history_index-1)
        self._history_buttons()

    def redo(self):
        if self.locked():return
        self._drag_session=None
        if self.history_index<len(self.history)-1:
            self._restore_edit(self.history_index+1)
        self._history_buttons()

    def _history_buttons(self):
        self.undo_button.setEnabled(not self.locked() and self.history_index>0); self.redo_button.setEnabled(not self.locked() and self.history_index<len(self.history)-1)
        self._history_labels()
        self.update_title()

    def _highlight_cards(self,kind,selected):
        cards=self.card_lists[kind]
        previous=cards.blockSignals(True)
        try:
            for i in range(cards.count()):
                item=cards.item(i)
                applied=item.data(Qt.ItemDataRole.UserRole)==selected
                if item.isSelected()!=applied:
                    item.setSelected(applied)
                if item.data(style_cards.APPLIED)!=applied:
                    item.setData(style_cards.APPLIED,applied)
        finally:
            cards.blockSignals(previous)

    def _sync_controls(self):
        self.syncing=True
        state=getattr(self,"portrait",None) or {}
        self.canvas.set_protect(state.get("liquify_protect",[]))
        if hasattr(self,"liquify_count"):
            n,m=len(state.get("liquify",[])),len(state.get("liquify_protect",[]))
            self.liquify_count.setText(f"已有 {n} 笔液化 · {m} 笔保护" if n or m else "还没有手动液化")
        self.skin_v3_check.blockSignals(True)
        self.skin_v3_check.setChecked(self.params.get("skin_algorithm_version",2)==3)
        self.skin_v3_check.blockSignals(False)
        effective=resolve_style_params(self.params)
        for key,c in [*self.controls.items(),*self.quick_controls.items()]:c.set_value(effective.get(key,0))
        self.sync_curve()
        self._sync_hsl()
        self.syncing=False
        self._set_lut_caption()
        for combo,key in [(self.portrait_mode,"portrait_mode"),(self.lip_color,"lip_color"),(self.film_stock,"film_stock"),(self.film_paper,"film_paper")]:
            combo.blockSignals(True);combo.setCurrentIndex(max(0,combo.findData(self.params.get(key))));combo.blockSignals(False)
        self.film_check.blockSignals(True);self.film_check.setChecked(self.params.get("film_enabled",False));self.film_check.blockSignals(False)
        self.body_sync_check.blockSignals(True);self.body_sync_check.setChecked(self.params.get("body_skin_sync",False));self.body_sync_check.blockSignals(False)
        for check,key in ((self.film_auto_paper,"film_auto_paper"),(self.film_auto_exposure,"film_auto_exposure"),(self.film_date,"film_date")):
            check.blockSignals(True);check.setChecked(bool(self.params.get(key)));check.blockSignals(False)
        self.film_paper.setEnabled(not self.params.get("film_auto_paper"))
        for value,b in self.border_buttons:b.setChecked(self.params.get("film_border","none")==value)
        fmt=float(self.params.get("film_format_mm",36.));self.grain_size.set_value(float(np.clip(50.-25.*np.log2(max(fmt,1e-3)/36.),0,100)))
        for group in getattr(self,"scope_groups",[]):
            for value,b in group:b.setChecked(self.params.get("grade_scope","all")==value)
        effective_now=resolve_style_params(self.params)
        for key,c in getattr(self,"extra_controls",[]):c.set_value(effective_now.get(key,0))
        lip=self.params.get("lip_color","nude")
        for sid,b in self.lip_swatches.items():
            b.setChecked(sid==lip);b.setIcon(theme.swatch_icon(None if sid=="original" else theme.LIP_CHIPS[sid],sid==lip))
        names=dict([("original","原唇色"),*LIP_SHADES]);self.lip_shade_name.setText(f"当前：{names.get(lip,'旧版 / 自定义')}")
        self._highlight_cards("portrait",self.params.get("portrait_style","none"))
        self._highlight_cards("filter",self.params.get("filter_style","none"))
        style=PORTRAIT_STYLES.get(self.params.get("portrait_style"),{})
        self.style_description.setText(style.get("description","选择你想要的人像感觉"))
        self._sync_style_effects()
        face=self.portrait.get("face")
        if face:self.faces=people.photo_faces(self.portrait,self.faces)
        self._sync_face_list()
        self.face_info.setText(f"已定位主体面部 · 检测到 {face.get('face_count',1)} 张脸" if face else "尚未定位 · 也可直接用画笔添加区域")
        self.quick_face_info.setText(f"已自动定位 · {face.get('face_count',1)} 张脸" if face else ("未找到可靠面部 · 可使用局部修饰" if self.doc else "打开照片后自动识别人脸"))
        if self.portrait.get("hairline"):
            self.hairline_radius.set_value(self.portrait["hairline"]["radius"]*100)
        count=len(self.portrait.get("hair_cleanup",[]))
        self.hair_info.setText(f"已修复 {count} 笔 · 可调整体力度或撤销" if count else "还没有去碎发笔画")
        count=len(self.portrait.get("hair_fill",[]));self.fill_info.setText(f"已填充 {count} 笔 · 可调整体力度或撤销" if count else "还没有发缝填充笔画")
        if self.preview is not None and (self.portrait.get("hair_cleanup") or self.portrait.get("hair_fill")):
            from .hair_masks import hair_edit_guard
            if not hair_edit_guard((self.preview.height,self.preview.width),self.portrait)[2]:
                # Never edit without protection silently: say the strokes are off.
                text="头发笔画暂未应用：没有可靠的眉眼保护。请重新定位面部，或清除后重画并确认"
                self.hair_info.setText(text);self.fill_info.setText(text)
        self._update_brush_settings()
        has=self.doc is not None and not self.locked()
        for w in [self.save_button,self.export_button,self.sidebar,self.before_button,self.compare_button,self.fit_button,self.native_button]:w.setEnabled(has)
        self._skin_availability()
        self.sync_inspector()
        self.compare_button.setEnabled(has and self.canvas.tool=="pan")
        self._history_buttons()

    def _skin_availability(self):
        ready=bool(self.portrait.get("face") or self.portrait.get("strokes"))
        for key in ("skin_smooth","skin_detail","skin_brighten",*PORTRAIT_SKIN_PARAMS,*SKIN_TONE_PARAMS):self.controls[key].setEnabled(ready)
        self.body_sync_check.setEnabled(bool(self.portrait.get("face")))
        for key in (*PORTRAIT_FACE_PARAMS,*GEOMETRY_PARAMS):self.controls[key].setEnabled(bool(self.portrait.get("face")))
        for key,control in self.quick_controls.items():control.setEnabled(ready if key in ("skin_smooth",*PORTRAIT_SKIN_PARAMS) else bool(self.portrait.get("face")))
        for key in EXTRA_SKIN:
            self.controls[key].setEnabled(ready)
        for key in (*EXTRA_FACE,*EXTRA_GEOMETRY):
            enabled=bool(self.portrait.get("face"))
            if key in POSE_KEYS and len(self.faces)>1 and not self.params.get(key):
                enabled=False
            self.controls[key].setEnabled(enabled)
        for key in ("lip_hue","lip_chroma"):
            self.controls[key].setVisible(self.params.get("lip_color")=="custom")
        self.controls["hairline_shift"].setEnabled(bool(self.portrait.get("hairline")))
        self.controls["hair_cleanup_amount"].setEnabled(bool(self.portrait.get("hair_cleanup")))
        self.controls["hair_fill_amount"].setEnabled(bool(self.portrait.get("hair_fill")))
        self._sync_hair()

    def _sync_hsl(self,*args):
        if not hasattr(self,"hsl_controls"):return
        vals=resolve_style_params(self.params).get("hsl",{}).get(self.hsl_names[self.hsl_select.currentIndex()],{})
        for key,c in self.hsl_controls.items():c.set_value(vals.get(key,0))

    def _stash(self):
        if not self.current_path or self.doc is None:return
        self.commit()
        self.states[self.current_path]={"snapshot":self.snapshot(),"history":self.history.copy(),"history_index":self.history_index,"saved":self.saved_signature,"recipe":self.recipe_path}

    def _load_path(self,path,recipe=None,*,initial_film=None):
        if self.locked():return
        digest=self.records.get(path,{}).get("sha256","")
        stamp=self._import_stamps.get(path) if not digest else None
        pending=self._needs_relink(path)
        self._loading_path=path
        self._drag_session=None
        if self.current_path!=path:
            self.canvas.set_loading(Path(path).name)
        self._loading_recipe=recipe is not None
        self.thumbnail_generation+=1;self.thumbnail_context=None;self.thumbnail_timer.stop()
        for cards in self.card_lists.values():
            for i in range(cards.count()):
                item=cards.item(i)
                item.setIcon(self._thumbnail_icon())
                item.setData(Qt.ItemDataRole.UserRole+1,None)
                item.setData(style_cards.IMAGE,None)
        self._stash()
        # Switching cancels the pending refinement. Let the filmstrip render
        # the newly committed snapshot instead of keeping the last settled one.
        if (self.current_path and self.current_path not in self.thumbs.errors and
                self.display_revision!=self.revision):
            self.thumbs.invalidate(self.current_path)
        self.revision+=1; self.needs_render=False; self.timer.stop();self.refine_timer.stop()
        stored_snapshot=self.states.get(path,{}).get("snapshot")
        incoming=recipe["params"] if recipe else (stored_snapshot[0] if stored_snapshot else {})
        def work():
            if pending:raise ValueError(catalog.UNVERIFIED_SOURCE)
            doc=(engine.load_proxy(path,1800) if Path(path).suffix.lower() in engine.RAW_EXTENSIONS else load_document(path))
            catalog.check_source(doc,digest)
            if not catalog.matches_stamp(path,stamp):raise ValueError(catalog.UNVERIFIED_SOURCE)
            if recipe and doc.source_hash!=recipe["source"]["sha256"]:raise ValueError("原图与编辑记录的校验值不一致。请使用保存记录时的同一份原图。")
            preview=prepare_preview(doc,1800);fast=prepare_preview(doc,960)
            missing=lut_recovery.collect([(path,incoming)])
            if recipe and incoming.get("film_enabled"):
                color={k:v for k,v in incoming.items() if k.startswith("film_")}
                try:
                    render(prepare_preview(preview,240),color)
                except (ValueError,RuntimeError,OSError) as exc:
                    raise ValueError("无法读取配方引用的胶片资料，请核对文件。"+str(exc)) from exc
            original=render(preview,default_params())
            faces=[]
            problem=""
            try:
                from .batch import _detect
                faces=_detect(doc)
            except (ValueError,RuntimeError,OSError) as error:
                # A missing/cropped face must never prevent opening a photo.
                problem=str(error)
                print(f"Automatic portrait analysis: {error}",file=sys.stderr)
            return (doc,preview,fast,faces,rgb_image(original,preview.alpha),problem),missing
        def loaded(packet):
            result,missing=packet
            choice=None
            if missing:
                # Opening another recipe is a new user action, not a silent
                # replay of an earlier decision about some other document.
                choice=(lut_recovery.ask(self,missing[0]) if recipe else self._recall(path,missing[0]))
                if choice is None:
                    self._cancel_lut_load(path)
                    return
            if recipe:
                if path not in self.paths:
                    self.paths.append(path)
                    self.import_order.append(path)
                    self.records[path]=catalog.default_info()
                    if self.sort_combo.currentData()=="import":
                        self._refresh_views()
                    else:
                        self.sort_photos()
                self.clear_filters()
                self.selected={path}
                self.workspace_stack.setCurrentIndex(1)
                self.set_workspace(1)
            self.doc,self.preview,self.fast_preview,found_faces,before,self.analysis_error=result
            self._loading_path=None; self._loading_recipe=False; self.current_path=path; self.canvas.clear()
            self.canvas.set_loading(Path(path).name)
            self.active_layer=-1
            self.overlay_toggle.setChecked(False)
            self.mask_check.setChecked(False)
            self._person_key=None
            self.finish_tool()
            self._reset_direction_session()
            self._native_view=None
            self.original_cache.clear();self.mask_cache.clear();self.geometry_preview_cache.clear();self.render_cache.clear();self.render_tier=None;self.display_revision=-1
            self.original_cache[id(self.preview)]=before
            self.native_button.setChecked(False);self.fit_button.setChecked(True)
            stored=self.states.get(path)
            if stored:stored={**stored,"history":stored["history"].copy()}
            if recipe:
                self.params=copy.deepcopy(recipe["params"]); self.portrait=validate_portrait_state(recipe.get("portrait_state"))
                self.history=copy.deepcopy(stored["history"][:stored["history_index"]+1]) if stored else []
                if not self.history or self.history[-1]!=self.snapshot():self.history.append(self.snapshot())
                self.history=self.history[-80:]; self.history_index=len(self.history)-1
                self.saved_signature=self.signature(); self.recipe_path=recipe.get("_file")
            elif stored:
                self.params,self.portrait=copy.deepcopy(stored["snapshot"]); self.history=stored["history"]; self.history_index=stored["history_index"]; self.saved_signature=stored["saved"]; self.recipe_path=stored["recipe"]
            else:
                self.params=default_params(); self.portrait=validate_portrait_state(None); self.history=[self.snapshot()]; self.history_index=0; self.saved_signature=self.signature(); self.recipe_path=None
            self.faces=found_faces
            if not self.portrait.get("face") and found_faces:self.portrait["face"]=copy.deepcopy(found_faces[0])
            # Migrate legacy strokes in memory before the first preview. Otherwise
            # an already detected, unselected second face can be edited until the
            # first explicit face switch. Never rewrite the original recipe here.
            if ("hair_protect" not in self.portrait and found_faces and
                    (self.portrait.get("hair_cleanup") or self.portrait.get("hair_fill"))):
                from .hair_masks import remember_faces
                self.portrait["hair_protect"]=remember_faces(self.portrait,[*found_faces,self.portrait.get("face")])
            # Initialize the undo/save baseline after analysis.
            self._history_after_analysis()
            self.saved_signature=self.signature() if not stored or recipe else self.saved_signature
            self._unresolved_lut=None
            if choice is not None:
                self.params=self._resolved_params(path,self.params,choice)
                self.commit()
            self._sync_face_list()
            self.brush_mode.setCurrentIndex(0)
            self.mark_loaded(path,self.doc,found_faces)
            if stored and not recipe:
                self._restore_direction_step()
            if recipe:self._state_changed()
            if initial_film and not stored and not recipe and self.film_available:
                # The request belongs to this verified load only. A cancelled
                # picker or failed decode cannot affect a later photograph.
                self.tabs.setCurrentIndex(2)
                self.change_direction_tab("film")
                if initial_film!="preview":
                    self._apply_film_preset(initial_film)
                    return
            self._sync_controls()
            self.request_render()
        self.queue_job("load",work,loaded,"正在打开照片并自动定位人物…")

    def open_recipe_dialog(self):
        if self.locked():return
        path,_=QFileDialog.getOpenFileName(self,"打开编辑记录","","Silverlay 编辑记录 (*.json)")
        if path:self.open_recipe(path)

    def save_current(self):
        if self.doc is None or self.locked():return False
        self.commit()
        initial=self.recipe_path or self.current_path+".qingying.json"
        path,_=QFileDialog.getSaveFileName(self,"保存编辑记录",initial,"Silverlay 编辑记录 (*.json)")
        if not path:return False
        if not path.lower().endswith(".json"):path+=".json"
        try:
            if Path(path).resolve()==Path(self.current_path).resolve():raise ValueError("编辑记录不能覆盖原图。")
            catalog.protect_sources(path,self.paths)
            if engine.hash_file(self.doc.path)!=self.doc.source_hash:
                raise ValueError("原片已变化，不能将旧调整关联到新照片")
            save_recipe(path,self.doc,self.params,self.portrait)
            self.recipe_path=path; self.saved_signature=self.signature(); self._stash(); self._history_buttons()
            self.statusBar().showMessage("编辑记录已保存，下次打开可继续调整",7000); return True
        except Exception as exc:self.error(str(exc)); return False

    def _start_drag(self):
        from .live_preview import DragFeedback
        self._drag_session=DragFeedback(self.canvas,self.preview)
        self._drag_session.slider=self.sender()

    def _stop_drag(self):
        session,self._drag_session=self._drag_session,None
        if session and session.direction:
            if self._analyzing_direction():
                self._preview_state("正在应用精修")
            elif self.display_revision==self.revision:
                self.canvas.set_feedback(None)
                self.canvas.edit_ready=True
                self._preview_state()
                self.statusBar().clearMessage()
        self._refresh_style_thumbnails()
        if self.doc is not None and self.display_revision!=self.revision and not self.locked():
            self.timer.stop()
            self.refine_timer.stop()
            self.needs_render=True
            self._start_next()

    def _preview_state(self,message=""):
        if self.preview_marker.text()!=message:
            self.preview_marker.setText(message)
            self.preview_marker.setVisible(bool(message))

    def request_render(self):
        self._preview_state("正在更新预览")
        if (self.canvas.interaction is not None
                and self.canvas.interaction is getattr(self,"_shown_proof",None)):
            self.canvas.set_feedback(None)
        self._shown_proof=None
        self.revision+=1; self.needs_render=True
        self.canvas.edit_ready=False
        self.last_edit_time=time.monotonic()
        self.refine_timer.stop()
        if not self.timer.isActive():
            self.timer.start(8 if self._drag_session is not None else 20)
        self._history_buttons()
        if self._drag_session is None:
            self._refresh_style_thumbnails()

    def _refine_preview(self):
        if self.doc is None or self._drag_session is not None:return
        if self.active_job:
            active=self.active_job[0]
            if (active.kind=="render" and active.revision==self.revision and
                    active.native==self.canvas.uses_full_resolution):
                return
        self.needs_render=True
        self._start_next()

    def _feedback_job(self,session,revision,params,state):
        if not session.matches(self.canvas,self.preview):
            return
        plan=session.plan(params,state)
        if not plan:return
        profile,clipping=self.display_profile,self.clipping
        def cancelled():
            return (self._disposed or self._drag_session is not session or self.preview is not session.owner
                    or self.jobs or getattr(self,"_loading_path",None) is not None)
        def work():
            try:
                return session.estimate(plan,params,state,profile,clipping,cancelled)
            except RenderCancelled:
                raise
            except (OSError,ValueError,RuntimeError,MemoryError):
                # An estimate is optional. Let the exact path validate the
                # actual recipe and report any failure to the photographer.
                return None
        def show(patch):
            if (cancelled() or not session.matches(self.canvas,self.preview) or
                    profile is not self.display_profile or clipping!=self.clipping):
                return
            if patch is None:
                session.ready=False
                self.needs_render=True
                return
            # Updates within a single continuous gesture are serialized. An
            # old request cannot publish once the gesture, view or tool ends.
            if revision!=self.revision and session.plan(self.params,self.portrait)!=plan:
                return
            self.canvas.set_feedback(patch)
            self._preview_state("快速预览 · 松开后更新细节")
        return work,show,"实时调整  ·  松开后更新细节与取样"

    def _cached_mask(self,doc,state,params,force):
        effective=resolve_style_params(params)
        needed=force or any(effective.get(k) for k in ("skin_smooth","skin_brighten",*PORTRAIT_SKIN_PARAMS,*SKIN_TONE_PARAMS,*PORTRAIT_FACE_PARAMS))
        if not needed:return None
        from .portrait_pipeline import precise_mask
        key=(id(doc),precise_mask(effective),json.dumps([state.get("face"),state.get("strokes",[])],sort_keys=True))
        if key not in self.mask_cache:
            # A full camera mask alone can exceed 100 MiB.
            value=self._make_mask(doc,state,params,force)
            cost=getattr(value,"nbytes",0)
            if cost>128*1024**2:return value
            while self.mask_cache and (len(self.mask_cache)>=3 or
                    cost+sum(getattr(v,"nbytes",0) for v in self.mask_cache.values())>128*1024**2):
                del self.mask_cache[next(iter(self.mask_cache))]
            self.mask_cache[key]=value
        return self.mask_cache[key]

    def _render_ready(self): self._start_next()

    @staticmethod
    def _make_mask(doc,state,params,force=False):
        effective=resolve_style_params(params)
        if not (force or any(effective.get(k) for k in ("skin_smooth","skin_brighten",*PORTRAIT_SKIN_PARAMS,*SKIN_TONE_PARAMS,*PORTRAIT_FACE_PARAMS))):return None
        if not state.get("face") and not state.get("strokes"):return None
        from .portrait_pipeline import mask_for
        return mask_for((doc.height,doc.width),state.get("face"),state.get("strokes",[]),effective)

    def _geometry_preview(self,doc,params,state,mask,local_layer=None):
        effective=resolve_style_params(params)
        from . import geometry
        from . import hair_specs
        hair_shape=hair_specs.any_person(effective,state,hair_specs.SHAPE)
        geometry_active=geometry.has_geometry(effective,state) or hair_shape
        frame=state.get("frame")
        hairline=state.get("hairline");hair_active=bool(hairline and effective.get("hairline_shift"))
        if local_layer is not None:
            from .local_masks import weight
            mask=weight(doc,local_layer)
        elif mask is not None and (effective.get("skin_guard") or effective.get("freckle_guard") or
                effective.get("body_skin_sync") or any(effective.get(k) for k in EXTRA_BODY)):
            from .portrait import preview_skin_mask
            mask=preview_skin_mask(doc,effective,state,mask)
        lens=effective.get("lens_distortion",0.)
        if not geometry_active and not hairline and not frame and not lens:
            return None,mask_image(mask) if mask is not None else None,None
        import cv2
        scale=min(1.,900/max(doc.width,doc.height));w=max(3,round(doc.width*scale));h=max(3,round(doc.height*scale))
        key=(doc.path,doc.source_hash,doc.width,doc.height,w,h,self._thumbnail_digest({
            "face":state.get("face"),"strokes":state.get("strokes",[]),
            "geometry":[float(effective.get(k,0)) for k in (*GEOMETRY_PARAMS,*EXTRA_GEOMETRY,*hair_specs.SHAPE)],
            "hair_shape":[(r["face"],[r["params"].get(k,0.) for k in hair_specs.SHAPE])
                          for r in state.get("people",())] if hair_shape else [],
            "frame":frame,"people":geometry.geometry_key(state),"local_mask":local_layer,"lens":lens,
            "protection":[effective.get(k,0) for k in ("skin_guard","freckle_guard")],
            "others":[r["face"]["bbox"] for r in state.get("people",[])],
            "extra_body":any(effective.get(k) for k in EXTRA_BODY),
            "liquify":state.get("liquify",[]),"liquify_protect":state.get("liquify_protect",[]),"hairline":hairline,
            "hairline_shift":float(effective.get("hairline_shift",0)),"mask_present":mask is not None,
            "body_sync":bool(effective.get("body_skin_sync"))}))
        if key in self.geometry_preview_cache:
            self.geometry_preview_cache.move_to_end(key)
            coords,overlay,guide=self.geometry_preview_cache[key]
            return coords,QImage(overlay) if overlay is not None else None,QImage(guide) if guide is not None else None
        from .projection import projector,sampling_grid
        project=projector(doc,effective,state)
        warped=sampling_grid(w,h,project)
        overlay=None
        if mask is not None:
            small=cv2.resize(mask,(w,h),interpolation=cv2.INTER_AREA)
            projected,_=project(np.repeat(small[...,None],3,axis=2))
            overlay=mask_image(projected[...,0])
        guide=None
        if hairline:
            points=np.rint(np.array(hairline["points"])*[w-1,h-1]).astype(np.int32)
            guide_alpha=np.zeros((h,w),np.uint8)
            radius=max(1,round(hairline["radius"]*w))
            cv2.polylines(guide_alpha,[points],False,26,radius*2,cv2.LINE_AA)
            for point in (points[0],points[-1]):cv2.circle(guide_alpha,tuple(point),radius,26,-1,cv2.LINE_AA)
            cv2.polylines(guide_alpha,[points],False,230,2,cv2.LINE_AA)
            guide_rgb=np.empty((h,w,3),np.float32);guide_rgb[:]=[1.,.64,.32]
            guide_rgb,guide_alpha=project(guide_rgb,guide_alpha.astype(np.float32)/255.)
            guide=rgb_image(guide_rgb,guide_alpha)
        coords=np.ascontiguousarray(warped[...,:2]) if geometry_active or hair_active or frame or lens else None
        if coords is not None:coords.flags.writeable=False
        self.geometry_preview_cache[key]=(coords,overlay,guide)
        while len(self.geometry_preview_cache)>3:self.geometry_preview_cache.popitem(last=False)
        return coords,QImage(overlay) if overlay is not None else None,QImage(guide) if guide is not None else None

    def queue_job(self,kind,fn,callback,status):
        if kind=="analysis" and self.active_job is not None and self.active_job[0].kind=="render":
            # Yield the serial worker at its next cancellation checkpoint. Keep a
            # render pending even if analysis fails and restores the previous edit.
            self.revision+=1
            self.needs_render=True
        self.jobs.append((kind,fn,callback,status))
        if kind!="render":self._set_exclusive(True)
        self._start_next()

    def _portrait_proof(self,revision,owner,params,state):
        """Show a fit-only proof while the canonical render remains pending.

        The overlay never owns a mask, a histogram, a sampling target or a
        cache entry. The normal preview always replaces it, even after a
        failed proof. Avoid spending a second pass on small portraits.
        """
        draft=self.fast_preview
        canvas=self.canvas
        if (draft is None or draft is owner or owner.width*owner.height<1_300_000
                or canvas.after is None or canvas.zoom_scale is not None
                or canvas.face_bookmark is not None or self.mask_check.isChecked()
                or draft.alpha is not None or canvas.frame!=state.get("frame")
                or self._drag_session is not None):
            return
        from .live_preview import Patch
        area=(0,0,canvas.after.width(),canvas.after.height())
        profile,clipping=self.display_profile,self.clipping
        def cancelled():
            return (self._disposed or self.revision!=revision or self.preview is not owner
                    or self._want_native or bool(self.jobs))
        def work():
            try:
                if cancelled():return
                # A transient document must not enter the id-keyed mask cache.
                # prepare_preview preserves the original analysis reference.
                proof=engine.prepare_preview(draft,704)
                if proof is not draft:
                    # Only this transient overlay may omit the native
                    # strand search. The editable preview never can.
                    proof._hair_proof=True
                rgb,alpha=render_with_alpha(proof,params,portrait_state=state,cancel_check=cancelled)
                if cancelled() or alpha is not None:return
                return Patch(display_color.preview_image(rgb_image(rgb),profile,clipping),area)
            except (OSError,ValueError,RuntimeError,MemoryError):
                # Let the authoritative pass diagnose any rendering errors.
                return
        def show(patch):
            if (patch is not None and not cancelled() and canvas.zoom_scale is None
                    and self._drag_session is None and self.display_profile is profile
                    and self.clipping==clipping):
                self._shown_proof=patch
                canvas.set_feedback(patch)
                self._preview_state("快速预览 · 正在细化")
        return work,show,"正在生成快速预览…"

    def _start_next(self):
        if self.active_job is not None or self._disposed:return
        if self.jobs:
            kind,fn,callback,status=self.jobs.pop(0)
        elif self.needs_render and self.doc is not None:
            self.needs_render=False; revision=self.revision
            self.timer.stop()
            self.refine_timer.stop()
            owner=self.preview
            params,state=self.snapshot()
            session=self._drag_session
            if session is not None:
                feedback=self._feedback_job(session,revision,params,state)
                if feedback is not None:
                    self._start_worker("render",*feedback)
                    return
            self._want_native=self.canvas.uses_full_resolution
            full=self._want_native
            if self._proof_revision==revision and not full:
                self._proof_revision=None
                proof=self._portrait_proof(revision,owner,params,state)
                if proof is not None:
                    self.needs_render=True
                    self._start_worker("render",*proof)
                    return
            doc=self.doc if full else self.preview
            tier="full" if full else "preview"
            force=self.mask_check.isChecked()
            original_size=self.source_size()
            frame=state.get("frame")
            logical=framing.final_size(*original_size,frame)
            layer=copy.deepcopy(self.current_layer()) if self.overlay_toggle.isChecked() and self.tabs.currentIndex()==6 else None
            profile,clipping=self.display_profile,self.clipping
            render_cache=self.render_cache
            native_view=self._native_view if full else None
            if full:
                self.canvas.pixel_pending=True
                self.canvas.update()
            is_raw_proxy=doc.metadata.get("preview_only",False) and tier=="full"
            def cancelled():
                return (self._disposed or revision!=self.revision or self.preview is not owner
                        or self._want_native!=full)
            def fn():
                nonlocal doc
                def check():
                    if cancelled():raise RenderCancelled()
                check()
                start=time.perf_counter()
                if is_raw_proxy:
                    # A half-size sensor preview is never passed off as a native pixel.
                    doc=render_cache.promote_raw(doc,load_document)
                    check()
                from . import lut_source
                lut=lut_source.for_render(params,cancel=cancelled)
                detail_key=render_cache.display_key(doc,params,state,lut)
                frame_view=(native_view[1:] if native_view is not None and native_view[0]==detail_key
                            else None) if full else render_cache.find_view(detail_key)
                reused=frame_view is not None
                if reused:
                    before,after,small,stats=frame_view
                    mask=self._cached_mask(doc,state,params,force) if force else None
                else:
                    mask=self._cached_mask(doc,state,params,force)
                    with lut_source.use(lut):
                        edited,alpha=render_with_alpha(doc,params,portrait_mask=mask,portrait_state=state,
                                                      cancel_check=cancelled,cache=render_cache)
                    check()
                    cache_key=(id(doc),json.dumps(frame,sort_keys=True)) if frame else id(doc)
                    if cache_key not in self.original_cache:
                        cost=sum(v.sizeInBytes() for v in self.original_cache.values())+doc.height*doc.width*4
                        if len(self.original_cache)>=6 or cost>264*1024**2 or is_raw_proxy:
                            self.original_cache.clear()
                        if frame:
                            raw,raw_alpha=framing.apply(engine.linear_to_srgb(doc.rgb),doc.alpha,frame)
                            self.original_cache[cache_key]=rgb_image(raw,raw_alpha)
                            del raw,raw_alpha
                        else:
                            self.original_cache[cache_key]=_tiled_image(doc.rgb,doc.alpha,linear=True,check=check)
                    check()
                    before=self.original_cache[cache_key]
                    after=_tiled_image(edited,alpha,check=check)
                    sample=(slice(None,None,max(1,edited.shape[0]//180)),slice(None,None,max(1,edited.shape[1]//250)))
                    small=edited[sample].copy()
                    stats=display_color.clip_stats(small,alpha[sample] if alpha is not None else None)
                    del edited,alpha
                check()
                source_map,overlay,hair_guide=self._geometry_preview(doc,params,state,mask if force else None,layer)
                check()
                screen=(display_color.preview_image(before,profile),
                        display_color.preview_image(after,profile,clipping))
                check()
                return revision,before,after,overlay,logical,time.perf_counter()-start,small,source_map,hair_guide,tier,stats,screen,detail_key,reused
            def callback(result):
                rid,before,after,overlay,size,elapsed,small,source_map,hair_guide,tier,stats,screen,detail_key,reused=result
                if cancelled():return
                if is_raw_proxy:
                    render_cache.pending_raw=None
                    self.doc=doc
                    self.info_cache[self.current_path]=doc.metadata
                    size=framing.final_size(doc.width,doc.height,frame)
                if full:
                    self._native_view=(detail_key,before,after,small,stats)
                    self.native_cache_hits+=int(reused)
                elif not reused:
                    render_cache.keep_view(detail_key,before,after,small,stats)
                self.display_revision=rid;self.render_tier=tier
                self.canvas.edit_ready=rid==self.revision
                if self.canvas.edit_ready:
                    self._preview_state()
                self.canvas.radius_scale=framing.radius_factor(*original_size,frame)
                if self.canvas.face_bookmark is not None and self.canvas.frame!=frame:
                    self.canvas.inspected_person=None
                self.canvas.frame=frame
                self.canvas.source_size=original_size
                self.canvas.full_zoom_factor=max(original_size)/max(size)
                self._shown_profile=(profile.key,clipping)
                self.canvas.source_before,self.canvas.source_after=before,after
                self.canvas.precise_origin=(owner,params,state,doc)
                self._shown_proof=None
                self.canvas.set_images(*screen,size,overlay,source_map,hair_guide)
                if self.canvas.face_bookmark is not None and rid==self.revision:
                    selected_face=state.get("face")
                    if selected_face:
                        self.canvas.inspect_person(selected_face["bbox"],follow=True)
                    else:
                        self.canvas.inspect_person(None)
                self._meter_labels(stats)
                self.histogram.set_rgb(small)
                self._want_native=self.canvas.uses_full_resolution
                self.canvas.pixel_pending=self._want_native and tier!="full"
                self.zoom_label.setText(f"{self.canvas.display_scale*100:.0f}%")
                # An older fit job may finish after zooming back to 100%.
                # Confirm the requested tier against the newly visible size.
                if (rid==self.revision and self._want_native!=(tier=="full")
                        and not self.jobs and not self._disposed):
                    self.needs_render=True
                    self.refine_timer.stop()
                if rid==self.revision and self.current_path in self.records:
                    self.thumbs.edited_frame(self.current_path,after)
                self.statusBar().showMessage(f"{'原尺寸细节' if full else '清晰预览'}  ·  {elapsed:.2f} 秒    滚轮缩放  /  中键平移")
            kind="render"; status="正在更新细节，可继续调整…" if tier=="full" else "正在更新预览…"
        elif self._drag_session and self._drag_session.direction_pending:
            self._direction_drag_job(self._drag_session)
            return
        else:return
        self._start_worker(kind,fn,callback,status)

    def _start_worker(self,kind,fn,callback,status):
        self.statusBar().showMessage(status)
        job=Job(kind,fn)
        job.revision=self.revision
        job.native=self._want_native
        self.active_job=(job,callback); job.signals.result.connect(self._finished)
        if kind!="render":self._set_exclusive(True)
        self.pool.start(job)

    def _set_exclusive(self,exclusive):
        exclusive=exclusive or self.locked()
        for action in getattr(self,"actions",[]):action.setEnabled(not exclusive)
        self.canvas.setEnabled(not exclusive)
        self.welcome.setEnabled(not exclusive)
        for w in [self.open_button,self.recipe_open_button,self.filmstrip]:w.setEnabled(not exclusive)
        for w in [self.save_button,self.export_button,self.undo_button,self.redo_button]:w.setEnabled(not exclusive and self.doc is not None)
        analyzing=self._analyzing_direction()
        self.sidebar.setEnabled(self.doc is not None and (not exclusive or analyzing))
        for region in self.edit_regions:
            region.setEnabled(not analyzing)
        self.gallery.setEnabled(not exclusive)
        self.open_button.setEnabled(not exclusive)
        self.project_button.setEnabled(not exclusive)
        self.project_drop.setEnabled(not exclusive)
        for w in self.mode_buttons:w.setEnabled(not exclusive)
        if not exclusive:
            self._history_buttons()
            self._selection_ui()

    def _finished(self,kind,result,error):
        job,callback=self.active_job; self.active_job=None
        if self._disposed:return
        if kind!="render":self._set_exclusive(False)
        if kind=="load":
            self.canvas.set_loading("")
        if kind=="render" and error:
            if not self._want_native or error[0]!="cancelled":
                self.render_cache.pending_raw=None
            if job.revision!=self.revision or job.native!=self._want_native:
                error=("cancelled","")
        if error:
            message,detail=error
            if kind=="analysis":
                self.canvas.set_feedback(None)
                if self.revision==self.display_revision:
                    self.canvas.edit_ready=True
                    self._preview_state()
                self._restore_direction_step()
                self._sync_controls()
            if kind=="load":
                path=self._loading_path
                self._loading_path=None
                self.on_load_failure(path,message)
                self._start_next()
                return
            if message=="cancelled":
                if kind=="analysis":self._finish_direction()
                self._start_next();self._schedule_thumbnails();return
            self.canvas.pixel_pending=False
            self.canvas.set_feedback(None)
            if kind=="render":
                self._preview_state("预览未更新")
                if self.canvas.loading_name:
                    self.canvas.set_loading("")
            if kind=="render" and self._handle_lut_failure():
                self._start_next()
                return
            print(detail,file=sys.stderr)
            self.statusBar().showMessage("处理未完成 · "+message)
            self.error(message)
        else:
            try:callback(result)
            except Exception as exc:self.error(str(exc))
        if kind=="analysis":self._finish_direction()
        self._start_next()
        self._schedule_thumbnails()

    def detect_portrait(self,checked=False,after=None,show_mask=True):
        if self.preview is None or self.locked():return
        doc=self.preview
        def work():
            from .batch import _detect
            return _detect(doc)
        def done(faces):
            if not faces:
                self.face_info.setText("未找到可靠面部，可手动画出皮肤区域")
                self.quick_face_info.setText("这张照片未找到可靠面部。可换一张正脸照片，或在局部修饰中手动选择皮肤区域。")
                self.statusBar().showMessage("未找到可靠面部。可以用添加画笔选择皮肤区域。",8000); return
            if self.portrait.get("hair_cleanup") or self.portrait.get("hair_fill"):
                from .hair_masks import remember_faces
                try:record=remember_faces(self.portrait,[*self.faces,self.portrait.get("face"),*faces])
                except ValueError as exc:self.error(str(exc));return
                self.portrait["hair_protect"]=record
            self.analysis_error=""
            self.faces=people.photo_faces(self.portrait,faces)
            if not self.portrait.get("face"):self.portrait["face"]=copy.deepcopy(faces[0])
            self.portrait["head"]=None;self.params["head_size"]=0.;self._sync_face_list()
            self._sync_controls(); self.mask_check.setChecked(show_mask); self.commit(); self.request_render()
            if after:after()
        self.queue_job("detect",work,done,"正在本地定位面部…")

    def _stroke(self,stroke):
        if self.doc is None or self.locked():return
        if self.display_revision!=self.revision:
            self.statusBar().showMessage("正在更新画面，请待预览完成后再涂抹",4000);return
        if stroke["mode"] in ("linear","radial","mask_add","mask_erase"):
            self.layer_stroke(stroke);return
        if stroke["mode"]=="hair_restore":
            if stroke.get("strength") and self.recover_button.isEnabled():
                self._manual_record("hair_restore",{"target":self.hair_recovery_kind.currentData(),
                            **{k:stroke[k] for k in ("points","radius","strength")}})
            return
        if stroke["mode"]=="hair_fill":
            if self.params["hair_fill_amount"]==0:self.params["hair_fill_amount"]=100.
            self._manual_record("hair_fill",{k:stroke[k] for k in ("points","radius","strength","source")});return
        if stroke["mode"]=="hairline":
            candidate=copy.deepcopy(self.portrait)
            candidate["hairline"]={"points":stroke["points"],"radius":stroke["radius"]}
            try:
                candidate=validate_portrait_state(candidate)
                # Reject unusable guides before committing an edit to history.
                from .hair_geometry import apply_hairline
                probe=np.zeros((128,128,3),np.float32)
                apply_hairline(probe,candidate["hairline"],1.)
            except ValueError as exc:self.error(str(exc));return
            self.portrait=candidate;self.params["hairline_shift"]=0.
            self.brush_mode.setCurrentIndex(0);self.hair_show.setChecked(True)
            self._sync_controls();self.commit();self.request_render();return
        if stroke["mode"]=="hair_cleanup":
            if self.params["hair_cleanup_amount"]==0:self.params["hair_cleanup_amount"]=100.
            self._manual_record("hair_cleanup",{k:stroke[k] for k in ("points","radius","strength")});return
        self._manual_record("strokes" if stroke["mode"] in ("add","erase") else "local_strokes",stroke)

    def _guided_hair_review(self):
        from .hair_guided_session import GuidedHairSession, STALE
        from .hair_guided_dialog import GuidedHairDialog
        from PySide6.QtWidgets import QDialog
        if self.doc is None or self.locked():
            return
        def context():
            return (id(self.doc), self.current_path, self.revision, self.history_index,
                    self.signature(), json.dumps(self.faces, ensure_ascii=False, sort_keys=True))
        anchor=context()
        try:
            session=GuidedHairSession(self.doc,self.params,self.portrait,self.faces,self._make_mask)
            dialog=GuidedHairDialog(session,self)
            try:
                accepted=(dialog.exec()==QDialog.DialogCode.Accepted and dialog.confirmed)
            finally:
                # A hidden parent-owned dialog otherwise retains original-size
                # pixmaps and float buffers on every review until app shutdown.
                dialog.deleteLater()
            if not accepted:
                session.clear()
                return
            if self.locked() or context()!=anchor:
                session.clear()
                raise ValueError(STALE)
            candidate=session.take(self.doc,self.params,self.portrait,self.faces)
        except Exception as exc:
            self.error(str(exc) or "原尺寸预览未完成，没有写入。")
            return
        # Save any pending pre-existing adjustment as its *own* undo state;
        # then publish exactly one complete new state. No file is saved here.
        self.commit()
        self.portrait=candidate
        self._sync_controls(); self.commit(); self.request_render()
        self.statusBar().showMessage("已写入 1 笔去碎发；Ctrl+Z 可撤销。",4000)

    def _hair_candidates(self):
        if self.preview is None or self.locked():return
        if len(self.portrait.get("hair_cleanup",[]))>=200:
            self.error("去碎发笔划已达到 200 条，请先删除不需要的笔划。");return
        from .hair_candidate_dialog import HairCandidateDialog
        from PySide6.QtWidgets import QDialog
        # Source-oriented preview: never detect on the geometric output, which
        # would store strokes in the wrong coordinates when exported.
        rgb=render(self.preview,default_params())
        from .hair_masks import hair_edit_guard,remember_faces
        faces=[*(getattr(self,"faces",None) or []),self.portrait.get("face")]
        try:record=remember_faces(self.portrait,faces)
        except ValueError as exc:self.error(str(exc));return
        # The preview/proposal must honour persisted faces, even if detection
        # on reopen missed a face that was already protected in the recipe.
        protected,status,_=hair_edit_guard(rgb.shape[:2],{**self.portrait,"hair_protect":record})
        if status!="ok":
            answer=QMessageBox.question(self,"眉眼没有完全自动保护",
                f"{HAIR_PROTECT_REASON[status]}，这次框选不会自动避开眉毛、睫毛和嘴唇。请框选时自己避开这些地方，逐条确认候选。继续吗？")
            if answer!=QMessageBox.StandardButton.Yes:return
        dialog=HairCandidateDialog(rgb,self.preview.alpha,self,protected=protected)
        try:
            if dialog.exec()!=QDialog.DialogCode.Accepted:return
            records=copy.deepcopy(dialog.selected_strokes)
        finally:
            if isinstance(dialog,QDialog):dialog.deleteLater()
        if not records:return
        if len(self.portrait.get("hair_cleanup",[]))+len(records)>200:
            self.error("确认后会超过 200 条笔划，未应用，请减少勾选。");return
        candidate=copy.deepcopy(self.portrait)
        candidate.setdefault("hair_cleanup",[]).extend(copy.deepcopy(records))
        try:
            if status!="ok":record["allow_unprotected"]=True
            candidate["hair_protect"]=record
            candidate=validate_portrait_state(candidate)
        except ValueError as exc:self.error(str(exc));return
        self.commit()
        self.portrait=candidate
        if self.params["hair_cleanup_amount"]==0:self.params["hair_cleanup_amount"]=100.
        self._sync_controls();self.commit();self.request_render()

    def _manual_record(self,key,record):
        if self.doc is None or self.locked():self.canvas.drop_live();return
        if self.display_revision!=self.revision:
            self.canvas.drop_live()
            self.statusBar().showMessage("正在更新画面，请待预览完成后再涂抹",4000);return
        limit=200 if key in ("hair_cleanup","hair_fill","hair_restore") else 300 if key=="liquify_protect" else 2000 if key in ("spots","local_strokes") else 100
        if len(self.portrait.setdefault(key,[]))>=limit:
            self.canvas.drop_live()
            self.error(f"这类修饰已达到 {limit} 条记录，可撤销或清除后继续。");return
        candidate=copy.deepcopy(self.portrait);candidate[key].append(record)
        # An unedited person retained only to protect a prior selection is not
        # a second active face. After losing all detections, discard only those
        # empty placeholders. Never silently erase another person's edits.
        if not candidate.get("face") and not self.faces and candidate.get("people"):
            if any(row["params"] or row["strokes"] for row in candidate["people"]):
                self.error("仍有其他人物的调整，请先重新定位人物。")
                return
            candidate.pop("people")
        if key in ("hair_cleanup","hair_fill") and not self._hair_protection(candidate):
            self.canvas.drop_live();return
        try:
            normalized=validate_portrait_state(candidate)
        except ValueError as exc:
            self.canvas.drop_live()
            self.error(str(exc))
            return
        self.portrait=normalized
        self._sync_controls();self.commit();self.request_render()

    def _hair_protection(self,candidate):
        """Remember every face to protect with the hair strokes in candidate.

        Returns False when protection is incomplete and the user declined to
        continue. Consent is asked once per photo and stored with the strokes.
        """
        from .hair_masks import hair_edit_guard,remember_faces
        faces=list(getattr(self,"faces",None) or [])
        if candidate.get("face") is not None and candidate["face"] not in faces:faces.append(candidate["face"])
        try:record=remember_faces(candidate,faces)
        except ValueError as exc:self.error(str(exc));return False
        _,status,_=hair_edit_guard((self.preview.height,self.preview.width),{**candidate,"hair_protect":record})
        if status!="ok" and not record["allow_unprotected"]:
            answer=QMessageBox.question(self,"眉眼没有完全自动保护",
                f"{HAIR_PROTECT_REASON[status]}，去碎发和发缝填充会直接按笔迹修改，不会自动避开眉毛、睫毛和嘴唇。请自己避开这些地方。这张照片继续这样修吗？")
            if answer!=QMessageBox.StandardButton.Yes:return False
            record["allow_unprotected"]=True
        candidate["hair_protect"]=record;return True

    def _sync_face_list(self):
        self.face_select.blockSignals(True)
        # Keep the disabled header owned by the model. In PySide 6.9 a
        # clear() can leave a stale QStandardItem wrapper at the address
        # that Qt later reuses for an unrelated queued canvas event.
        model=self.face_select.model()
        if self.face_select.count()>1:
            model.removeRows(1,self.face_select.count()-1)
        self.face_select.setItemText(0,"未选择面部" if self.faces else "当前照片未检测到人脸")
        self.face_select.setItemData(0,-1)
        model.item(0).setEnabled(False)
        self.face_select.setCurrentIndex(0)
        if self.faces:
            for i,face in enumerate(self.faces):self.face_select.addItem(f"人物 {i+1} / {len(self.faces)}",i)
            current=self.portrait.get("face")
            self.face_select.setCurrentIndex(next((i+1 for i,f in enumerate(self.faces) if f==current),0))
        self.face_select.blockSignals(False)

    def _select_face(self,index):
        selected=self.face_select.itemData(index)
        if self.locked() or selected is None or not 0<=selected<len(self.faces):return
        if self.portrait.get("hair_cleanup") or self.portrait.get("hair_fill"):
            # Older projects stored strokes without their faces: before the
            # selection moves, pin the current faces to the existing strokes.
            from .hair_masks import remember_faces
            try:self.portrait["hair_protect"]=remember_faces(self.portrait,[*self.faces,self.portrait.get("face")])
            except ValueError as exc:self.error(str(exc));return
        self.commit()
        try:
            self.params,self.portrait=people.select_person(self.params,self.portrait,self.faces[selected])
        except ValueError as error:
            self.error(str(error));self._sync_face_list();return
        self.portrait["head"]=None;self.params["head_size"]=0.
        self._sync_controls();self.commit();self.request_render()

    def _brush_mode(self,index):
        self.canvas.tool=["pan","add","erase","heal","clone","dodge","burn","saturation","soften","push","grow","shrink","hairline","hair_cleanup","hair_fill","restore","protect","unprotect","hair_restore"][index]
        self.tool_status.setVisible(index!=0)
        self.refresh_spots()
        self.recover_button.setChecked(index==18)
        self.tool_hint.setText({18:"沿要保留的发丝涂抹，其他效果保持不变",14:"填充发缝 · Alt 点击取样，再沿发缝涂抹",13:"去碎发 · 沿孤立发丝细线涂抹",12:"发际线 · 沿真实发际线描线"}.get(index,self.brush_mode.currentText()))
        self.mask_check.setChecked(index in (1,2))
        self.hairline_button.setChecked(index==12);self.cleanup_button.setChecked(index==13);self.fill_button.setChecked(index==14)
        for i,button in self.liquify_buttons.items():button.setChecked(i==index)
        self.liquify_hint.setText(self.LIQUIFY_HINTS.get(index,self.LIQUIFY_HINTS[0]))
        if 12<=index<=14 or index==18:
            self.tabs.setCurrentIndex(1);self.hair_show.setChecked(index==12)
        elif index in (9,10,11,15,16,17):self.tabs.setCurrentIndex(8)
        if index:self.compare_button.setChecked(False);self.canvas.compare=False
        self.compare_button.setEnabled(index==0)
        self.sync_tool_buttons()
        self._update_brush_settings()
        self.canvas.update()

    def _clear_strokes(self):
        self.portrait["strokes"]=[]
        if not self.portrait.get("face"):
            for key in ("skin_smooth","skin_brighten",*PORTRAIT_SKIN_PARAMS,*SKIN_TONE_PARAMS,*EXTRA_SKIN):self.params[key]=0.
        self._sync_controls(); self.commit(); self.request_render()

    def _clear_manual(self,keys):
        if self.locked():return
        for key in keys:self.portrait[key]=[]
        if not self.portrait.get("hair_cleanup") and not self.portrait.get("hair_fill"):self.portrait.pop("hair_protect",None)
        self._sync_controls();self.commit();self.request_render()

    def _mask_toggle(self,value):
        if value:self.overlay_toggle.setChecked(False)
        self.canvas.show_mask=value; self.canvas.update()
        if value:self.request_render()

    def _show_before(self,value):self.canvas.original=value;self.canvas.update()
    def _toggle_compare(self):
        if self.canvas.tool!="pan":self.compare_button.setChecked(False)
        self.canvas.compare=self.compare_button.isChecked()
        self.canvas.keep_split_visible()
        self.canvas.update()

    def _zoom_changed(self,native):
        self.face_zoom_button.setChecked(self.canvas.face_bookmark is not None)
        self.native_button.setChecked(native); self.fit_button.setChecked(self.canvas.zoom_scale is None)
        self.zoom_label.setText(f"{self.canvas.display_scale*100:.0f}%")
        self._want_native=self.canvas.uses_full_resolution
        required="full" if self._want_native else "preview"
        if not self._want_native and self.active_job is None:
            self.render_cache.pending_raw=None
        self.canvas.pixel_pending=self._want_native and self.render_tier!="full"
        self.canvas.update()
        # Painting an existing image is immediate; zooming within a resolution tier needs no recomputation.
        if self.canvas.interaction is not None:
            self.canvas.set_feedback(None)
        if self.doc is not None and (self.render_tier!=required or self.display_revision!=self.revision):
            self.refine_timer.start()

    def _reset_curve(self):
        self._param(self.curve_band.currentData(),[[0.,0.],[1.,1.]]);self._sync_controls();self.commit()

    def _load_lut(self):
        path,_=QFileDialog.getOpenFileName(self,"加载 sRGB 三维 LUT","","三维 LUT (*.cube)")
        if not path:return
        try:
            linked=lut_recovery.validate(path)
            previous=self.params["lut_path"]
            key=(self.current_path,previous)
            strength=self._replacement_strength()
            if previous and (key in self._paused_strengths or key==self._unresolved_lut):
                self._lut_choices[key]=lut_recovery.Choice(linked)
            self._unresolved_lut=None
            self.params["lut_path"]=linked; self.params["lut_amount"]=strength
            self._sync_controls(); self.commit(); self.request_render()
        except Exception as exc:self.error(str(exc))

    def _remove_lut(self):
        self._unresolved_lut=None
        self.params["lut_path"]=""; self.params["lut_amount"]=0; self._sync_controls(); self.commit(); self.request_render()

    def reset(self):
        if self.doc is None or self.locked():return
        self.finish_tool();self.hair_show.setChecked(False)
        located={"face":copy.deepcopy(self.portrait.get("face"))}
        self.params=default_params(); self.portrait=validate_portrait_state(located);self._sync_face_list();self.canvas.sample_point=self.canvas.sample_display=None
        self._sync_controls();self.commit();self.request_render()

    def error(self,message):QMessageBox.warning(self,"无法完成操作",message)

    def _trial_drop(self,urls):
        if not (self.welcome.isVisible() and self.film_available and len(urls)==1 and urls[0].isLocalFile()):
            return False
        path=Path(urls[0].toLocalFile())
        return path.suffix.lower() in engine.SUPPORTED_EXTENSIONS and path.is_file()

    def dragEnterEvent(self,event):
        urls=event.mimeData().urls()
        if not any(url.isLocalFile() for url in urls):
            event.ignore()
            return
        self._single_drop=self._trial_drop(urls)
        self.dragMoveEvent(event)

    def dragMoveEvent(self,event):
        # A library import references the original. Never report a Move to
        # the source application, even when dragging with Shift held down.
        if self.locked() or not event.possibleActions() & Qt.DropAction.CopyAction:
            self.welcome.clear_drop()
            event.ignore()
            return
        self.welcome.guide_drop(event.position().toPoint(),self._single_drop)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragLeaveEvent(self,event):
        self.welcome.clear_drop()
        event.accept()

    def dropEvent(self,event):
        urls=event.mimeData().urls()
        paths=[url.toLocalFile() for url in urls if url.isLocalFile()]
        action=None
        if (not self.locked() and paths and event.possibleActions() & Qt.DropAction.CopyAction):
            if self._trial_drop(urls):
                action=self.welcome.guide_drop(event.position().toPoint(),True)
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()
        self.welcome.clear_drop()
        if event.isAccepted():
            if action:
                self.open_with_film(action,paths[0])
            else:
                self.open_paths(paths)

    def closeEvent(self,event):
        if self.locked():
            self.statusBar().showMessage("当前任务尚未结束，可在处理队列中停止。",6000)
            event.ignore()
            return
        if not self._can_replace(self.close):
            event.ignore()
            return
        self._disposed=True
        self._hair_timer.stop()
        self._hair_pending=None
        self.revision+=1
        self._clear_backup()
        self.thumbnail_closing=True;self.thumbnails_active=False;self.thumbnail_generation+=1;self.thumbnail_timer.stop()
        self._reset_direction_session(clear_cache=True)
        self.timer.stop();self.refine_timer.stop();self.needs_render=False
        self.thumbs.stop()
        if self.batch_dialog:self.batch_dialog.hide()
        event.accept()
