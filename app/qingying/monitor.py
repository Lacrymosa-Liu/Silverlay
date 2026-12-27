"""Non-destructive screen proof, RGB sampler and clipping inspection for Qt."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json
import os

from PySide6.QtCore import QObject, QEvent, QTimer, Qt
from PySide6.QtWidgets import QMenu,QFileDialog,QLabel

from . import catalog,display_color
from .shell import button,box

CLIP_LABELS={"off":"关闭提示","shadows":"暗部剪切","highlights":"高光剪切","both":"明暗剪切"}


class Sampler(QObject):
    """Use unconverted source RGB at the displayed point, including split view."""
    def eventFilter(self, canvas,event):
        # A stale PySide wrapper (e.g. a deleted QStandardItem) can also
        # expose type(). Never call that native method on a non-event.
        if not isinstance(event,QEvent):
            return False
        kind=event.type()
        if kind==QEvent.Type.Leave:
            self.parent().sample_info.setText("")
        elif kind==QEvent.Type.MouseMove:
            screen=self.parent()
            pos=event.position()
            if (not canvas.image_rect().contains(pos) or canvas.after is None or
                    not getattr(canvas,"source_after",None)):
                screen.sample_info.setText("")
                return False
            u,v=canvas.point_normalized(pos)
            left=canvas.original or (canvas.compare and u<canvas.split)
            image=canvas.source_before if left else canvas.source_after
            x,y=min(int(u*image.width()),image.width()-1),min(int(v*image.height()),image.height()-1)
            color=image.pixelColor(x,y)
            text=f"R {color.red():3}    G {color.green():3}    B {color.blue():3}" if color.alpha() else "透明"
            screen.sample_info.setText(("原片   " if left else "")+text)
        return False


class Monitor:
    def setup_monitor(self):
        self.profile_pref=self.work_folder/"monitor.json"
        self.display_profile=display_color.Profile()
        self.clipping="off"
        self.sample_info=QLabel()
        self.sample_info.setToolTip("光标位置的预览取样值（sRGB · 8 位）")
        self.statusBar().addPermanentWidget(self.sample_info)
        self.monitor_choice=button("sRGB",self.proof_menu,style="quiet",tip="显示器 ICC 与明暗剪切提示")
        self.monitor_choice.setFixedHeight(23)
        self.statusBar().addPermanentWidget(self.monitor_choice)
        self.meter,row=box("panelbar",margins=(4,0,4,1),gap=3)
        self.meter.hide()
        self.shadow_meter=button("暗部",lambda:self.toggle_clip("shadows"),style="seg",check=True)
        self.highlight_meter=button("高光",lambda:self.toggle_clip("highlights"),style="seg",check=True)
        for b in (self.shadow_meter,self.highlight_meter):
            b.setFixedHeight(23)
            row.addWidget(b,1)
        layout=self.histogram.parentWidget().layout()
        layout.insertWidget(layout.indexOf(self.histogram)+1,self.meter)
        self.sampler=Sampler(self)
        self.canvas.installEventFilter(self.sampler)
        self._monitor_timer=QTimer(self)
        self._monitor_timer.setSingleShot(True)
        self._monitor_timer.timeout.connect(self._refresh_monitor)
        self._shown_profile=None
        self._monitor_link=None
        mode="auto" if os.name=="nt" else "srgb"
        path=""
        try:
            if self.profile_pref.is_file() and self.profile_pref.stat().st_size<=32768:
                settings=json.loads(self.profile_pref.read_text(encoding="utf-8"))
                if isinstance(settings,dict) and settings.get("mode") in display_color.MODES:
                    mode=settings["mode"]
                    path=str(settings.get("path",""))
        except (OSError,ValueError,TypeError):
            pass
        try:
            profile=display_color.resolve(mode,path,hwnd=int(self.winId()) if mode=="auto" else None)
        except ValueError as exc:
            profile=replace(display_color.Profile(),warning=str(exc)+"。本次回退到 sRGB。")
        self.display_profile=profile
        self._meter_labels(None)
        self._display_label()

    def showEvent(self,event):
        super().showEvent(event)
        if not hasattr(self,"_monitor_link"):
            return
        window=self.windowHandle()
        if window is not None and window is not self._monitor_link:
            window.screenChanged.connect(self._monitor_changed)
            self._monitor_link=window
        if self.display_profile.mode=="auto":
            QTimer.singleShot(0,self._monitor_changed)
        if self.display_profile.warning:
            self.statusBar().showMessage(self.display_profile.warning,9000)

    def _monitor_changed(self,*_):
        if self._disposed:
            return
        if self.canvas.after is not None:
            self._zoom_changed(self.canvas.zoom_native)
        if self.display_profile.mode=="auto":
            self.select_monitor("auto",persist=False)

    def _display_label(self):
        profile=self.display_profile
        label="ICC" if profile.active else "sRGB"
        if profile.warning:
            label+="  !"
        if self.clipping!="off":
            label+="  ·  "+CLIP_LABELS[self.clipping]
        self.monitor_choice.setText(label+"  ▾")
        self.monitor_choice.setToolTip("\n".join(x for x in (
            profile.name,profile.path,profile.warning,
            "显示器配置只影响预览。剪切颜色为暗蓝、高光红、同时剪切紫。") if x))
        for b,k in [(self.shadow_meter,"shadows"),(self.highlight_meter,"highlights")]:
            b.setChecked(self.clipping in (k,"both"))

    def _meter_labels(self,stats):
        for b,k,title in ((self.shadow_meter,"low","暗部"),(self.highlight_meter,"high","高光")):
            n=stats[k+"_any"] if stats else 0
            b.setText(f"{title}  {n:.2f}%")
            rgb=stats[k] if stats else (0.,0.,0.)
            b.setToolTip(f"预览取样 · 任一通道到达 8 位{title}端点\n"+
                         "   ".join(f"{channel} {v:.2f}%" for channel,v in zip("RGB",rgb)))

    def proof_menu(self):
        menu=QMenu(self)
        menu.addSection("预览显示器配置")
        for k,title in (("auto","跟随当前显示器  ·  Windows"),("srgb","标准 sRGB"),("manual","选择 ICC / ICM 文件…")):
            a=menu.addAction(title)
            a.setCheckable(True)
            a.setChecked(k==self.display_profile.mode)
            a.setEnabled(k!="auto" or os.name=="nt")
            a.triggered.connect(lambda checked=False,mode=k:self.choose_monitor(mode))
        if self.display_profile.active:
            menu.addAction(self.display_profile.name[:56]).setEnabled(False)
        if self.display_profile.warning:
            menu.addAction(self.display_profile.warning[:52]).setEnabled(False)
        menu.addSection("预览剪切提示")
        for k,title in CLIP_LABELS.items():
            a=menu.addAction(title+"   V" if k=="both" else title)
            a.setCheckable(True)
            a.setChecked(k==self.clipping)
            a.triggered.connect(lambda checked=False,value=k:self.set_clipping(value))
        menu.exec(self.monitor_choice.mapToGlobal(self.monitor_choice.rect().topLeft())-menu.rect().bottomLeft())
        menu.deleteLater()

    def choose_monitor(self,mode):
        path=""
        if mode=="manual":
            path,_=QFileDialog.getOpenFileName(self,"选择当前显示器的 RGB 配置",self.display_profile.path,
                                                "ICC 显示器配置 (*.icc *.icm *.ICC *.ICM)")
            if not path:
                return
        self.select_monitor(mode,path)

    def select_monitor(self,mode,path="",persist=True):
        try:
            profile=display_color.resolve(mode,path,hwnd=int(self.winId()) if mode=="auto" else None)
        except ValueError as exc:
            self.error(str(exc))
            return
        changed=profile.key!=self.display_profile.key
        self.display_profile=profile
        self._display_label()
        if changed:
            # Preserve file errors and the user's selections across a monitor move.
            errors=self.thumbs.errors.copy()
            self.thumbs.reset()
            self.thumbs.errors.update(errors)
            for widget in (self.gallery.viewport(),self.filmstrip.viewport(),self.survey):
                widget.update()
            self._dir_context=None
            self._dir_dirty=True
            self._queue_directions()
            self._apply_thumbnail_cache()
            self._refresh_monitor()
        if persist:
            try:
                self.profile_pref.parent.mkdir(parents=True,exist_ok=True)
                catalog.atomic_json(self.profile_pref,dict(mode=profile.mode,path=profile.path))
            except (ValueError,OSError) as exc:
                self.statusBar().showMessage(f"本次预览生效，无法保存显示器设置。{exc}",9000)
                return
        if profile.warning:
            self.statusBar().showMessage(profile.warning,9000)

    def toggle_clip(self,zone="both"):
        if zone=="both":
            value="off" if self.clipping=="both" else "both"
        else:
            other="shadows" if zone=="highlights" else "highlights"
            value={"off":zone,zone:"off",other:"both","both":other}[self.clipping]
        self.set_clipping(value)

    def set_clipping(self,value):
        if value not in display_color.CLIPPING or value==self.clipping:
            return
        self.clipping=value
        self._display_label()
        self._refresh_monitor()

    def _refresh_monitor(self):
        if not self.doc or self._disposed:
            return
        if self.locked() or self.needs_render or self.active_job is not None:
            self._monitor_timer.start(140)
            return
        self._monitor_timer.stop()
        if self._shown_profile==(self.display_profile.key,self.clipping):
            return
        before=getattr(self.canvas,"source_before",None)
        after=getattr(self.canvas,"source_after",None)
        if before is None or after is None or self.display_revision!=self.revision:
            self.request_render()
            return
        profile=self.display_profile
        clipping=self.clipping
        def convert():
            return (display_color.preview_image(before,profile),
                    display_color.preview_image(after,profile,clipping))
        def show(images):
            if self.canvas.source_after is after and profile==self.display_profile and clipping==self.clipping:
                self._shown_profile=(profile.key,clipping)
                self.canvas.before,self.canvas.after=images
                self.canvas.update()
                self.statusBar().showMessage("屏幕预览已更新  ·  "+CLIP_LABELS[clipping],3500)
        self.queue_job("screen",convert,show,"正在更新屏幕预览…")
