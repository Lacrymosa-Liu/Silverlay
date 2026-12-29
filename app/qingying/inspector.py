"""Inspector extensions. Numeric values always pass through the ordinary recipe."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt,QTimer
from PySide6.QtWidgets import (QCheckBox,QHBoxLayout,QGridLayout,QInputDialog,QLabel,QPushButton,QWidget)

from . import engine,recipe,batch,local_masks,framing,grading
from .analysis import INTENTS
from .commercial import INTENTS as STUDIO_INTENTS, MAKEUP_CHOICES
from .color_wheel import ColorWheel
from .dialogs import choice
from .portrait_specs import (EXTRA_GROUPS,EXTRA_RANGES,EXTRA_LABELS,EXTRA_SKIN,EXTRA_BODY,EXTRA_FACE,
                             EXTRA_GEOMETRY,POSE_KEYS,SIDE_PAIRS)
from .shell import button,label,box,tool


def note(layout,text):
    w=label(text)
    w.setWordWrap(True)
    layout.addWidget(w)
    return w


from .direction_ui import Directions


from .spot_tools import SpotTools
from .raw_balance_ui import WhiteBalance


class Inspector(Directions,SpotTools,WhiteBalance):
    def update_report(self):
        self._dir_dirty=True
        self._auto_configure()
        report=self.last_report.get(self.current_path)
        if not report or not self._auto_current():
            self.auto_report.hide()
            return
        from .mix_ui import rationale
        self.auto_report.setToolTip("\n".join(rationale(report)))
        self._set_report_summary(report)

    def _set_report_summary(self, report):
        m=report.get("measurements",{})
        patch=report.get("patch",{})
        summary=[m.get("scene","")]
        if "exposure" in patch:
            summary.append(f"曝光 {patch['exposure']:+.2f} EV")
        if (self.shape_notice.isHidden() and m.get("portrait_available") and report.get("shape")
                and not m.get("shape_ok",True)):
            summary.append("保留原比例")
        elif m.get("hand_jaw",0.)>.47:
            summary.append("保护下颌边缘")
        elif m.get("preserve_pigment"):
            summary.append("保留原妆色")
        elif "skin_smooth" in patch:
            summary.append(f"磨皮 {patch['skin_smooth']:.0f}")
        self.auto_report.setText("   ·   ".join(t for t in summary if t))
        self.auto_report.setVisible(bool(self.auto_report.text()))

    def build_optics(self,layout):
        self._section(layout,"镜头校正")
        self.lens_info=note(layout,"")
        self.lens_info.setObjectName("hint")
        self.optics_button=button("应用镜头校正",self.set_optics,"lens","normal")
        layout.addWidget(self.optics_button)
        for key,title in (("lens_distortion","畸变校正"),("lens_tca","横向色差"),("lens_vignette","镜头暗角补偿")):
            self._add_control(layout,key,title,0,100)

    def _sync_optics(self):
        from .optics import profile_info
        info=profile_info(self.doc) if self.doc else {}
        name="  ·  ".join(v for v in (info.get("camera"),info.get("lens")) if v)
        self._supported_optics=[]
        for key in recipe.OPTICS_RANGES:
            active=bool(info.get(key[5:]))
            if active:
                self._supported_optics.append(key)
            c=self.controls[key]
            c.setEnabled(active)
            c.setVisible(active)
        reason=info.get("reason","")
        self.lens_info.setText("\n".join(v for v in (name,reason) if v) or "打开 RAF 或 CR3 原片后匹配镜头。")
        self.optics_button.setVisible(bool(self._supported_optics))
        self.optics_button.setEnabled(bool(self._supported_optics))
        self.optics_button.setText("复位镜头校正" if self._supported_optics and all(
            self.params[k]==100 for k in self._supported_optics) else "应用镜头校正")

    def set_optics(self):
        if self.locked() or not self.doc or not self._supported_optics:
            return
        self.commit()
        target=0 if all(self.params[k]==100 for k in self._supported_optics) else 100
        for k in self._supported_optics:
            self.params[k]=target
        self._sync_controls()
        self.commit()
        self.request_render()

    def build_scene(self,layout):
        from .studio_light import GROUPS,RANGES
        for title,values in GROUPS.items():
            self._section(layout,title)
            for key,name in values.items():
                self._add_control(layout,key,name,*RANGES[key],.05 if key in ("subject_exposure","fabric_exposure") else 1)
            layout.addWidget(button("复位"+title,lambda checked=False,keys=tuple(values):self.reset_group(keys)))

    def extra_group(self,layout,name):
        self._section(layout,name)
        if name=="身体形态":
            note(layout,"仅限单人。肩、胯或脚部需要完整入镜。")
            layout.addWidget(button("复位身体形态",lambda:self.reset_group(POSE_KEYS)))
        if name=="身体肤质":
            note(layout,"只调整与当前面部相连的身体皮肤，请检查颈部与手臂的过渡。")
        from .portrait_specs import EYE_MAKEUP
        for key in EXTRA_GROUPS[name]:
            if key not in EYE_MAKEUP:
                self._add_control(layout,key,EXTRA_LABELS[key],*EXTRA_RANGES[key])
                if key=="mark_guard":
                    self.controls[key].setToolTip("减少磨皮和祛瑕对深色圆点的影响。深色妆点、痣与痘印可能相似，按 D 放大检查。\n需要去除指定位置时，可按 J 局部修复。")

    def reset_group(self,keys):
        if self.locked() or not self.doc:
            return
        self.commit()
        defaults=recipe.default_params()
        for key in keys:
            self.params[key]=defaults[key]
        self._sync_controls()
        self.commit()
        self.request_render()

    def add_pair(self,base,layout,key):
        from .ui import Adjustment
        # Full-width master plus optional paired trims, never two bindings
        # writing back to the same base key.
        sides=SIDE_PAIRS[key]
        small=button("左右",style="quiet",tip="展开按画面方向分别调节的偏移量",check=True)
        small.setFixedSize(41,22)
        base.header.insertWidget(2,small)
        content,row=box("sideTrim",False,(0,0,0,3),9)
        content.hide()
        small.toggled.connect(content.setVisible)
        for name,side in zip(sides,("左","右")):
            c=Adjustment(side,*EXTRA_RANGES[name])
            c.number.setFixedWidth(48)
            c.setToolTip("画面"+side+"侧。实际强度为主值加这一侧的微调量，限制在主值范围内。")
            c.changing.connect(lambda value,k=name:self._param(k,value))
            c.committed.connect(self.commit)
            self.controls[name]=c
            self.trim_buttons[name]=small
            row.addWidget(c,1)
        layout.addWidget(content)

    def build_color_extras(self,layout):
        self._section(layout,"色彩分级")
        self.wheel_band=choice(zip(grading.BANDS,("阴影","中间调","高光")))
        self.wheel_band.currentIndexChanged.connect(self.refresh_wheel)
        layout.addWidget(self.wheel_band)
        self.wheel=ColorWheel()
        self.wheel.changing.connect(self.wheel_changed)
        self.wheel.committed.connect(self.commit)
        layout.addWidget(self.wheel)
        for band in grading.BANDS:
            for key,title in (("hue","色相"),("sat","饱和度"),("luma","明度")):
                k=f"grade_{band}_{key}"
                self._add_control(layout,k,title,*grading.RANGES[k])
        self._add_control(layout,"grade_balance","平衡")
        self._add_control(layout,"grade_mix","混合",0,100)
        layout.addWidget(button("复位分级",lambda:self.reset_group((*grading.WHEELS,"grade_balance","grade_mix"))))
        self._section(layout,"黑白混色")
        self._add_control(layout,"mono_amount","黑白强度",0,100)
        for band,name in zip(recipe.HSL_NAMES,("红色","橙色","黄色","绿色","青色","蓝色","紫色","洋红")):
            self._add_control(layout,"mono_"+band,name)
        self.refresh_wheel()

    def refresh_wheel(self,*_):
        if not hasattr(self,"wheel"):
            return
        band=self.wheel_band.currentData()
        for key in grading.WHEELS:
            if key in self.controls:
                self.controls[key].setVisible(key.startswith("grade_"+band+"_"))
        self.wheel.set_value(self.params[f"grade_{band}_hue"],self.params[f"grade_{band}_sat"])

    def wheel_changed(self,hue,saturation):
        if self.locked() or not self.doc:
            return
        band=self.wheel_band.currentData()
        for field,value in (("hue",hue),("sat",saturation)):
            key=f"grade_{band}_{field}"
            self.params[key]=round(value,1)
            self.controls[key].set_value(value)
        self.request_render()

    def sync_curve(self,*_):
        key=self.curve_band.currentData()
        from .styles import resolve_style_params
        curve=resolve_style_params(self.params)[key]
        xs=sorted({0.,.25,.5,.75,1.,*(float(point[0]) for point in curve)})
        if len(xs)>32:
            xs=[float(point[0]) for point in curve]
        self.curve.points=[[x,float(np.interp(x,*np.asarray(curve).T))] for x in xs]
        self.curve.update()

    def build_masks(self,layout):
        from .ui import Adjustment
        self._section(layout,"局部调整蒙版")
        row=QHBoxLayout()
        self.mask_kind=choice(local_masks.KINDS.items())
        row.addWidget(self.mask_kind,1)
        row.addWidget(button("新建",self.new_layer,"plus","normal"))
        layout.addLayout(row)
        self.layers=choice([])
        tools=QHBoxLayout()
        from PySide6.QtWidgets import QSizePolicy
        self.layers.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        tools.addWidget(self.layers,1)
        self.mask_up=tool("up",lambda:self.move_layer(-1),"提前此层的处理顺序")
        self.mask_down=tool("chevron",lambda:self.move_layer(1),"推迟此层的处理顺序")
        tools.addWidget(self.mask_up)
        tools.addWidget(self.mask_down)
        layout.addLayout(tools)
        self.layers.currentIndexChanged.connect(self.choose_layer)
        self.mask_manage,m=box("maskManager",True,(0,2,0,2),3)
        layout.addWidget(self.mask_manage)
        settings=QHBoxLayout()
        self.layer_toggle=QCheckBox("启用")
        self.inverse_toggle=QCheckBox("反选")
        self.overlay_toggle=QCheckBox("显示")
        self.layer_toggle.clicked.connect(lambda val:self.layer_choice("enabled",val))
        self.inverse_toggle.clicked.connect(lambda val:self.layer_choice("inverse",val))
        self.overlay_toggle.clicked.connect(self.update_layer_overlay)
        for w in (self.layer_toggle,self.inverse_toggle,self.overlay_toggle):
            settings.addWidget(w)
        settings.addStretch()
        settings.addWidget(tool("close",self.remove_layer,"删除本层，可撤销"))
        m.addLayout(settings)
        row=QHBoxLayout()
        self.combine_choice=choice(local_masks.COMBINE.items())
        self.combine_choice.setToolTip("先组合生成的选区，再叠加手动画笔")
        self.combine_choice.activated.connect(lambda _:self.layer_choice("combine",self.combine_choice.currentData()))
        self.qualifier=choice(local_masks.QUALIFIERS.items())
        self.qualifier.setToolTip("用另一个选区限制或扩展当前蒙版")
        self.qualifier.activated.connect(lambda _:self.layer_choice("qualifier",self.qualifier.currentData()))
        row.addWidget(self.combine_choice)
        row.addWidget(self.qualifier,1)
        m.addLayout(row)
        self.mask_gesture=button("在画面上定位",self.layer_pick,style="normal")
        m.addWidget(self.mask_gesture)
        self.mask_nudge=label("","hint")
        self.mask_nudge.setWordWrap(True)
        m.addWidget(self.mask_nudge)
        brushes=QHBoxLayout()
        self.mask_draw=button("添加",lambda:self.layer_brush("mask_add"),"plus","normal",check=True)
        self.mask_sub=button("擦除",lambda:self.layer_brush("mask_erase"),"shrink","normal",check=True)
        brushes.addWidget(self.mask_draw)
        brushes.addWidget(self.mask_sub)
        brushes.addWidget(button("复位笔迹",lambda:self.layer_choice("brushes",[])))
        m.addLayout(brushes)
        self.layer_controls={}
        for k,text in {"opacity":"不透明度","feather":"羽化","low":"亮度下限","high":"亮度上限",
                       "tolerance":"颜色容差",**local_masks.LABELS}.items():
            bounds=local_masks.RANGES.get(k,(0.,100.))
            c=Adjustment(text,*bounds,.05 if k=="exposure" else 1)
            c.slider.key=k
            default=local_masks.new_mask("luma")
            c.reset_value=default.get(k,0.)
            c.changing.connect(lambda v,key=k:self.layer_parameter(key,v))
            c.committed.connect(self.commit)
            self.layer_controls[k]=c
            m.addWidget(c)
        row=QHBoxLayout()
        row.addWidget(button("重命名",self.rename_layer))
        row.addWidget(button("复制",self.duplicate_layer))
        row.addWidget(button("清除调整",lambda:self.layer_choice("adjust",{k:0. for k in local_masks.RANGES})))
        m.addLayout(row)
        self.active_layer=-1

    def current_layer(self):
        layers=self.portrait.get("masks",[])
        if 0<=self.active_layer<len(layers):
            return layers[self.active_layer]
        return None

    def refresh_layers(self):
        masks=self.portrait.get("masks",[])
        self.active_layer=min(max(0,self.active_layer),len(masks)-1)
        self.layers.blockSignals(True)
        self.layers.clear()
        for i,layer in enumerate(masks):
            self.layers.addItem(f"{i+1:02d}    {layer['name']}"+("" if layer["enabled"] else "  ·  已停用"),i)
        self.layers.setCurrentIndex(self.active_layer)
        self.layers.blockSignals(False)
        self.layers.setVisible(bool(masks))
        self.mask_up.setVisible(bool(masks))
        self.mask_down.setVisible(bool(masks))
        self.mask_up.setEnabled(self.active_layer>0)
        self.mask_down.setEnabled(self.active_layer<len(masks)-1)
        self.canvas.gradient=None
        self.mask_manage.setVisible(bool(masks))
        layer=self.current_layer()
        if layer is None:
            self.overlay_toggle.setChecked(False)
            if self.canvas.tool in ("mask_add","mask_erase","linear","radial","color_pick"):
                self.finish_tool()
            return
        self.inverse_toggle.setChecked(layer["inverse"])
        self.layer_toggle.setChecked(layer["enabled"])
        kind=layer["kind"]
        secondary=layer.get("qualifier","none")
        self.qualifier.setCurrentIndex(self.qualifier.findData(secondary))
        self.combine_choice.setCurrentIndex(self.combine_choice.findData(layer.get("combine","intersect")))
        self.combine_choice.setEnabled(secondary!="none")
        for i in range(self.qualifier.count()):
            self.qualifier.model().item(i).setEnabled(self.qualifier.itemData(i)!=kind)
        if kind in ("linear","radial"):
            self.canvas.gradient=(kind,list(layer["start"]),list(layer["end"]))
        tips={"linear":"拖圆点调节起止，拖方块移动整条渐变。",
              "radial":"拖方块移动中心，拖圆点调整椭圆范围。",
              "hands":"根据手指、手掌与原片皮肤估计。检查指缝和袖口，可用画笔修正。",
              "color":"点击画面取色，再微调颜色容差。",
              "paint":"直接涂抹。画笔大小和力度可在下方调整。"}
        self.mask_gesture.setVisible(kind in ("linear","radial","color"))
        self.mask_nudge.setText(tips.get(kind,"可用画笔补选或擦除。"))
        for k,c in self.layer_controls.items():
            c.setVisible((k not in ("low","high","tolerance","feather"))
                         or (k in ("low","high") and "luma" in (kind,secondary))
                         or (k=="tolerance" and kind=="color") or (k=="feather" and (kind!="paint" or secondary=="luma")))
            c.set_value(layer[k] if k in layer else layer["adjust"][k])

    def choose_layer(self,index):
        if self.locked() or self.syncing or not self.doc:
            return
        self.finish_tool()
        self.active_layer=index
        self.refresh_layers()
        self.request_render()

    def _check_hands(self,apply):
        doc=self.preview
        def check():
            from . import hand_masks
            return bool(hand_masks.detect(doc)) and bool(hand_masks.mask(doc).any())
        def done(found):
            if self.preview is not doc:
                return
            if found:
                apply()
            else:
                self.statusBar().showMessage("未找到清晰的手部。保留当前调整，可用画笔添加选区。",8500)
                self.refresh_layers()
        self.queue_job("hands",check,done,"正在定位手指和手掌…")

    def new_layer(self):
        if self.locked() or not self.doc:
            return
        if len(self.portrait.get("masks",[]))>=local_masks.MAX_MASKS:
            self.error(f"最多 {local_masks.MAX_MASKS} 层蒙版")
            return
        kind=self.mask_kind.currentData()
        if kind=="hands":
            self._check_hands(lambda:self._add_layer(kind))
        else:
            self._add_layer(kind)

    def _add_layer(self,kind):
        self.finish_tool()
        self.commit()
        masks=self.portrait.setdefault("masks",[])
        self.active_layer=len(masks)
        masks.append(local_masks.new_mask(kind))
        self.overlay_toggle.setChecked(True)
        self.refresh_layers()
        self.commit()
        self.update_layer_overlay()
        if kind in ("linear","radial","color"):
            self.layer_pick()
        elif kind=="paint":
            self.layer_brush("mask_add")

    def move_layer(self,step):
        masks=self.portrait.get("masks",[])
        idx=self.active_layer
        dest=idx+step
        if self.locked() or not (0<=idx<len(masks) and 0<=dest<len(masks)):
            return
        self.finish_tool()
        self.commit()
        masks.insert(dest,masks.pop(idx))
        self.active_layer=dest
        self.refresh_layers()
        self.commit()
        self.request_render()

    def remove_layer(self):
        if self.locked() or not self.current_layer():
            return
        self.finish_tool()
        self.portrait["masks"].pop(self.active_layer)
        if not self.portrait["masks"]:
            self.portrait.pop("masks")
        self.refresh_layers()
        self.commit()
        self.update_layer_overlay()

    def rename_layer(self):
        layer=self.current_layer()
        if layer:
            name,ok=QInputDialog.getText(self,"局部蒙版","名称",text=layer["name"])
            if ok and name.strip():
                self.layer_choice("name",name.strip()[:60])

    def duplicate_layer(self):
        if self.current_layer() and len(self.portrait["masks"])<local_masks.MAX_MASKS:
            value=deepcopy(self.current_layer())
            value["name"]=value["name"][:55]+" 副本"
            proposed=self.portrait["masks"]+[value]
            try:
                self.portrait=recipe.validate_portrait_state({**self.portrait,"masks":proposed})
            except ValueError as e:
                self.error(str(e))
                return
            self.active_layer=len(proposed)-1
            self.refresh_layers()
            self.commit()
            self.request_render()

    def layer_choice(self,key,value,*,confirmed=False):
        layer=self.current_layer()
        if self.locked() or not layer:
            return
        if key=="qualifier" and value==layer["kind"]:
            return
        if key=="qualifier" and value=="hands" and not confirmed:
            self.refresh_layers()
            self._check_hands(lambda:self.layer_choice(key,value,confirmed=True))
            return
        layer[key]=value
        self.refresh_layers()
        self.commit()
        self.request_render()

    def layer_parameter(self,k,v):
        layer=self.current_layer()
        if self.locked() or not layer or self.syncing:
            return
        if k in local_masks.RANGES:
            layer["adjust"][k]=v
            if self.overlay_toggle.isChecked():
                self.overlay_toggle.setChecked(False)
                self.canvas.show_mask=False
        else:
            if k=="low":
                v=min(v,layer["high"])
            if k=="high":
                v=max(v,layer["low"])
            layer[k]=v
            self.layer_controls[k].set_value(v)
        self.request_render()

    def update_layer_overlay(self,*_):
        if self.mask_check.isChecked():
            self.mask_check.setChecked(False)
        self.canvas.show_mask=self.overlay_toggle.isChecked() and self.current_layer() is not None
        self.canvas.update()
        self.request_render()

    def layer_brush(self,mode):
        if not self.current_layer():
            return
        if self.canvas.tool==mode:
            self.finish_tool()
            return
        self.activate_tool(0)
        self.activate_special(mode,"局部蒙版  ·  "+("补选" if mode=="mask_add" else "擦除"))
        self.mask_draw.setChecked(mode=="mask_add")
        self.mask_sub.setChecked(mode=="mask_erase")
        self.overlay_toggle.setChecked(True)
        self.update_layer_overlay()

    def layer_pick(self):
        if self.current_layer():
            kind=self.current_layer()["kind"]
            self.activate_tool(0)
            self.activate_special("color_pick" if kind=="color" else kind,self.mask_nudge.text())

    def layer_stroke(self,stroke):
        layer=self.current_layer()
        if layer is None:
            return
        item=deepcopy(layer)
        mode=stroke["mode"]
        if mode in ("linear","radial"):
            start=stroke["points"][0]
            end=stroke["points"][-1]
            if start!=end:
                item.update(start=start,end=end)
        else:
            item["brushes"].append({**stroke,"mode":"add" if mode=="mask_add" else "erase"})
        try:
            layers=self.portrait["masks"].copy()
            layers[self.active_layer]=item
            self.portrait=recipe.validate_portrait_state({**self.portrait,"masks":layers})
            self.refresh_layers()
        except ValueError as exc:
            self.error(str(exc))
            return
        self.commit()
        self.request_render()

    def activate_special(self,key,help_text):
        self.canvas.tool=key
        self.tool_status.setVisible(True)
        self.tool_hint.setText(help_text)
        self.canvas.compare=False
        self.compare_button.setChecked(False)
        self.compare_button.setEnabled(False)
        self.sync_tool_buttons()

    def activate_tool(self,index):
        if self.doc is None or self.locked():
            return
        if self.workspace_stack.currentIndex()!=1:
            self.set_workspace(1)
        if index in range(1,9):
            self.tabs.setCurrentIndex(6)
        self.brush_mode.setCurrentIndex(index)
        if index in (3,4):
            QTimer.singleShot(0,lambda:self.tabs.widget(6).ensureWidgetVisible(self.spot_area,0,9))
        if index==0:
            self._brush_mode(0)
        self.sync_tool_buttons()

    def finish_tool(self):
        if hasattr(self,"brush_mode"):
            self.brush_mode.setCurrentIndex(0)
            self._brush_mode(0)
            self.sync_tool_buttons()

    def sync_tool_buttons(self):
        if self.canvas.tool!="pan":
            self.set_focus_view(False)
        for key,b in self.toolbar_tools.items():
            if b.isCheckable() and key!="grid":
                b.setChecked(self.canvas.tool==key)
        if hasattr(self,"mask_draw"):
            self.mask_draw.setChecked(self.canvas.tool=="mask_add")
            self.mask_sub.setChecked(self.canvas.tool=="mask_erase")

    def toggle_histogram(self):
        self.histogram.setVisible(self.histogram_button.isChecked())
        self.meter.setVisible(self.histogram_button.isChecked())

    def toggle_grid(self):
        self.canvas.show_grid=self.toolbar_tools["grid"].isChecked()
        self.canvas.update()

    def zoom_menu(self):
        from PySide6.QtWidgets import QMenu
        menu=QMenu(self)
        menu.addAction("适合窗口",lambda:self.canvas.set_native(False))
        for ratio in (.125,.25,.5,1.,2.,4.):
            menu.addAction(f"{ratio*100:g}%",lambda checked=False,r=ratio:self.canvas.set_zoom(r,keep_detail=True))
        menu.exec(self.zoom_label.mapToGlobal(self.zoom_label.rect().bottomLeft()))

    def pick_white(self):
        if self.doc is None or self.locked():
            return
        active=self.canvas.tool=="picker"
        self.finish_tool()
        if not active:
            self.focus_white_balance()
            self.activate_special("picker","点击原片中的中性灰或白色物体，避开过曝区域")

    def consume_pick(self,mode,point):
        if self.locked() or not self.doc:
            return
        if mode=="color_pick":
            self.finish_tool()
            self.layer_choice("start",point)
            return
        from .raw_balance import neutral_patch
        try:
            patch=neutral_patch(self.preview,point,self.wb_diameter.currentData())
        except ValueError as error:
            self.statusBar().showMessage(str(error),6200)
            return
        self.finish_tool()
        self._apply_white_balance(patch,"已按中性灰取样，可继续微调冷暖和色调")

    def edit_masks(self):
        if self.doc is None or self.locked():
            return
        self.set_workspace(1)
        self.tabs.setCurrentIndex(6)
        self.tabs.currentWidget().verticalScrollBar().setValue(0)
        self.mask_kind.setFocus()

    def source_size(self):
        if self.doc is None:
            return 1,1
        return (int(self.doc.metadata.get("original_width",self.doc.width)),
                int(self.doc.metadata.get("original_height",self.doc.height)))

    def edit_frame(self):
        from .frame_dialog import FrameDialog
        if self.doc is None or self.locked():
            return
        self.finish_tool()
        self.commit()
        params,state=self.snapshot()
        params.update(film_border="none",film_date=False,film_leak=0.)
        state.pop("frame",None)
        proxy=engine.prepare_preview(self.preview,1440)
        def work():
            return engine.render_with_alpha(proxy,params,portrait_state=state)
        def ready(preview):
            dlg=FrameDialog(self,*preview)
            if dlg.exec():
                self.portrait=recipe.validate_portrait_state({**self.portrait,"frame":dlg.frame})
                self.canvas.sample_point=self.canvas.sample_display=None
                self.canvas.set_native(False)
                self.commit()
                self._sync_controls()
                self.request_render()
        self.queue_job("compose",work,ready,"准备完整构图…")

    def sync_inspector(self):
        self._file_caption()
        self._selection_ui()
        self.update_report()
        self.refresh_layers()
        self.refresh_spots()
        self.refresh_wheel()
        self.sync_tool_buttons()
        self.canvas.show_mask=self.mask_check.isChecked() or (
            self.tabs.currentIndex()==6 and self.overlay_toggle.isChecked() and self.current_layer() is not None)
        self.canvas.set_protect(self.portrait.get("liquify_protect",[]))
        for k,w in self.trim_buttons.items():
            if self.params.get(k) and not w.isChecked():
                w.setChecked(True)
        self._film_controls()
        self._sync_optics()
        self._sync_white_balance()
        self._sync_people()
        self._display_tools()

    def _film_controls(self):
        automatic=self.params["film_auto_paper"]
        stock=self.params["film_stock"]
        direct=stock in self.direct_stocks
        if automatic and not direct:
            target=self.film_papers_for.get(stock)
            idx=self.film_paper.findData(target)
            if idx>=0:
                self.film_paper.setCurrentIndex(idx)
        self.film_auto_paper.setEnabled(not direct and self.film_available)
        self.film_paper.setEnabled(not (automatic or direct) and self.film_available)
        self.film_paper.setVisible(not direct)
        self.film_auto_paper.setText("反转片直扫，无需相纸" if direct else "使用匹配相纸")
        for key in ("film_amount","film_exposure","film_print_warmth","film_print_tint","film_contrast","film_grain","film_halation"):
            self.controls[key].setEnabled(self.film_available and self.params["film_enabled"])
        self.grain_size.setEnabled(self.film_available and self.params["film_enabled"])
        self.film_check.setEnabled(self.film_available or self.params["film_enabled"])
        self.film_stock.setEnabled(self.film_available)
        self.film_auto_exposure.setEnabled(self.film_available)
        self.film_stock.setToolTip(self.film_backend_text)
        self._sync_film_selection()

    def _sync_film_selection(self):
        from .film_presets import selected
        preset=selected(self.params)
        self._highlight_cards("film",preset)
        stock=self.params["film_stock"]
        enabled=self.film_available and self.doc is not None
        if hasattr(self,"smart_film_strength"):
            self.smart_film_strength.setEnabled(enabled and self.params["film_enabled"])
            self.film_off.setEnabled(bool(self.params["film_enabled"]))
            self.film_review.setEnabled(enabled)
            self.film_contact.setEnabled(enabled)
        custom=self.params["film_enabled"] and preset is None
        stock_index=self.film_stock.findData(stock)
        stock_name=self.film_stock.itemText(stock_index).strip() if stock_index>=0 else stock
        label=(f"自定义胶片 · {stock_name}" if custom else "选择一套真实胶片冲印方案")
        for combo in (getattr(self,"home_film_presets",None),getattr(self,"smart_film_presets",None),getattr(self,"film_presets_combo",None)):
            if combo is not None:
                combo.blockSignals(True)
                title=label if combo is self.smart_film_presets else ("自定义胶片" if custom else "胶片预设")
                if combo.itemText(0)!=title:
                    combo.setItemText(0,title)
                tooltip=label if custom else None
                if combo.itemData(0,Qt.ItemDataRole.ToolTipRole)!=tooltip:
                    combo.setItemData(0,tooltip,Qt.ItemDataRole.ToolTipRole)
                combo.setCurrentIndex(max(0,combo.findData(preset)))
                combo.setEnabled(enabled)
                combo.blockSignals(False)

    def _display_tools(self):
        i=self.tabs.currentIndex()
        self.dir_bar.setVisible(i==2)
        self.person_bar.setVisible(i in (0,1,5) or (i==2 and self.direction_tab not in ("film","filter")))
        self.mode_title.setText({0:"皮肤精修",1:"头发调整",2:"智能精修",3:"光线与画质",4:"专业调色",
                                 5:"五官与形体",6:"局部修饰",7:"胶片冲印",8:"液化"}.get(i,""))
        self.mode_hint.setText({0:"肤质与肤色",1:"发丝与轮廓",2:"本机分析",3:"基础显影",4:"sRGB",5:"按人调整",
                                6:"按原片定位",7:"本地处理",8:"笔画可撤销"}.get(i,""))
        if i==2 and self.direction_tab in ("film","filter"):
            self.mode_title.setText("胶片预设" if self.direction_tab=="film" else "创意滤镜")
            self.mode_hint.setText("全图预览")
        if i!=6 and self.overlay_toggle.isChecked():
            self.overlay_toggle.setChecked(False)
            self.canvas.show_mask=self.mask_check.isChecked()
            if self.doc:
                self.request_render()
        if i not in (0,6) and self.mask_check.isChecked():
            self.mask_check.setChecked(False)
        if self.canvas.tool=="pan":
            self.canvas.compare=self.compare_button.isChecked()

    def _sync_people(self):
        from .people import match_face
        from .canvas import rgb_image
        from PySide6.QtGui import QPixmap,QIcon
        from PySide6.QtCore import QSize
        state=self.portrait
        self.face_zoom_button.setEnabled(bool(self.doc and state.get("face")))
        self.face_zoom_button.setChecked(self.canvas.face_bookmark is not None)
        count=len(self.faces)
        # Keep the subject switcher on one row. Larger groups can select
        # any detected face without pushing the rightmost avatars offscreen.
        self.face_info.setVisible(not count or (count==1 and state.get("face") is not None))
        self.apply_people.setVisible(count>1)
        self.subject_select.setFixedWidth(106 if count>1 else 156)
        self.face_select.setVisible(count>2 or (count==1 and state.get("face") is None))
        self.person_icons.setVisible(count==2)
        key=(self.current_path,tuple(tuple(f.get("bbox",())) for f in self.faces))
        if self._person_key!=key and self.preview is not None:
            self._person_key=key
            while self.people_layout.count():
                prev=self.people_layout.takeAt(0).widget()
                if prev:
                    prev.deleteLater()
            self.person_buttons=[]
            if len(self.faces)==2:
                for i,face in enumerate(self.faces):
                    x,y,w,h=face["bbox"]
                    pw,ph=self.preview.width,self.preview.height
                    r=max(w*pw,h*ph)*.66
                    cx,cy=(x+w/2)*pw,(y+h/2)*ph
                    arr=self.preview.rgb[max(0,int(cy-r)):int(cy+r+1),max(0,int(cx-r)):int(cx+r+1)]
                    pic=rgb_image(engine.linear_to_srgb(arr))
                    b=button("",lambda i=i:self._select_face(i+1),style="normal",tip=f"人物 {i+1}  ·  独立调整",check=True)
                    b.setFixedSize(34,35)
                    b.setIcon(QIcon(QPixmap.fromImage(pic)))
                    b.setIconSize(QSize(27,27))
                    self.people_layout.addWidget(b)
                    self.person_buttons.append(b)
        for i,b in enumerate(getattr(self,"person_buttons",())):
            b.setChecked(i<len(self.faces) and match_face(state.get("face"),self.faces[i]))
        if self.faces:
            n=next((i+1 for i,f in enumerate(self.faces) if match_face(f,state.get("face"))),0)
            self.face_info.setText(f"已定位 {count} 人" if count==1 else f"当前人物   {n} / {count}")
            self.person_bar.setAccessibleName(self.face_info.text())
        elif self.doc:
            self.face_info.setText("模型不可用 · 可手动修饰" if self.analysis_error else "未定位人脸 · 可手动修饰")
        else:
            self.face_info.setText("导入后自动检测人物")
        self.face_info.setToolTip(self.analysis_error if self.doc else "")
