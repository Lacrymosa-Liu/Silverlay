"""Face-selected hair adjustments and the optional hand retouch tools."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy

from PySide6.QtCore import QTimer,Qt,QSize
from PySide6.QtGui import QColor,QPainter,QPen,QBrush,QLinearGradient,QFontMetrics
from PySide6.QtWidgets import QCheckBox,QLabel,QGridLayout,QHBoxLayout,QSizePolicy,QPushButton

from . import hair_specs as spec,hair_pipeline,people


class Shade(QPushButton):
    """A tiny, source-specific rendering above each local dye name."""
    def __init__(self,key,title,colour):
        super().__init__()
        self.key=key
        self.caption=title
        self.chip=colour
        self.preview=None
        self.setFixedHeight(58)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Fixed)
        self.setCheckable(True)
        self.setAccessibleName(title)
        self.setToolTip(title)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        return QSize(48,58)

    def minimumSizeHint(self):
        return QSize(31,58)

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect=self.rect().adjusted(2,2,-2,-22)
        if self.isEnabled():
            active=self.isChecked() or self.hasFocus()
            c="#b8c9ff" if active else "#eceef1" if self.underMouse() else "#c0c0c9"
        else:
            active=False
            c="#666a74"
            p.setOpacity(.63)
        p.setPen(Qt.PenStyle.NoPen)
        if self.preview is not None:
            from PySide6.QtGui import QPainterPath
            path=QPainterPath()
            path.addRoundedRect(rect,4.,4.)
            p.save()
            p.setClipPath(path)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            rh=rect.width()/max(1,rect.height())
            im=self.preview
            sw,sh=im.width(),im.height()
            iw=min(sw,round(sh*rh))
            ih=min(sh,round(sw/rh))
            p.drawImage(rect,im,im.rect().adjusted((sw-iw)//2,(sh-ih)//2,-(sw-iw)//2,-(sh-ih)//2))
            p.restore()
        else:
            brush=QLinearGradient(1,1,self.width()-2,rect.height())
            for where,adjust in ((0.,.52),(.28,.88),(.43,1.26),(.48,1.07),(.53,1.19),(.73,.74),(1.,.52)):
                color=QColor(self.chip)
                brush.setColorAt(where,color.lighter(int(adjust*100)))
            p.setBrush(QBrush(brush))
            p.drawRoundedRect(rect,4,4)
        if active or self.underMouse():
            p.setPen(QPen(QColor(c),1.8 if active else 1.))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-1,-1,1,1),5,5)
        font=p.font()
        font.setPixelSize(11)
        p.setFont(font)
        p.setPen(QColor(c))
        text=QFontMetrics(font).elidedText(self.caption,Qt.TextElideMode.ElideRight,self.width()-1)
        p.drawText(0,self.height()-20,self.width(),19,Qt.AlignmentFlag.AlignCenter,text)
        p.end()


SECTIONS=("发型","去碎发","发质","发色","手动")
CHECKS=(("hairline_auto","hair_volume","hair_part"),("stray_skin","stray_auto"),
        ("hair_colour",),("hair_colour",),())
COMPONENTS=hair_pipeline.COMPONENTS


def hint(title):
    label=QLabel(title)
    label.setWordWrap(True)
    label.setObjectName("muted")
    label.setStyleSheet("color:#a4a8b4;font-size:11px;")
    return label


class HairWorkspace:
    def _hair_control(self,layout,key,name=None):
        self._add_control(layout,key,name or spec.LABELS[key],*spec.RANGES[key])
        c=self.controls[key]
        c.setToolTip(spec.HELP[key])
        c.label.setToolTip(spec.HELP[key]+"\n双击名称复位")

    def _build_hair(self):
        from .ui import Adjustment,ScrollComboBox
        from .hair_finish import LABELS
        from .recipe import HAIR_RANGES
        self._hair_result=OrderedDict()
        self._hair_job=None
        self._hair_pending=None
        self._hair_slot=0
        self._hair_timer=QTimer(self)
        self._hair_timer.setSingleShot(True)
        self._hair_timer.timeout.connect(self._next_hair_check)
        root=self._tab("头发")
        shape,clean,texture,colour,manual=self._subpages(root,SECTIONS,stop_tool=True)
        self._hair_info={}
        self._hair_reset={}
        self._hair_links={}
        for n,name in enumerate(SECTIONS):
            btn=self.subnav_buttons[name]
            btn.clicked.connect(lambda _checked=False,number=n:self._hair_focus(number))
        for n,layout in enumerate([shape,clean,texture,colour]):
            row=QHBoxLayout()
            self._hair_info[n]=label=hint("")
            label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
            label.setMinimumHeight(26)
            row.setContentsMargins(4,1,2,0)
            row.addWidget(label,1)
            keys=(("hair_part_fill",*spec.SHAPE),spec.REPAIR[1:],spec.FINISH[:3],
                  ("hair_root_balance","hair_dye","hair_dye_amount"))[n]
            reset=self._button("复位",lambda _=False,k=keys:self.reset_group(k))
            reset.setObjectName("quiet")
            reset.setFixedWidth(49)
            reset.setToolTip("只复位当前人物的"+SECTIONS[n])
            row.addWidget(reset)
            self._hair_reset[n]=reset
            layout.addLayout(row)

        self._section(shape,"发际线与发缝")
        self._hair_control(shape,"hairline_auto","发际线   降低 ← → 抬高")
        self._hair_control(shape,"hair_part_fill")
        self._section(shape,"颅顶")
        self._hair_control(shape,"hair_crown","整体蓬松")
        self._hair_control(shape,"hair_crown_top")
        self._section(shape,"两侧发量")
        self._hair_link(shape,"hair_volume_left","hair_volume_right","左右联动",True)
        self._hair_control(shape,"hair_volume_left")
        self._hair_control(shape,"hair_volume_right")

        self._section(clean,"去碎发")
        self._hair_link(clean,"hair_stray_face","hair_stray_background","两区联动",False)
        self._hair_control(clean,"hair_stray_face","人物区域")
        self._hair_control(clean,"hair_stray_background","背景区域")
        self._section(clean,"局部擦回")
        self.hair_recovery_kind=ScrollComboBox()
        for k,name in (("stray","碎发"),("part","发缝填充"),("color","发质与发色"),
                       ("all","全部自动修补与发色")):
            self.hair_recovery_kind.addItem("恢复"+name,k)
        self.hair_recovery_kind.currentIndexChanged.connect(self._sync_recovery)
        clean.addWidget(self.hair_recovery_kind)
        self.recover_button=self._button("擦回原有发丝",lambda: self.brush_mode.setCurrentIndex(
                                             0 if self.canvas.tool=="hair_restore" else 18))
        self.recover_button.setCheckable(True)
        clean.addWidget(self.recover_button)
        self.recover_size=Adjustment("笔刷半径 · 图宽 %",.1,10.,.1)
        self.recover_size.set_value(1.4)
        self.recover_amount=Adjustment("擦回力度",0,100)
        self.recover_amount.set_value(100)
        for c in (self.recover_size,self.recover_amount):
            c.changing.connect(lambda _:self._update_brush_settings())
            clean.addWidget(c)
        self.clear_hair_recovery=self._button("清除擦回记录",self._clear_recovery)
        clean.addWidget(self.clear_hair_recovery)
        clean.addWidget(hint("沿要保留的位置涂抹。只恢复选中的效果，其他精修不变。"))

        self._section(texture,"当前人物")
        for k in spec.FINISH[:3]:
            self._hair_control(texture,k)
        texture.addWidget(hint("光泽跟随原片反光，发丝整理减弱发束内横穿的乱丝。"))
        self._section(texture,"全图发质与色调")
        texture.addWidget(hint("以下调整作用于照片中所有人的头发，也包含一键精修的全图发色。"))
        for k,t in LABELS.items():
            self._add_control(texture,k,("全图 · "+t),*HAIR_RANGES[k])
        texture.addWidget(self._button("复位全图发质与色调",lambda:self.reset_group(LABELS)))
        self.controls["hair_gloss"].parentWidget().section_header.setChecked(False)

        self._section(colour,"发色统一")
        self._hair_control(colour,"hair_root_balance","跟随发尾 ← → 跟随发根")
        self._section(colour,"染发")
        self._hair_control(colour,"hair_dye_amount")
        self.swatch_grid=QGridLayout()
        self.swatch_grid.setSpacing(4)
        self.hair_swatches={}
        self._swatch_key=None
        for i,(k,(title,colour0,*_)) in enumerate({"none":("原色","#636574"),**spec.SWATCHES}.items()):
            btn=Shade(k,title,colour0)
            btn.clicked.connect(lambda _=False,key=k:self._select_dye(key))
            self.hair_swatches[k]=btn
            j=i+1 if i else 0
            self.swatch_grid.addWidget(btn,j//5,j%5,1,1 if i else 2)
        for i in range(5):
            self.swatch_grid.setColumnStretch(i,1)
        colour.addLayout(self.swatch_grid)
        colour.addWidget(hint("色样用原片试染，选中后可继续调整程度。按住原片键核对发缘与肤色。"))
        self._hair_manual(manual)
        root.addStretch()

    def _hair_link(self,layout,left,right,title,checked):
        toggle=QCheckBox(title)
        toggle.setChecked(checked)
        toggle.setToolTip("开启后，继续调整任一滑杆时同步另一侧。各自的已有记录保持不变。")
        self._hair_links[left]=(right,toggle)
        self._hair_links[right]=(left,toggle)
        layout.addWidget(toggle)
        if left=="hair_volume_left":
            self.hair_volume_lock=toggle
        else:
            self.stray_lock=toggle

    def _select_dye(self,key):
        if not self.doc or self.locked() or not self.portrait.get("face"):
            return
        self.commit()
        self.params["hair_dye"]=key
        if key=="none":
            self.params["hair_dye_amount"]=0.
        elif not self.params["hair_dye_amount"]:
            self.params["hair_dye_amount"]=78.
        self.portrait=hair_pipeline.with_context(self.params,self.portrait,self.faces)
        self._sync_controls()
        self.commit()
        self.request_render()

    def _hair_changed(self,key,value):
        if key not in spec.RANGES:
            return
        self.portrait=hair_pipeline.with_context(self.params,self.portrait,self.faces)
        if key in self._hair_links:
            sibling,toggle=self._hair_links[key]
            if toggle.isEnabled() and toggle.isChecked() and self.controls[sibling].isEnabled():
                self.params[sibling]=value
                self.controls[sibling].set_value(value)
        self._sync_recovery()

    def _sync_recovery(self,*_):
        target=self.hair_recovery_kind.currentData()
        keys={"stray":("hair_stray_background","hair_stray_face"),"part":("hair_part_fill",),
              "color":spec.FINISH,"all":spec.SURFACE}.get(target,())
        ok=spec.any_person(self.params,self.portrait,keys)
        if not ok and self.canvas.tool=="hair_restore":
            self.brush_mode.setCurrentIndex(0)
        self.recover_button.setEnabled(ok)
        self.recover_button.setToolTip("恢复所选效果之前的像素" if ok else "请先应用选中的自动头发效果")
        count=sum(r["target"]==target for r in self.portrait.get("hair_restore",()))
        self.clear_hair_recovery.setEnabled(bool(count))
        self.clear_hair_recovery.setText(f"清除这组擦回记录  ·  {count}")

    def _clear_recovery(self):
        if self.locked() or not self.doc:
            return
        target=self.hair_recovery_kind.currentData()
        rows=[r for r in self.portrait.get("hair_restore",()) if r["target"]!=target]
        if rows:
            self.portrait["hair_restore"]=rows
        else:
            self.portrait.pop("hair_restore",None)
        self._sync_controls()
        self.commit()
        self.request_render()

    def _hair_focus(self,index):
        self._hair_slot=index
        self._sync_hair()

    def _sync_hair(self):
        if not hasattr(self,"_hair_timer") or not hasattr(self,"hair_swatches"):
            return
        self._sync_recovery()
        p=self.params
        face=self.portrait.get("face")
        has=bool(face and self.doc is not None)
        if self.tabs.currentIndex()!=1 or self._hair_slot==4 or self._disposed:
            self._hair_timer.stop()
            self._hair_pending=None
            return
        from .batch import person_key
        idx=self._hair_slot
        label=self._hair_info[idx]
        others=[]
        key=None
        if has:
            others=[f for f in people.photo_faces(self.portrait,self.faces) if not people.match_face(f,face)]
            key=(id(self.doc),self.doc.source_hash,self.doc.width,self.doc.height,
                 person_key(face),tuple(person_key(f) for f in others))
        if self._swatch_key!=key:
            self._swatch_key=key
            for b in self.hair_swatches.values():
                b.preview=None
                b.update()
        info=self._hair_result.get(key,{})
        blocked={k:v for _,m in info.values() for k,v in m.items()}
        for k in spec.RANGES:
            c=self.controls[k]
            allow=has and (k not in blocked or bool(p[k]))
            if k=="hair_dye_amount":
                allow=allow and p["hair_dye"]!="none"
            c.setEnabled(allow)
            tip=blocked.get(k) or spec.HELP[k]
            c.setToolTip(tip)
            c.label.setToolTip(tip+"\n双击名称复位")
            c.label.setStyleSheet("color:"+("#D5D6DB" if allow else "#888b94")+";font-size:12px;")
        for k,btn in self.hair_swatches.items():
            btn.setChecked(p["hair_dye"]==k)
            btn.setEnabled(has and (k=="none" or "hair_dye_amount" not in blocked))
        for k,(other,toggle) in self._hair_links.items():
            toggle.setEnabled(self.controls[k].isEnabled() and self.controls[other].isEnabled())
            toggle.setVisible(toggle.isEnabled())
        self._hair_reset[idx].setEnabled(has)
        need=[m for m in CHECKS[idx] if m not in info]
        if idx==3 and has and "hair_colour" in info and "hair_dye_amount" not in blocked:
            if self.hair_swatches["none"].preview is None and "swatches" not in info:
                need.append("swatches")
        self._hair_pending=(key,self.doc,face,others,need[0]) if need and has else None
        if not has:
            text="请先定位人物，可用手动工具局部修补"
        elif need:
            text="正在定位发缘…" if idx!=3 else "正在准备发色预览…"
        else:
            known=[k for m in CHECKS[idx] for k in COMPONENTS[m] if k not in blocked]
            text=(" · ".join({"hairline_auto":"发际线","hair_part_fill":"发缝",
                   "hair_crown":"颅顶","hair_volume_left":"左侧","hair_volume_right":"右侧",
                   "hair_stray_face":"人物","hair_stray_background":"背景"}.get(k,spec.LABELS[k])
                   for k in known if k!="hair_crown_top")+"可调" if known else
                  next((blocked[k] for m in CHECKS[idx] for k in COMPONENTS[m] if k in blocked),"没有可调整的发区"))
            if known and idx in (2,3):
                text="按当前人物发区调整" if idx==2 else ("原色" if p["hair_dye"]=="none" else
                        spec.SWATCHES[p["hair_dye"]][0]+"  ·  当前人物")
        if idx in (0,1) and has and not need:
            if any(k in blocked and p.get(k) for m in CHECKS[idx] for k in COMPONENTS[m]):
                text="部分效果已暂缓，悬停查看原因"
        label.setText(text)
        label.setToolTip("\n".join(dict.fromkeys(msg for m,(msg,_) in info.items() if m in CHECKS[idx])))
        if self._hair_pending and self._hair_job is None:
            self._hair_timer.start(45)

    def _next_hair_check(self):
        """Serialize warming with thumbnail jobs without locking the main editor."""
        if self._hair_job or not self._hair_pending or self._disposed:
            return
        key,doc,face,others,module=self._hair_pending
        face,others=deepcopy((face,others))
        from .ui import Job
        def work():
            if module=="swatches":
                from .hair_colour import swatches
                return swatches(doc,face,others)
            return hair_pipeline.inspect_component(doc,face,others,module)
        job=Job("hair",work)
        self._hair_job=job,key,module
        job.signals.result.connect(self._hair_ready,Qt.ConnectionType.QueuedConnection)
        self.thumbnail_pool.start(job)

    def _hair_ready(self,kind,result,error):
        _,key,module=self._hair_job
        self._hair_job=None
        if self._disposed:
            return
        if module=="swatches":
            if self._swatch_key==key:
                from .canvas import rgb_image
                for k,button in self.hair_swatches.items():
                    if result and k in result:
                        button.preview=rgb_image(result[k])
                        button.update()
                if not result:
                    # A failed analysis cannot continually restart itself.
                    self._hair_result.setdefault(key,{})["swatches"]=("色样暂不可用",{})
        else:
            if error:
                message="暂不可用 · "+error[0]
                result=(message,{k:message for k in COMPONENTS[module]})
            self._hair_result.setdefault(key,{})[module]=result
            self._hair_result.move_to_end(key)
            while len(self._hair_result)>7:
                self._hair_result.popitem(last=False)
        self._sync_hair()

    def _hair_manual(self,manual):
        from .ui import Adjustment
        fill_page,cleanup_page,line_page=self._subpages(
            manual,["填充发缝","细丝修复","发际线"],stop_tool=True)
        hair=fill_page;self._section(hair,"填充发缝")
        hint=QLabel("按住 Alt 点击附近浓密的头发取样，再沿发缝涂抹。尽量选择走向、明暗相似的发丝。");hint.setWordWrap(True);hair.addWidget(hint)
        self.fill_button=self._button("取样并填充发缝",lambda:self.brush_mode.setCurrentIndex(14));self.fill_button.setCheckable(True);hair.addWidget(self.fill_button)
        self.fill_size=Adjustment("填充笔刷半径 · 原图像素",2,180,1);self.fill_size.set_value(24);self.fill_size.changing.connect(lambda _:self._update_brush_settings());hair.addWidget(self.fill_size)
        self.fill_strength=Adjustment("每笔填充力度",0,100);self.fill_strength.set_value(85);self.fill_strength.changing.connect(lambda _:self._update_brush_settings());hair.addWidget(self.fill_strength)
        self._add_control(hair,"hair_fill_amount","手绘填充力度",0,100)
        self.fill_info=QLabel("还没有发缝填充笔画");hair.addWidget(self.fill_info)
        hair.addWidget(self._button("清除发缝填充",lambda:self._clear_manual(("hair_fill",))))
        hair=cleanup_page;self._section(hair,"去碎发")
        hint=QLabel("放大后沿要去掉的细碎发丝用细笔描画，逐小段局部修复；复杂背景请结合原图检查。");hint.setWordWrap(True);hair.addWidget(hint)
        self.cleanup_button=self._button("涂抹碎发",lambda:self.brush_mode.setCurrentIndex(13));self.cleanup_button.setCheckable(True);hair.addWidget(self.cleanup_button)
        self.hair_candidates_button=self._button("框选碎发候选（逐条确认 / CPU）",self._hair_candidates)
        hair.addWidget(self.hair_candidates_button)
        self.guided_hair_button=self._button("沿线预览 · 单笔确认（实验）",self._guided_hair_review)
        self.guided_hair_button.setObjectName("guidedHairButton")
        self.guided_hair_button.setToolTip("先粗描一小段，只看建议；满意后再写入配方。")
        hair.addWidget(self.guided_hair_button)
        self.cleanup_size=Adjustment("去碎发笔刷半径 · 原图像素",1,60,1);self.cleanup_size.set_value(4)
        self.cleanup_size.changing.connect(lambda _:self._update_brush_settings());hair.addWidget(self.cleanup_size)
        self._add_control(hair,"hair_cleanup_amount","手绘碎发力度",0,100)
        self.hair_info=QLabel("还没有去碎发笔画");hair.addWidget(self.hair_info)
        hair.addWidget(self._button("清除去碎发笔画",lambda:self._clear_manual(("hair_cleanup",))))
        hair=line_page;self._section(hair,"发际线高低")
        hint=QLabel("保留旧版手描配方的方向。要自动识别请切到「发型」。\n只移动原有头发，定位线周围会平滑变形。");hint.setWordWrap(True);hair.addWidget(hint)
        self.hairline_button=self._button("描出发际线",lambda:self.brush_mode.setCurrentIndex(12));self.hairline_button.setCheckable(True);hair.addWidget(self.hairline_button)
        self._add_control(hair,"hairline_shift","手绘位移  提高 ← → 降低")
        self.hairline_radius=Adjustment("影响范围 · 图宽 %",.5,20,.1);self.hairline_radius.set_value(.8)
        self.hairline_radius.changing.connect(self._hair_radius);self.hairline_radius.committed.connect(self.commit);hair.addWidget(self.hairline_radius)
        self.hair_show=QCheckBox("显示定位线与影响范围");self.hair_show.setChecked(True);self.hair_show.toggled.connect(self._hair_guide_toggle);hair.addWidget(self.hair_show)
        hair.addWidget(self._button("清除发际线调整",self._clear_hairline))
        hair=manual
        hair.addWidget(self._button("完成涂抹 · 查看效果",self._finish_hair_tool))
        hint=QLabel("100% 查看细节；按住鼠标中键可拖动画面。\n每次描线与涂抹都可撤销。复杂背景建议分小段处理。");hint.setWordWrap(True);hint.setStyleSheet("color:#93a6b3;font-size:11px;");hair.addWidget(hint)
