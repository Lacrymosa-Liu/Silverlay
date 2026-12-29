"""Desktop dialogs for scoped edits and delivery."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
import time

from PySide6.QtCore import Qt,QSize,QUrl,Signal
from PySide6.QtGui import QColor,QDesktopServices,QPixmap
from PySide6.QtWidgets import (QAbstractItemView,QCheckBox,QComboBox,QDialog,QFileDialog,QFormLayout,
                              QFrame,QGridLayout,QHBoxLayout,QHeaderView,QLabel,QLineEdit,QListWidget,QScrollArea,
                              QListWidgetItem,QMenu,QMessageBox,QPlainTextEdit,QProgressBar,QPushButton,QSpinBox,QStyledItemDelegate,
                              QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget)

from . import batch,sync
from .analysis import INTENTS
from .commercial import INTENTS as STUDIO_INTENTS,MAKEUP_CHOICES
from .shell import button,label,hline,box


def choice(values):
    from .ui import ScrollComboBox
    w=ScrollComboBox()
    for key,name in values:
        w.addItem(name,key)
    return w


def dialog_height(owner):
    """Use the current monitor's work area, leaving room for the window frame."""
    return owner.screen().availableGeometry().height()-48


class Panel(QDialog):
    def __init__(self,owner,title,subtitle="",width=480,*,scrollable=False):
        super().__init__(owner)
        self.setWindowTitle("Silverlay  ·  "+title)
        self.owner=owner
        self.setMinimumWidth(width)
        self.root=QVBoxLayout(self)
        self.root.setContentsMargins(22,20,22,18)
        self.root.setSpacing(12)
        self.body=self.root
        self.settings_scroll=None
        available=dialog_height(owner or self) if scrollable else None
        if scrollable and available<655:
            # Keep the title, cancel and primary actions out of the scrolling
            # area. Respect the work area of the window's current screen.
            self.root.setContentsMargins(15,10,15,10)
            self.root.setSpacing(7)
            heading=QHBoxLayout()
            heading.addWidget(label(title,"largeTitle"),1)
            cue=label("向下滚动查看更多设置","hint")
            heading.addWidget(cue)
            self.root.addLayout(heading)
            self.settings_scroll=QScrollArea()
            self.settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.settings_scroll.setWidgetResizable(True)
            self.settings_scroll.setAccessibleName(title+"设置")
            self.settings_scroll.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            content=QWidget()
            self.body=QVBoxLayout(content)
            self.settings_scroll.setWidget(content)
            self.settings_row=QHBoxLayout()
            self.settings_row.setSpacing(12)
            self.settings_row.addWidget(self.settings_scroll,1)
            self.root.addLayout(self.settings_row,1)
            bar=self.settings_scroll.verticalScrollBar()
            def hint(*_):
                cue.setVisible(bar.maximum()>0)
                cue.setText("向上滚动查看前面的设置" if bar.value()==bar.maximum() else "向下滚动查看更多设置")
            self.settings_scroll.setToolTip("滚轮或 Page Up / Page Down 查看更多设置")
            bar.rangeChanged.connect(hint)
            bar.valueChanged.connect(hint)
            hint()
            self.resize(width+12,max(350,available))
        else:
            self.root.addWidget(label(title,"largeTitle"))
        if subtitle:
            tip=label(subtitle)
            tip.setWordWrap(True)
            self.body.addWidget(tip)

    def footer(self,ok,fn=None,cancel="取消"):
        if self.settings_scroll:
            self.body.setContentsMargins(2,2,10,3)
        self.root.addWidget(hline())
        row=QHBoxLayout()
        self.footer_row=row
        self.root.addLayout(row)
        row.addStretch()
        row.addWidget(button(cancel,self.reject))
        self.ok=button(ok,fn or self.accept,style="primary")
        self.ok.setDefault(True)
        row.addWidget(self.ok)


class SelectionPreview(QWidget):
    """Identify the source and targets using the gallery's local thumbnails."""
    def __init__(self,editor,*,reference=False):
        super().__init__()
        self.editor=editor
        self.paths=editor.selected_paths()
        self.master=editor.current_path
        self.reference=None
        row=QHBoxLayout(self)
        row.setContentsMargins(0,0,0,0)
        row.setSpacing(5)
        self.frames=[]
        for _ in range(5):
            frame=label("…","selectionPhoto")
            frame.setAlignment(Qt.AlignmentFlag.AlignCenter)
            frame.setFixedSize(52,54)
            self.frames.append(frame)
            row.addWidget(frame)
        self.title=label("","cardTitle")
        self.note=label("","count")
        text=QVBoxLayout()
        text.setSpacing(3)
        text.addWidget(self.title)
        text.addWidget(self.note)
        row.insertLayout(1,text,1)
        self.more=label("","count")
        row.addWidget(self.more)
        editor.thumbs.changed.connect(self.refresh)
        self.select(reference)

    def select(self,reference):
        if self.reference==reference:
            return
        self.reference=reference
        master=self.master if reference else None
        targets=[p for p in self.paths if p!=master]
        name="主图   "+Path(master).name if master else f"已选 {len(targets)} 张"
        self.title.setText(self.title.fontMetrics().elidedText(name,Qt.TextElideMode.ElideMiddle,193))
        self.title.setToolTip(master or name)
        self.note.setText(f"主图不变   →   处理 {len(targets)} 张" if master else "逐张分析，保留各自的构图和笔迹")
        self.more.setVisible(len(targets)>4)
        self.more.setText(f"+{len(targets)-4}")
        self.visible_paths={}
        for i,frame in enumerate(self.frames):
            path=master if i==0 else targets[i-1] if i<=len(targets) else None
            frame.setVisible(bool(path))
            if path:
                frame.setToolTip(path)
                frame.setAccessibleName(("主图 " if not i else "目标 ")+Path(path).name)
                self.visible_paths[path]=frame
                self.refresh(path)

    def refresh(self,path):
        frame=self.visible_paths.get(path)
        if frame is None:
            return
        pix=self.editor.thumbs.get(path)
        if pix is not None:
            frame.setPixmap(pix.scaled(50,52,Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation))
        else:
            frame.setText("×" if path in self.editor.thumbs.errors else "…")


class Groups(Panel):
    def __init__(self,owner,purpose="sync",count=0):
        from . import preset_options
        self.purpose=purpose
        # The save dialog can be parented to the library. Always read the
        # actual editor's photo, active person and history.
        self.editor=owner if hasattr(owner,"params") else owner.owner
        title={"sync":"同步参数","save":"保存预设","people":"同步到照片中的所有人"}[purpose]
        note="" if purpose=="sync" else "人物定位、人物方案、裁剪和手动笔迹保留在各自照片中。"
        super().__init__(owner,title,note,574,scrollable=True)
        self.body.setContentsMargins(22,15,22,14)
        self.body.setSpacing(6)
        if purpose=="sync":
            self.selection=SelectionPreview(self.editor,reference=True)
            self.body.addWidget(self.selection)
        self.name=QLineEdit()
        self.name.setObjectName("field")
        if purpose=="save":
            self.name.setPlaceholderText("预设名称")
            self.name.setMaxLength(60)
            self.body.addWidget(self.name)
        self.policies=preset_options.sources(self.editor)
        row=QHBoxLayout()
        row.addWidget(label("保存方式" if purpose=="save" else "同步方式"))
        self.mode=choice([("fixed","固定数值"),("adaptive","智能适配")])
        self.mode.setMinimumWidth(134)
        row.addWidget(self.mode)
        self.direction=choice([(i,preset_options.choice_label(row.title,row.policy))
                               for i,row in enumerate(self.policies)])
        self.mode.setAccessibleName("人像参数传递方式")
        self.direction.setAccessibleName("智能适配方向")
        row.addWidget(self.direction,1)
        self.fixed_note=label("按主图数值覆盖所选分组。" if purpose=="sync" else "保存所选分组的当前数值。","count")
        row.addWidget(self.fixed_note,1)
        self.body.addLayout(row)
        self.info=label("","accent")
        self.info.setWordWrap(True)
        self.body.addWidget(self.info)
        self.relative=QCheckBox()
        self.relative.setChecked(True)
        self.body.addWidget(self.relative)
        self.body.addWidget(hline())
        self.checks={}
        grid=self.grid=QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(1)
        self.body.addLayout(grid)
        selected=sync.DEFAULT_GROUPS if purpose!="people" else ("skin","body","features")
        for key,(text,_) in sync.GROUPS.items():
            if purpose=="people" and key not in sync.PERSON_GROUPS:
                continue
            c=QCheckBox(text)
            c.setStyleSheet("QCheckBox{background:transparent;}")
            c.setChecked(key in selected)
            if key=="raw_balance":
                from .raw_balance import available
                supported=available(getattr(self.editor,"doc",None))
                c.setEnabled(supported)
                if supported:
                    k=self.editor.params.get("raw_kelvin",0)
                    c.setText(f"RAW 色温 · {k} K" if k else "RAW 色温 · 拍摄时")
                c.setToolTip("仅对有机身校准的 RAW 生效。拍摄时使用每张目标原片各自的白平衡。"
                             if supported else "当前照片没有可迁移的 RAW 色温校准。")
            i=len(self.checks)
            self.checks[key]=c
            grid.addWidget(c,i//2,i%2)
            c.toggled.connect(self.update_state)
        self.person_title=label("人像分组   ·   逐人重算","accent")
        self.fixed_title=label("其他分组   ·   固定数值","count")
        self.person_title.setParent(self)
        self.fixed_title.setParent(self)
        row=QHBoxLayout()
        row.addWidget(button("全选",lambda:self.choose(self.checks)))
        row.addWidget(button("清空",lambda:self.choose([])))
        self.quick=button("只选光色",self.choose_scope)
        if purpose!="people":
            row.addWidget(self.quick)
            self.film_only=button("只选胶片",lambda:self.choose(["film"]))
            self.face_only=button("只选人像",lambda:self.choose(sync.FACE_GROUPS))
            row.addWidget(self.film_only)
            row.addWidget(self.face_only)
        row.addStretch()
        self.group_count=label("","accent")
        row.addWidget(self.group_count)
        self.body.addLayout(row)
        self.everyone=QCheckBox("逐人套用至所有已检测人物")
        self.everyone.setStyleSheet("QCheckBox{background:transparent;}")
        self.relative.setStyleSheet("QCheckBox{background:transparent;}")
        if purpose=="sync":
            self.body.addWidget(self.everyone)
        self.tip=label("","count")
        self.tip.setWordWrap(True)
        self.body.addWidget(self.tip)
        self.footer({"sync":f"同步 {count} 张","save":"保存预设","people":"应用"}[purpose])
        self.name.textChanged.connect(self.update_state)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.direction.currentIndexChanged.connect(self.change_direction)
        self.relative.toggled.connect(self.update_state)
        self._selections={"fixed":list(selected)}
        self._active_mode="fixed"
        self.change_mode()

    def groups(self):
        return [k for k,w in self.checks.items() if w.isEnabled() and w.isChecked()]

    def choose(self,keys):
        for k,c in self.checks.items():
            c.blockSignals(True)
            c.setChecked(c.isEnabled() and k in keys)
            c.blockSignals(False)
        self.update_state()

    def choose_scope(self):
        self.choose(sync.FACE_GROUPS if self.adaptive else ("light","color"))

    @property
    def adaptive(self):
        return self.mode.currentData()=="adaptive"

    def change_mode(self,*_):
        self._selections[self._active_mode]=self.groups()
        self._active_mode=self.mode.currentData()
        self.direction.setVisible(self.adaptive)
        self.fixed_note.setVisible(not self.adaptive)
        self.info.setVisible(self.adaptive)
        self.quick.setText("只选人像" if self.adaptive else "只选光色")
        if self.purpose!="people":
            self.film_only.setVisible(not self.adaptive)
            self.face_only.setVisible(not self.adaptive)
        for widget in (*self.checks.values(),self.person_title,self.fixed_title):
            self.grid.removeWidget(widget)
        self.person_title.setVisible(self.adaptive)
        self.fixed_title.setVisible(self.adaptive)
        if self.adaptive:
            self.grid.addWidget(self.person_title,0,0,1,2)
            for i,k in enumerate(("skin","features","shape","body")):
                self.grid.addWidget(self.checks[k],1+i//2,i%2)
            self.grid.addWidget(self.fixed_title,3,0,1,2)
            for i,k in enumerate(k for k in self.checks if k not in sync.FACE_GROUPS):
                self.grid.addWidget(self.checks[k],4+i//2,i%2)
        else:
            for i,c in enumerate(self.checks.values()):
                self.grid.addWidget(c,i//2,i%2)
        chosen=self._selections.get(self._active_mode)
        if chosen is None:
            # The fixed mode initially checks five global colour groups.
            # Switching to a portrait direction must not silently include them.
            chosen=self.policies[self.direction.currentIndex()].groups or list(sync.FACE_GROUPS)
        self.change_direction(chosen=chosen)

    def change_direction(self,*_,chosen=None):
        from .adaptive_preset import supported
        policy=self.policies[self.direction.currentIndex()].policy
        enabled=supported(policy) if self.adaptive else sync.FACE_GROUPS
        if chosen is None:
            chosen=self.groups()
            if not enabled.intersection(chosen):
                chosen.extend(enabled)
        for k,c in self.checks.items():
            if k in sync.FACE_GROUPS:
                c.setEnabled(k in enabled)
                if k=="shape":
                    c.setText("仅下颌轮廓" if self.adaptive and policy["scope"]=="outline"
                              else sync.GROUPS[k][0])
                c.setToolTip("按目标人物实测" if self.adaptive and k in enabled else
                             "此方向不调整该分组" if self.adaptive else "")
        self.choose(chosen)
        if self.isVisible():
            self.adjustSize()

    def update_state(self,*args):
        if not hasattr(self,"ok"):
            return
        from . import adaptive_preset as adaptive
        selected=self.groups()
        self.group_count.setText(f"已选 {len(selected)} 组")
        people=sync.FACE_GROUPS.intersection(selected)
        enabled=bool(people) if self.adaptive else bool(selected)
        self.ok.setEnabled(enabled and (self.purpose!="save" or bool(self.name.text().strip())))
        self.everyone.setEnabled(bool(sync.PERSON_GROUPS.intersection(selected)))
        changes={}
        amounts={}
        if self.adaptive:
            from . import mix
            source=self.policies[self.direction.currentIndex()]
            policy=source.policy
            amounts=adaptive.subset_mix(source.amounts or {},selected,policy)
            text=STUDIO_INTENTS[policy["intent"]]+"   ·   "+adaptive.describe(policy)
            self.info.setText(text)
            self.info.setToolTip(text)
            changes=adaptive.differences(self.editor.params,source.baseline,selected,policy,amounts)
            counts=[]
            if amounts:
                counts.append(f"{len(amounts)} 组分项力度")
            if changes:
                counts.append(f"{len(changes)} 项手动微调")
            self.relative.setText("保留应用后的 "+" 和 ".join(counts))
            details=[f"{mix.GROUPS[k]} {v:g}%" for k,v in amounts.items()]
            details.extend(f"{self.editor.control_title(k)} {v:+g}" for k,v in changes.items())
            self.relative.setToolTip("只作用于目标可用的同名参数，受姿态与幅度保护。\n"+"、".join(details))
            if not people:
                self.tip.setText("请选择至少一组可适配的人像参数。只传光色等固定值时，请使用固定数值。")
            elif self.relative.isChecked() and adaptive.muted(selected,policy,amounts):
                self.ok.setEnabled(False)
                self.tip.setText("所选人像分项力度均为 0。请改选分组或取消保留分项力度。")
            elif policy["scope"]=="outline":
                self.tip.setText("保留眉眼、鼻唇与额头。嘴部或下颌被遮挡时保留原比例。")
            else:
                self.tip.setText("保留各自的人物方案。未定位时跳过人像，遮挡时保留原比例。")
        elif self.purpose=="sync" and selected==["film"]:
            self.tip.setText("仅传递胶片与冲印设置，目标的滤镜、LUT 和人像精修保留。" if self.editor.params["film_enabled"]
                             else "主图未启用胶片。同步后会关闭目标照片的胶片效果。")
        else:
            self.tip.setText("目标人物的关键点和局部笔迹不变，未定位时跳过人像项。人像风格会拆分为实际参数。")
        self.relative.setVisible(bool(changes or amounts))

    def make_preset(self,name):
        if not self.adaptive:
            return sync.make_preset(name,self.editor.params,self.groups())
        from .adaptive_preset import subset_mix
        source=self.policies[self.direction.currentIndex()]
        keep=self.relative.isChecked()
        amounts=subset_mix(source.amounts or {},self.groups(),source.policy) if keep else {}
        return sync.make_preset(name,self.editor.params,self.groups(),strategy=source.policy,
                                baseline=source.baseline if keep else None,mix=amounts or None)


class AutoPanel(Panel):
    def __init__(self,owner,n):
        from . import beauty,treatments
        from .ui import Adjustment
        super().__init__(owner,"批量精修","",574,scrollable=True)
        self.body.setSpacing(9)
        self.selection=SelectionPreview(owner)
        self.body.addWidget(self.selection)
        self.count=n
        options=owner._choices()
        form=QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(7)
        self.body.addLayout(form)
        self.intent=choice(INTENTS.items())
        self.look=choice([("per_photo","逐人推荐"),*((k,v.name) for k,v in beauty.LOOKS.items())])
        self.look.setToolTip("逐人推荐会按每人当时的光线、表情和妆色重新选择。需要全组风格一致时，请指定一款。")
        self.form=choice([("follow","随风格"),("none","不改比例"),*((k,v[0]) for k,v in beauty.SHAPES.items())])
        self.makeup=choice(MAKEUP_CHOICES)
        for i,(name,w,key) in enumerate((("光色方案",self.intent,"intent"),("人像风格",self.look,"look"),
                ("脸型",self.form,"face_preset"),("妆容",self.makeup,"makeup"))):
            w.setCurrentIndex(max(0,w.findData(options[key])))
            w.setAccessibleName(name)
            form.addWidget(label(name),i//2,2*(i%2))
            form.addWidget(w,i//2,2*(i%2)+1)
        self.subject=choice([("stored","沿用各人设置"),*treatments.CHOICES])
        self.subject.setAccessibleName("人物处理方式")
        self.subject.setToolTip("指定方式仅替换每张的当前人物。合影中的其他人保留各自设置。")
        for i,(k,_) in enumerate(treatments.CHOICES,1):
            self.subject.setItemData(i,treatments.get(k).tip,Qt.ItemDataRole.ToolTipRole)
        form.addWidget(label("人物方案"),2,0)
        form.addWidget(self.subject,2,1,1,3)
        form.setColumnStretch(1,1)
        form.setColumnStretch(3,1)
        self.amount=Adjustment("整体力度",0,100,inline=True)
        self.shape=Adjustment("塑形力度",0,100,inline=True)
        self.paint=Adjustment("妆容浓度",0,100,inline=True)
        for w,reference in ((self.amount,owner.balanced_strength),(self.shape,owner.auto_shape),(self.paint,owner.auto_paint)):
            w.reset_value=reference.reset_value
            w.set_value(reference.number.value())
            self.body.addWidget(w)
        self.options={}
        groups=QGridLayout()
        groups.setVerticalSpacing(10)
        self.body.addLayout(groups)
        for i,(k,t) in enumerate((("include_light","光线与白平衡"),("include_face","肤质、五官与布光"),
                             ("include_detail","降噪与锐化"),("include_hair","发缝、碎发与柔顺"),
                             ("include_scene","人物、衣物与背景"),("all_people","分别调整各个人物"))):
            c=QCheckBox(t)
            c.setChecked(True if k=="all_people" else options[k])
            self.options[k]=c
            groups.addWidget(c,i//2,i%2)
            c.clicked.connect(self.changed)
        self.body.addWidget(hline())
        self.follow=QCheckBox("跟随主图光色")
        self.follow.setToolTip("主图保持原状。其他照片按各自可比区域匹配肤色亮度、白衣和背景。")
        self.follow_targets=[p for p in owner.selected_paths() if p!=owner.current_path]
        self.has_reference=bool(owner.doc and self.follow_targets)
        row=QHBoxLayout()
        row.addWidget(self.follow)
        master=label(Path(owner.current_path).name[:32] if owner.current_path else "未选择主图","hint")
        master.setToolTip(str(owner.current_path or ""))
        row.addWidget(master)
        row.addStretch()
        self.body.addLayout(row)
        self.follow_amount=Adjustment("匹配力度",0,100,inline=True)
        self.follow_amount.reset_value=82
        self.follow_amount.set_value(82)
        self.body.addWidget(self.follow_amount)
        self.follow.clicked.connect(self.changed)
        t=label("人物方案用于各张主角。试修时可逐人改选，遇到遮挡会限制塑形。","hint")
        t.setWordWrap(True)
        self.body.addWidget(t)
        self.intent.currentIndexChanged.connect(self.changed)
        self.form.currentIndexChanged.connect(self.changed)
        self.makeup.currentIndexChanged.connect(self.changed)
        self.footer("开始处理")
        self.proof_job=None
        self.proof=button("试修对照",self.review,"compare","normal",
            "在应用前并排试修，逐张指定人物方案、保留当前比例或跳过处理。")
        self.proof.setAutoDefault(False)
        self.footer_row.insertWidget(0,self.proof)
        self.amount.changing.connect(self.changed)
        self.changed()

    def changed(self,*args):
        portrait=self.intent.currentData()!="balance"
        face=portrait and self.options["include_face"].isChecked()
        commercial=self.intent.currentData() in STUDIO_INTENTS
        self.options["include_face"].setEnabled(portrait)
        self.options["all_people"].setEnabled(face or (portrait and self.options["include_hair"].isChecked()))
        self.options["include_hair"].setEnabled(portrait)
        self.options["include_scene"].setEnabled(commercial)
        self.follow.setEnabled(self.has_reference and commercial and self.options["include_scene"].isChecked())
        if not self.follow.isEnabled():
            self.follow.setChecked(False)
        self.follow_amount.setVisible(self.follow.isChecked())
        self.selection.select(self.follow.isChecked())
        self.ok.setText(f"处理 {len(self.follow_targets) if self.follow.isChecked() else self.count} 张")
        self.ok.setAccessibleName(self.ok.text())
        self.subject.setEnabled(commercial and face)
        self.look.setEnabled(commercial and face)
        self.form.setEnabled(commercial and face)
        self.shape.setEnabled(face and (not commercial or self.form.currentData()!="none"))
        self.makeup.setEnabled(commercial and face)
        self.paint.setEnabled(commercial and face and self.makeup.currentData()!="none")
        self.ok.setEnabled(bool(self.amount.number.value()) and any(
            c.isChecked() and c.isEnabled() for k,c in self.options.items() if k!="all_people"))
        self.proof.setEnabled(self.ok.isEnabled())

    def review(self):
        from .trial_dialog import TrialDialog
        follow=self.follow.isChecked()
        paths=self.follow_targets if follow else self.owner.selected_paths()
        if not paths:
            return
        master=self.owner.job_items([self.owner.current_path])[0] if follow else None
        opts=self.options_value()
        settings={"automatic":opts,"all_people":opts.pop("all_people")}
        if master:
            settings["match_strength"]=self.follow_amount.number.value()
        dialog=TrialDialog(self,self.owner.job_items(paths),settings,master)
        try:
            if dialog.exec():
                self.proof_job=(dialog.result_items,dialog.result_options)
                self.accept()
        finally:
            dialog.deleteLater()

    def options_value(self):
        return {"intent":self.intent.currentData(),"strength":self.amount.number.value(),
                "subject":self.subject.currentData() if self.subject.isEnabled() else "stored",
                "look":self.look.currentData() if self.look.isEnabled() else "auto",
                "face_preset":self.form.currentData() if self.form.isEnabled() else "follow",
                "makeup":self.makeup.currentData() if self.makeup.isEnabled() else "none",
                "makeup_strength":self.paint.number.value() if self.paint.isEnabled() else 0.,
                "shape":self.shape.number.value() if self.shape.isEnabled() else 0.,
                **{k:(c.isChecked() and c.isEnabled()) for k,c in self.options.items()}}


class ExportPanel(Panel):
    SHORTCUTS=(("原尺寸 JPEG",".jpg",95,None),("预览 2048 px",".jpg",90,2048),
               ("16 位 TIFF",".tif",None,None))

    def __init__(self,owner):
        from . import export_resume
        from .delivery_ui import DeliveryPreview
        from .ui import ScrollIntegerBox,ScrollSlider
        super().__init__(owner,"导出照片","",856,scrollable=True)
        self.body.setSpacing(8)
        self.body.setContentsMargins(20,15,20,15)
        self.ledger=export_resume.Scope.current(owner)
        self.resume_error=False
        try:
            self.tickets=export_resume.recent(self.ledger,owner.paths)
        except (OSError,sqlite3.Error):
            self.tickets=[]
            self.resume_error=True
        self.recent=choice([(0,"新建交付")]+[(i+1,self._summary(t)) for i,t in enumerate(self.tickets)])
        self.recent.setToolTip("继续交付时保留上次编号，只核对原计划与本次选区重合的照片。")
        self.forget=button("移除记录",self.remove_delivery,tip="仅移除本机的这份记录，不删除成片或原片")
        self.forget.setEnabled(False)
        self._fresh=None
        self._restoring=False
        last=owner._last_export
        current=owner.current_path
        paths=owner.paths
        selection=owner.selected_paths()
        editing=owner.workspace_stack.currentIndex()==1
        targets=[]
        if selection:
            targets.append((selection,f"已选  ·  {len(selection)} 张"))
        if current and editing:
            targets.append(([current],"当前照片  ·  1 张"))
        if owner.shown:
            targets.append((list(owner.shown),f"筛选结果  ·  {len(owner.shown)} 张"))
        elif not targets:
            # A hidden editor master is not the gallery's delivery target.
            # Empty filters require an explicit change of scope.
            targets.append(([],"筛选结果为空，请选择导出范围"))
        if current and not editing and current in owner.shown:
            targets.append(([current],"主图  ·  1 张"))
        keep=[p for p in paths if owner.records[p]["flag"]=="keep"]
        if keep:
            targets.append((keep,f"所有留用  ·  {len(keep)} 张"))
        targets.append((list(paths),f"整个项目  ·  {len(paths)} 张（包含排除项）"))
        self.scope=choice(targets)
        self.pair_policy=None
        self._example_key=None
        pairs=getattr(owner,"pairs",None)
        if pairs and pairs.index:
            self.pair_policy=choice([("view","同拍优先图库版本"),("raw","同拍优先 RAW"),
                                     ("jpeg","同拍优先 JPEG"),("both","两份都导出")])
            self.pair_policy.setToolTip("仅当范围中同时含已核对的 RAW 与 JPEG 时去重。只选一份时不会加入另一份。")
        first=(targets[0][0] or paths)[0]
        self.directory=QLineEdit(last.directory if last else str(Path(first).parent/"Silverlay 成片"))
        self.directory.setObjectName("field")
        dir_row=QHBoxLayout()
        dir_row.setSpacing(7)
        dir_row.addWidget(self.directory)
        dir_row.addWidget(button("浏览",self.browse,"open","normal"))
        self.template=QLineEdit(last.template if last else "{name}_Silverlay")
        self.template.setObjectName("field")
        self.template.setToolTip("{name} 原名    {num} 三位序号    {rating} 星级")
        self.variables=button("插入变量",style="normal",tip="在光标处插入文件名变量")
        menu=QMenu(self.variables)
        for token,caption in (("{name}","原文件名"),("{num}","序号"),("{rating}","星级")):
            menu.addAction(caption+"    "+token,lambda _=False,t=token:self.insert_token(t))
        self.variables.setMenu(menu)
        self.sample=label("","accent")
        self.sample.setWordWrap(True)
        self.format=choice([(".jpg","JPEG   ·   8 bit"),(".png","PNG   ·   无损"),(".tif","TIFF   ·   交付母版")])
        self.depth=choice([(8,"8 bit"),(16,"16 bit")])
        self.profile=choice([("srgb","sRGB"),("displayp3","Display P3"),("adobergb","Adobe RGB (1998)")])
        self.quality=ScrollIntegerBox()
        self.quality.setRange(1,100)
        self.quality.setValue(last.quality if last else 95)
        self.quality.setSuffix(" %")
        self.quality_slider=ScrollSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(1,100)
        self.quality_slider.setValue(self.quality.value())
        self.quality_slider.setAccessibleName("JPEG 质量")
        self.quality_slider.setToolTip("JPEG 质量   ·   按住 Shift 微调")
        self.quality_slider.valueChanged.connect(self.quality.setValue)
        self.quality.valueChanged.connect(self.quality_slider.setValue)
        self.resize_check=QCheckBox("限制长边")
        self.resize_px=ScrollIntegerBox()
        self.resize_px.setRange(64,40000)
        self.resize_px.setValue(last.max_edge if last and last.max_edge else 2048)
        self.resize_px.setSuffix(" px")
        for spin in (self.resize_px,self.quality):
            spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            spin.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
        self.resize_check.toggled.connect(self.resize_px.setEnabled)
        self.resize_check.setChecked(bool(last and last.max_edge))
        self.resize_px.setEnabled(self.resize_check.isChecked())
        sizes=QHBoxLayout()
        sizes.setSpacing(10)
        sizes.addWidget(self.resize_check)
        sizes.addWidget(self.resize_px)
        sizes.addWidget(label("不放大小图"))
        sizes.addStretch()
        self.sidecar=QCheckBox("随每张成片另存可编辑配方")
        self.sidecar.setToolTip("配方含原片路径和人物关键点，只交付成片时请勿勾选")
        self.anonymous=QCheckBox("匿名序号")
        self.anonymous.setToolTip("只用编号命名，不附带配方。照片画面和已添加的文字仍保留。")
        self.policy=choice([("rename","自动编号避让"),("skip","跳过同名"),("error","记录失败")])
        if last:
            self.format.setCurrentIndex(max(0,self.format.findData(last.ext)))
            self.profile.setCurrentIndex(max(0,self.profile.findData(last.profile)))
            self.policy.setCurrentIndex(max(0,self.policy.findData(last.collision)))
            self.sidecar.setChecked(last.sidecar)
        main=QHBoxLayout()
        main.setSpacing(18)
        self.body.addLayout(main,1)
        form=QFormLayout()
        main.addLayout(form,1)
        self.preview=DeliveryPreview(self)
        # Keep the frame and delivery specs in view while paging through the form.
        (self.settings_row if self.settings_scroll else main).addWidget(self.preview)
        form.setHorizontalSpacing(13)
        form.setVerticalSpacing(8)
        if self.tickets:
            delivery=QHBoxLayout()
            delivery.setSpacing(5)
            delivery.addWidget(self.recent,1)
            delivery.addWidget(self.forget)
            form.addRow("本机交付",delivery)
        form.addRow("导出范围",self.scope)
        if self.pair_policy is not None:
            form.addRow("同拍文件",self.pair_policy)
            self.pair_policy.currentIndexChanged.connect(self.update_example)
        form.addRow("输出目录",dir_row)
        template=QHBoxLayout()
        template.setSpacing(7)
        template.addWidget(self.template,1)
        template.addWidget(self.variables)
        form.addRow("文件命名",template)
        form.addRow("",self.sample)
        self.shortcuts=[]
        presets=QHBoxLayout()
        for i,(name,_,quality,edge) in enumerate(self.SHORTCUTS):
            tip=(f"JPEG 质量 {quality}%" if quality else "TIFF 16 位") + ("，限制长边 2048 px" if edge else "，原尺寸")
            b=button(name,lambda i=i:self.shortcut(i),style="seg",check=True,tip=tip+"，保留所选 ICC 配置和命名")
            b.setAutoDefault(False)
            presets.addWidget(b,1)
            self.shortcuts.append(b)
        form.addRow("常用规格",presets)
        encoding=QHBoxLayout()
        encoding.setSpacing(9)
        encoding.addWidget(self.format,1)
        self.encoding_label=label("","count")
        encoding.addWidget(self.encoding_label)
        encoding.addWidget(self.depth)
        encoding.addWidget(self.quality_slider,1)
        encoding.addWidget(self.quality)
        self.depth.setFixedWidth(117)
        self.quality.setFixedWidth(68)
        self.resize_px.setFixedWidth(106)
        form.addRow("格式",encoding)
        form.addRow("ICC 配置",self.profile)
        form.addRow("尺寸",sizes)
        form.addRow("遇到重名",self.policy)
        privacy=QHBoxLayout()
        privacy.setSpacing(18)
        privacy.addWidget(self.anonymous)
        privacy.addWidget(self.sidecar)
        privacy.addStretch()
        form.addRow("",privacy)
        for control,title in ((self.scope,"导出范围"),(self.template,"文件命名"),(self.directory,"输出目录"),
                              (self.quality,"JPEG 质量"),(self.depth,"输出位深"),(self.resize_px,"长边限制"),
                              (self.format,"输出格式"),(self.profile,"ICC 配置"),(self.policy,"重名处理")):
            control.setAccessibleName(title)
        self.private_note=label("配方含原片路径和人物关键点。交付给他人时，请确认是否需要一并提供。","deliveryWarning")
        self.private_note.setWordWrap(True)
        self.notice=label("","count")
        self.notice.setWordWrap(True)
        self.body.addWidget(self.notice)
        self.footer("开始导出",self.validate)
        self.footer_row.insertWidget(0,self.private_note,1)
        self._template_before=self.template.text()
        self._sidecar_before=self.sidecar.isChecked()
        self.format.currentIndexChanged.connect(self.format_changed)
        self.template.textChanged.connect(self.update_example)
        self.scope.currentIndexChanged.connect(self.update_example)
        self.policy.currentIndexChanged.connect(self.update_example)
        self.anonymous.toggled.connect(self._privacy)
        self.recent.currentIndexChanged.connect(self.restore_delivery)
        for changed in (self.directory.textChanged,self.quality.valueChanged,
                        self.depth.currentIndexChanged,self.profile.currentIndexChanged,
                        self.resize_check.toggled,self.resize_px.valueChanged,self.sidecar.toggled):
            changed.connect(self.update_example)
        self.anonymous.setChecked(bool(last and getattr(owner,"_delivery_anonymous",False)))
        self.format_changed()
        if last and last.depth and last.ext!=".jpg":
            self.depth.setCurrentIndex(max(0,self.depth.findData(last.depth)))

    @staticmethod
    def _summary(ticket):
        when=time.strftime("%m-%d %H:%M:%S",time.localtime(ticket.timestamp))
        label="匿名" if ticket.anonymous else ticket.output.ext[1:].upper()
        return f"继续  {when}    {label}   上次 {ticket.finished}/{len(ticket.numbers)}"

    def ticket(self):
        index=self.recent.currentIndex()-1
        return self.tickets[index] if 0<=index<len(self.tickets) else None

    def delivery_paths(self):
        paths=self.target_paths()
        chosen=self.ticket()
        return chosen.selected(paths) if chosen else paths

    def restore_delivery(self,*_):
        ticket=self.ticket()
        self.forget.setEnabled(ticket is not None)
        entering=bool(ticket and self._fresh is None)
        if ticket and self._fresh is None:
            self._prior_pair=self.pair_policy.currentIndex() if self.pair_policy is not None else None
            try:
                self._fresh=self.settings(),self.anonymous.isChecked()
            except ValueError:
                self._fresh=batch.Output(str(Path(self.owner.paths[0]).parent/"Silverlay 成片")),False
        if ticket:
            # Selecting an older delivery must not undo an explicit privacy
            # choice or re-enable its personal recipe sidecars.
            options,private=ticket.output,ticket.anonymous or self.anonymous.isChecked()
        elif self._fresh:
            options,private=self._fresh
            self._fresh=None
        else:
            self.update_example()
            return
        self._restoring=True
        try:
            if self.pair_policy is not None:
                if entering:
                    # Keep both physical candidates until the intersection
                    # with the prior delivery plan. A previous JPEG delivery
                    # must not silently switch to today's preferred RAW.
                    self.pair_policy.setCurrentIndex(self.pair_policy.findData("both"))
                elif not ticket and self._prior_pair is not None:
                    self.pair_policy.setCurrentIndex(self._prior_pair)
            self.anonymous.setChecked(False)
            self.directory.setText(options.directory)
            self.template.setText(options.template)
            ext={".jpeg":".jpg",".tiff":".tif"}.get(options.ext,options.ext)
            self.format.setCurrentIndex(self.format.findData(ext))
            self.depth.setCurrentIndex(max(0,self.depth.findData(options.depth or (16 if ext==".tif" else 8))))
            self.profile.setCurrentIndex(self.profile.findData(options.profile))
            self.quality.setValue(options.quality)
            self.resize_check.setChecked(bool(options.max_edge))
            self.resize_px.setValue(options.max_edge or 2048)
            self.policy.setCurrentIndex(self.policy.findData(options.collision))
            self.sidecar.setChecked(options.sidecar)
            self.anonymous.setChecked(private)
        finally:
            self._restoring=False
        self.update_example()

    def remove_delivery(self):
        from . import export_resume
        current=self.ticket()
        if not current or QMessageBox.question(self,"移除交付记录",
                "移除本机的这份交付记录？不会删除照片和配方。移除后无法再从此记录续导。",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)!=QMessageBox.StandardButton.Yes:
            return
        try:
            export_resume.forget(self.ledger,current.identifier)
        except (OSError,sqlite3.Error,ValueError) as exc:
            QMessageBox.warning(self,"移除记录失败",str(exc))
            return
        index=self.recent.currentIndex()
        self.recent.setCurrentIndex(0)
        self.tickets.pop(index-1)
        self.recent.removeItem(index)

    def _privacy(self,enabled):
        if enabled:
            self._template_before=self.template.text()
            self._sidecar_before=self.sidecar.isChecked()
        self.sidecar.setChecked(False if enabled else self._sidecar_before)
        self.template.setText("{num}" if enabled else self._template_before)
        self.template.setEnabled(not enabled)
        self.variables.setEnabled(not enabled)
        self.sidecar.setEnabled(not enabled)
        self.update_example()

    def insert_token(self,token):
        if self.template.isEnabled():
            self.template.insert(token)
            self.template.setFocus()

    def shortcut(self,index):
        _,ext,quality,edge=self.SHORTCUTS[index]
        self._restoring=True
        try:
            self.format.setCurrentIndex(self.format.findData(ext))
            self.depth.setCurrentIndex(1 if ext==".tif" else 0)
            if quality:
                self.quality.setValue(quality)
            self.resize_check.setChecked(bool(edge))
            if edge:
                self.resize_px.setValue(edge)
        finally:
            self._restoring=False
        self.update_example()

    def browse(self):
        directory=QFileDialog.getExistingDirectory(self,"选择输出目录",self.directory.text())
        if directory:
            self.directory.setText(directory)

    def settings(self):
        return batch.Output(self.directory.text().strip(),ext=self.format.currentData(),quality=self.quality.value(),
                            depth=self.depth.currentData(),profile=self.profile.currentData(),
                            max_edge=self.resize_px.value() if self.resize_check.isChecked() else None,
                            template=self.template.text().strip(),collision=self.policy.currentData(),
                            sidecar=self.sidecar.isChecked()).validate()

    def format_changed(self,*_):
        ext=self.format.currentData()
        self.depth.setCurrentIndex(1 if ext==".tif" else 0)
        self.depth.setEnabled(ext!=".jpg")
        self.quality.setEnabled(ext==".jpg")
        self.depth.setVisible(ext!=".jpg")
        self.quality.setVisible(ext==".jpg")
        self.quality_slider.setVisible(ext==".jpg")
        self.encoding_label.setText("质量" if ext==".jpg" else "位深")
        self.update_example()

    def target_paths(self):
        paths=self.scope.currentData()
        if self.pair_policy is None:
            return paths
        return self.owner.pairs.export_paths(paths,self.pair_policy.currentData())

    def update_example(self,*_):
        if self._restoring:
            return
        ticket=self.ticket()
        key=(self.scope.currentIndex(),self.pair_policy.currentIndex() if self.pair_policy else -1,
             ticket.identifier if ticket else None)
        # The modal selection is fixed while editing a template or quality.
        # Don't re-hash every path in a large delivery receipt on each key.
        if self._example_key!=key:
            targets=self.target_paths()
            self._example_paths=ticket.selected(targets) if ticket else targets
            self._skipped=len(self.scope.currentData())-len(targets)
            self._example_key=key
        paths=self._example_paths
        path=self.preview.select(paths,key)
        self.private_note.setVisible(self.sidecar.isChecked())
        for b,(_,ext,quality,edge) in zip(self.shortcuts,self.SHORTCUTS):
            b.setChecked(self.format.currentData()==ext and
                         (self.quality.value()==quality if quality else self.depth.currentData()==16) and
                         (self.resize_px.value() if self.resize_check.isChecked() else None)==edge)
        self.ok.setText(f"核验并继续 {len(paths)} 张" if ticket else f"导出 {len(paths)} 张")
        if ticket:
            self.notice.setText(f"原计划 {len(ticket.numbers)} 张，本次范围重合 {len(paths)} 张。校验通过的成片沿用，"
                                "参数或文件变化时遵循重名策略。不会加入选区外的照片。")
            try:
                if not ticket.same_settings(self.settings(),self.anonymous.isChecked()):
                    self.ok.setText(f"按新设置导出 {len(paths)} 张")
                    self.notice.setText(f"当前范围与原计划重合 {len(paths)} 张。输出设置已变化，"
                                        "按原编号新建交付，已有文件遵循重名策略。")
            except ValueError:
                pass
        elif self.anonymous.isChecked():
            self.notice.setText("只用序号命名，不附带配方、原片 EXIF 或地理位置。照片中可见的文字和人脸仍保留。"
                                "目标目录与校验记录保存在本机。")
        else:
            self.notice.setText(("JPEG 透明区域合成白底。" if self.format.currentData()==".jpg" else "")+
                                "不写原片 EXIF 与地理位置。"
                                +("本机续导记录不可用。" if self.resume_error else
                                  "交付目录、输出设置和校验摘要仅在本机记录，可在下次导出时续导。"))
        self.ok.setEnabled(bool(paths))
        self.ok.setAccessibleName(self.ok.text())
        self.sample.setToolTip("")
        if not paths:
            self.sample.setText("当前范围与原交付计划没有重合照片" if ticket else "当前筛选没有照片")
            return
        try:
            options=self.settings()
            # Filename expansion needs only the path, rating and delivery
            # number. Never reopen a source on each keystroke.
            item=batch.Item(path,"",{}, {},rating=self.owner.records[path]["rating"],
                            number=ticket.number_for(path) if ticket else self.preview.index+1)
            self.preview.describe(item,options)
            duplicates=self.preview.check_names(paths,options,ticket)
            try:
                name=options.filename(item)
            except ValueError:
                # An invalid name for just one file must not make a batch
                # impossible to submit depending on the preview index.
                if len(paths)==1 or not any(k in options.template for k in ("{name}","{num}","{rating}")):
                    raise
                self.sample.setText("本张文件名无效，将记录失败。请调整命名。")
                return
            skipped=self._skipped
            extra=f"   ·   去重 {skipped} 张" if skipped else ""
            if self.preview.same_stems(paths):
                extra+="   ·   含同名 RAW 与 JPEG"
            self.sample.setToolTip(name+extra)
            metrics=self.sample.fontMetrics()
            shown=metrics.elidedText(name,Qt.TextElideMode.ElideMiddle,
                                     max(70,348-metrics.horizontalAdvance(extra)))
            self.sample.setText(("示例  " if duplicates else "成片  ")+shown+extra)
        except ValueError as error:
            self.preview.clear_details()
            self.sample.setText(str(error))
            self.sample.setToolTip(str(error))
            if self.settings_scroll:
                self.preview.status.setText(str(error))
            self.ok.setEnabled(False)

    def validate(self):
        self._example_key=None  # Submission always checks the live selection.
        self.update_example()
        if not self.ok.isEnabled():
            return
        if not self.delivery_paths():
            return
        if (self.pair_policy is not None and not self.owner.pairs.check_export(
                self.scope.currentData(),self.pair_policy.currentData())):
            QMessageBox.warning(self,"配对已变更","同拍原片已移动或变更，请重新核对后再选择导出范围。")
            self.reject()
            return
        try:
            self.settings()
        except ValueError as e:
            QMessageBox.warning(self,"检查导出设置",str(e))
            return
        self.accept()

class _DeliveryResult(QStyledItemDelegate):
    """Keep the assigned suffix and pixel dimensions in the same visible tail."""
    def initStyleOption(self,option,index):
        super().initStyleOption(option,index)
        if index.data(Qt.ItemDataRole.UserRole):
            option.textElideMode=Qt.TextElideMode.ElideLeft


class QueueWindow(Panel):
    progress=Signal(int,int,object)
    ATTENTION=("warning","failed","skipped","cancelled")
    def __init__(self,owner,title):
        super().__init__(owner,title,"",660)
        available=dialog_height(owner)
        if available<510:
            self.body.setContentsMargins(16,10,16,10)
            self.body.setSpacing(7)
        self.resize(740,min(455,available))
        header=QHBoxLayout()
        self.body.addLayout(header)
        self.summary=label("正在准备…","count")
        header.addWidget(self.summary,1)
        self.attention=QCheckBox("只看需处理项")
        self.attention.hide()
        self.attention.toggled.connect(self.filter_queue)
        header.addWidget(self.attention)
        self.anonymous=False
        self.delivery_note=label("","count")
        self.delivery_note.hide()
        self.body.addWidget(self.delivery_note)
        self.bar=QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.body.addWidget(self.bar)
        self.table=QTableWidget(0,4)
        self.table.setAlternatingRowColors(True)
        # Preserve the extension, automatic number and dimensions on long names.
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setItemDelegateForColumn(3,_DeliveryResult(self.table))
        self.table.setHorizontalHeaderLabels(["照片","状态","耗时","结果"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAccessibleName("逐张处理结果")
        self.table.currentCellChanged.connect(self.show_detail)
        self.table.cellDoubleClicked.connect(self.review_photo)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setSectionResizeMode(3,QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0,174)
        self.table.setColumnWidth(1,86)
        self.table.setColumnWidth(2,77)
        self.body.addWidget(self.table,1)
        self.detail=QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setAccessibleName("处理说明")
        self.detail.setTabChangesFocus(True)
        self.detail.setFixedHeight(66)
        self.detail.setObjectName("queueDetail")
        self.detail.hide()
        self.body.addWidget(self.detail)
        self.edit_note=label("","accent")
        self.edit_note.setWordWrap(True)
        self.edit_note.hide()
        self.body.addWidget(self.edit_note)
        row=QHBoxLayout()
        self.body.addLayout(row)
        self.review=button("查看照片",self.review_photo,"inspect","normal","在精修工作区查看本张照片")
        self.review.hide()
        row.addWidget(self.review)
        self.destination=None
        self.folder=button("打开输出目录",self.open_destination,"open","normal")
        self.folder.hide()
        row.addWidget(self.folder)
        self.edits={}
        self.undone=False
        self.undo_batch=button("",lambda:owner.toggle_batch_edit(self),style="normal",
                               tip="仅切换本批有变化的照片。开始下一批后，可通过单张历史记录回退。")
        self.undo_batch.hide()
        row.addWidget(self.undo_batch)
        self.retry=button("重试未完成项",owner.retry_batch,"sync","normal")
        row.addWidget(self.retry)
        self.retry.hide()
        row.addStretch()
        self.cancel=button("停止处理",self.request_stop)
        self.dismiss=button("收起",self.hide,style="primary")
        row.addWidget(self.cancel)
        row.addWidget(self.dismiss)
        self.stop_event=threading.Event()
        self.running=False
        self.progress.connect(self.update_row,Qt.ConnectionType.QueuedConnection)
        self.rows=[]
        self.index={}

    def update_edit_action(self):
        self.undo_batch.setVisible(bool(self.edits))
        action="重做" if self.undone else "撤销"
        self.undo_batch.setText(f"{action}本批 {len(self.edits)} 张")
        self.undo_batch.setAccessibleName(self.undo_batch.text())

    def edit_message(self,message):
        self.edit_note.setText(message)
        self.edit_note.show()
        self.owner.statusBar().showMessage(message,7000)

    def filter_queue(self):
        first=-1
        for i,result in enumerate(self.rows):
            hide=self.attention.isChecked() and result.status not in self.ATTENTION
            self.table.setRowHidden(i,hide)
            if not hide and first<0:
                first=i
        if first>=0 and self.table.isRowHidden(self.table.currentRow()):
            self.table.setCurrentCell(first,0)
        self.show_detail()

    def show_detail(self,*_):
        i=self.table.currentRow()
        if self.running or not 0<=i<len(self.rows):
            self.detail.hide()
            self.review.hide()
            return
        result=self.rows[i]
        # Reuse the table's redacted strings. Never expand an anonymous
        # delivery back into its private filenames or source diagnostics.
        message=self.table.item(i,3).text()
        show=result.status in self.ATTENTION and bool(message)
        if not self.anonymous and result.status in ("done","verified") and result.output:
            source=Path(result.item.path)
            if (source.name in self._duplicates or
                    self.table.fontMetrics().horizontalAdvance(message)>self.table.columnWidth(3)-10):
                message=f"原片    {source.parent.name} / {source.name}\n成片    {message}"
                show=True
        self.detail.setPlainText(message if show else "")
        self.detail.setVisible(show)
        self.review.setVisible(not self.anonymous and self.owner._batch_mode!="export"
                               and result.item.path in self.owner.records)

    def review_photo(self,*_):
        i=self.table.currentRow()
        if (self.running or self.owner.locked() or self.anonymous or self.owner._batch_mode=="export"
                or not 0<=i<len(self.rows)):
            return
        path=self.rows[i].item.path
        if path in self.owner.records:
            self.hide()
            self.owner.focus_path(path,preserve=True)

    def delivery_mode(self,anonymous,resuming,settings=None):
        from .delivery_ui import output_spec
        self.anonymous=anonymous
        note="核验上次交付，只处理本次选区" if resuming else "中断后可从导出窗口继续"
        if settings:
            self.destination=Path(settings.directory)
            note=output_spec(settings)+"    ·    "+note
        self.delivery_note.setText(note)
        self.delivery_note.setWordWrap(True)
        self.delivery_note.show()

    def open_destination(self):
        # Use only the chosen folder, never a filename or worker message.
        if self.running or not self.destination or not self.destination.is_absolute():
            return
        try:
            if self.destination.is_dir() and QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.destination))):
                return
        except OSError:
            pass
        self.edit_message("无法打开输出目录，请检查文件夹是否仍可访问。")

    def _photo(self,item):
        if self.anonymous:
            return f"照片 {item.number:03d}"
        name=Path(item.path).name
        return f"{item.number:03d}   {name}" if name in self._duplicates else name

    def start(self,items):
        from collections import Counter
        self.stop_event.clear()
        self.running=True
        self.rows=[]
        self.table.setRowCount(len(items))
        # A reviewed trial attaches its verified digest to a new Item.
        # The stable source and delivery number still identify its row.
        self.index={(item.path,item.number):i for i,item in enumerate(items)}
        counts=Counter(Path(item.path).name for item in items) if not self.anonymous else {}
        self._duplicates={name for name,count in counts.items() if count>1}
        self.bar.setRange(0,len(items))
        self.bar.setValue(0)
        self.summary.setText(f"正在处理  ·  0 / {len(items)}")
        self.retry.hide()
        self.cancel.setEnabled(True)
        self.cancel.setText("停止处理")
        self.cancel.show()
        self.dismiss.setText("收起")
        for i,item in enumerate(items):
            self.table.setItem(i,0,QTableWidgetItem(self._photo(item)))
            self.table.item(i,0).setToolTip(self._photo(item) if self.anonymous else item.path)
            self.table.setItem(i,1,QTableWidgetItem("等待"))
            self.table.setItem(i,2,QTableWidgetItem(""))
            self.table.setItem(i,3,QTableWidgetItem(""))
        self.show()

    def request_stop(self):
        self.stop_event.set()
        self.cancel.setText("正在停止…")
        self.cancel.setEnabled(False)

    def update_row(self,n,total,result):
        if not self.running:
            return
        index=self.index.get((result.item.path,result.item.number))
        if index is None:
            return
        status={"done":"已完成","verified":"已核验","failed":"失败","skipped":"已跳过","working":"处理中",
                "cancelled":"已取消","warning":"需复核"}[result.status]
        message=result.message or (Path(result.output).name if result.output else
                                   ("参数已应用" if result.updated else ""))
        if result.status=="verified" and result.output:
            message=Path(result.output).name+"  ·  "+result.message
        if self.anonymous:
            if result.status=="failed":
                message="原片异常，请返回图库检查" if result.source_error else "请核对原片与目标目录"
            elif result.status=="warning":
                message="成片已保留，交付记录需检查"
            elif result.output and not result.message:
                message=Path(result.output).name
        if result.status in ("done","verified") and result.output and result.size:
            w,h=result.size
            message+=f"   ·   {w} × {h} px"
        self.table.item(index,1).setText(status)
        if result.status in self.ATTENTION:
            self.table.item(index,1).setForeground(QColor("#F4ABA5" if result.status=="failed" else "#E6C188"))
        self.table.item(index,2).setText(f"{result.seconds:.2f} s" if result.seconds else "")
        self.table.item(index,3).setData(Qt.ItemDataRole.UserRole,
                                        bool(result.output and result.status in ("done","verified")))
        self.table.item(index,3).setText(message)
        self.table.item(index,3).setToolTip(result.output if result.output and not self.anonymous else message)
        current=self.summary.fontMetrics().elidedText(self._photo(result.item),Qt.TextElideMode.ElideMiddle,310)
        self.summary.setText(f"正在处理  ·  {n} / {total}    {current}")
        self.bar.setValue(n)
        self.owner.queue_button.setToolTip(self.summary.text())
        self.owner.statusBar().showMessage(self.summary.text())

    def finish(self,results):
        total=len(results)
        for i,r in enumerate(results):
            self.update_row(i+1,total,r)
        self.rows=results
        self.running=False
        self.index={}
        self.update_edit_action()
        issues=[i for i,row in enumerate(results) if row.status in self.ATTENTION]
        self.attention.setVisible(0<len(issues)<total)
        if results:
            self.table.setCurrentCell(issues[0] if issues else 0,0)
        self.show_detail()
        self.retry.setVisible(any(r.status in ("failed","cancelled") for r in results))
        self.folder.setVisible(bool(self.destination and any(r.output for r in results)))
        self.cancel.hide()
        self.dismiss.setText("完成")
        applied=self.owner._batch_mode!="export" and any(r.status=="warning" and r.updated for r in results)
        summary="    ".join(f"{t} {sum(r.status==k for r in results)}" for k,t in [
            ("done","已完成"),("verified","已核验"),("warning","需复核"),("skipped","已跳过"),
            ("failed","失败"),("cancelled","已取消")]
            if (not applied or k!="done") and any(r.status==k for r in results))
        if applied:
            summary=f"已应用 {sum(r.updated is not None for r in results)}    ·    "+summary
        self.summary.setText(summary+"    ·    "+f"{sum(r.seconds for r in results):.1f} 秒")
        self.owner.statusBar().showMessage(self.summary.text(),12000)
        self.owner.queue_button.setToolTip(self.summary.text())

    def reject(self):
        self.hide()


class ToolSearch(Panel):
    def __init__(self,owner,entries):
        super().__init__(owner,"搜索工具","输入名称或关键词，回车跳转到对应工具。",410)
        self.entries=entries
        self.query=QLineEdit()
        self.query.setObjectName("search")
        self.query.setPlaceholderText("例如  黑眼圈、降噪、眼距、修复")
        self.body.addWidget(self.query)
        self.items=QListWidget()
        self.items.setObjectName("palette")
        self.body.addWidget(self.items,1)
        self.items.itemActivated.connect(lambda _:self.accept())
        self.items.itemClicked.connect(lambda _:self.accept())
        self.query.textChanged.connect(self.show_results)
        self.query.returnPressed.connect(self.accept)
        self.show_results("")
        self.resize(470,min(460,dialog_height(owner)))
        self.query.setFocus()

    def show_results(self,q):
        self.items.clear()
        words=q.casefold().split()
        for i,(name,key,fn) in enumerate(self.entries):
            if all(w in (name+" "+key).casefold() for w in words):
                item=QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole,i)
                self.items.addItem(item)
        if self.items.count():
            self.items.setCurrentRow(0)

    def run(self):
        if self.exec() and self.items.currentItem():
            self.entries[self.items.currentItem().data(Qt.ItemDataRole.UserRole)][2]()
