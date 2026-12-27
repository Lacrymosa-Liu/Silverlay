"""Compact, per-sitter shape controls in the contact sheet."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal, QSignalBlocker
from PySide6.QtWidgets import QHBoxLayout,QWidget,QSizePolicy

from . import beauty,commercial
from .dialogs import choice
from .shell import label,tool


class Proportions(QWidget):
    edited=Signal()
    reset=Signal()

    def __init__(self,automatic):
        super().__init__()
        # Only apply a per-person exception to a group requesting geometry.
        from .ui import ScrollSlider,ScrollSpinBox
        self.base=automatic
        self.style_aware=automatic["intent"] in commercial.INTENTS
        self.active=bool(automatic.get("include_face",True) and automatic["intent"]!="balance"
                         and automatic.get("shape",0)>0 and automatic.get("face_preset")!="none")
        self.setObjectName("trialShape")
        self.setVisible(self.active)
        box=QHBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        box.setSpacing(6)
        self.form=choice([("follow","随风格"),*((k,v[0]) for k,v in beauty.SHAPES.items())])
        self.form.setVisible(self.style_aware)
        self.form.setAccessibleName("当前人物的脸型")
        self.form.setFixedWidth(107)
        self.form.setToolTip("只改当前人的脸型，妆容和全图光色沿用整组设置。")
        self.form.setItemData(0,"按照当前人物风格重新选择脸型",Qt.ItemDataRole.ToolTipRole)
        for i,(_,hint) in enumerate(beauty.SHAPES.values(),1):
            self.form.setItemData(i,hint,Qt.ItemDataRole.ToolTipRole)
        box.addWidget(self.form)
        self.title=label("塑形","count")
        box.addWidget(self.title)
        self.slider=ScrollSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0,100)
        self.slider.setMinimumWidth(48)
        self.slider.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.slider.setAccessibleName("当前人物的塑形力度")
        self.slider.setToolTip("松开查看试修结果，Shift 拖动微调。双击恢复整组力度。")
        self.slider.mouseDoubleClickEvent=self._restore_amount
        box.addWidget(self.slider,1)
        self.number=ScrollSpinBox()
        self.number.setRange(0,100)
        self.number.setDecimals(0)
        self.number.setFixedSize(42,25)
        self.number.setAccessibleName("输入当前人物的塑形力度")
        self.number.setButtonSymbols(ScrollSpinBox.ButtonSymbols.NoButtons)
        self.number.setKeyboardTracking(False)
        self.number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.number.setToolTip("0 保留试修前的比例，100 为该人物允许的最大建议力度")
        box.addWidget(self.number)
        self.undo=tool("reset",self.reset.emit,"将当前人的脸型和塑形力度恢复至整组设置")
        self.undo.setFixedSize(24,26)
        box.addWidget(self.undo)
        self.slider.valueChanged.connect(self._track)
        self.slider.sliderReleased.connect(self.edited.emit)
        self.number.valueChanged.connect(self._number)
        self.form.currentIndexChanged.connect(lambda _i:self.edited.emit())

    def _track(self,value):
        with QSignalBlocker(self.number):
            self.number.setValue(value)
        if not self.slider.isSliderDown():
            self.edited.emit()

    def _number(self,value):
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(value))
        self.edited.emit()

    def _restore_amount(self,event):
        self.number.setValue(self.base["shape"])
        event.accept()

    def value(self):
        return self.form.currentData(),self.number.value()

    def show_value(self,form,amount,*,report=None,enabled=False,protect=False):
        if not self.active:
            return
        ready=bool(report and report.get("measurements",{}).get("shape_ok"))
        style=report.get("direction",{}).get("look") if report else None
        caption="随风格"
        if style in beauty.LOOKS:
            caption+=" · "+beauty.SHAPES[beauty.LOOKS[style].shape][0]
        with QSignalBlocker(self.form),QSignalBlocker(self.number),QSignalBlocker(self.slider):
            paused=bool(report and not ready) or protect
            shown=0 if paused else amount
            self.form.setItemText(0,"保留原比例" if paused else caption)
            self.form.setCurrentIndex(self.form.findData("follow" if paused else form))
            self.slider.setValue(round(shown))
            self.number.setValue(shown)
        base_form=self.base.get("face_preset","follow")
        changed=form!=base_form or amount!=self.base["shape"]
        self.undo.setEnabled(enabled and changed)
        self.undo.setToolTip("恢复整组脸型和力度" if not paused else "保留比例时清除临时的塑形设置")
        if self.property("adjusted")!=changed:
            self.setProperty("adjusted",changed)
            for w in (self.number,self.form):
                w.style().unpolish(w)
                w.style().polish(w)
        for w in (self.form,self.number,self.title,self.slider):
            w.setEnabled(enabled and ready and not protect)
        if report and not ready:
            self.setToolTip("定位受限，已保留当前比例。请放大检查眼周、轮廓和遮挡。")
        elif protect:
            self.setToolTip("正在保留比例，取消勾选后恢复上次的设定。")
        else:
            self.setToolTip("")
