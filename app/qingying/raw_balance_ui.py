"""White-balance controls. Spin-box focus and photo changes cannot render WB."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout,QDoubleSpinBox

from . import raw_balance as wb
from .dialogs import choice
from .shell import box,button,label,tool


class WhiteBalance:
    def build_white_balance(self,layout):
        from .ui import ScrollSpinBox
        self.wb_row, row = box("wbCamera",gap=6)
        self.wb_mode = choice([(0,"拍摄时"),*((k,title) for k,title in wb.PRESETS),(-1,"自定义")])
        self.wb_mode.setAccessibleName("RAW 白平衡")
        row.addWidget(self.wb_mode,1)
        self.wb_kelvin = ScrollSpinBox()
        self.wb_kelvin.setDecimals(0)
        self.wb_kelvin.setRange(wb.MIN_K,wb.MAX_K)
        self.wb_kelvin.setSuffix(" K")
        self.wb_kelvin.setSingleStep(50)
        self.wb_kelvin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.wb_kelvin.setKeyboardTracking(False)
        self.wb_kelvin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.wb_kelvin.setFixedSize(94,30)
        self.wb_kelvin.setAccessibleName("指定 RAW 色温")
        self.wb_kelvin.setToolTip("输入 2000–12000 K 后按回车。在原片上重新显影，拍摄时的数值为估计值。")
        row.addWidget(self.wb_kelvin)
        layout.addWidget(self.wb_row)
        self.wb_info = label("","hint")
        self.wb_info.setWordWrap(True)
        layout.addWidget(self.wb_info)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.wb_auto = button("自动", self.auto_white_balance, style="normal",
                              tip="在拍摄时的颜色上估计偏色，替换指定色温和微调")
        self.wb_pick = button("取中性灰", self.pick_white, "picker", "normal",
                              tip="点击原片中性灰，重新计算白平衡  I")
        self.wb_diameter = choice([(n,f"{n}×{n}") for n in (3,7,15,31)])
        self.wb_diameter.setCurrentIndex(1)
        self.wb_diameter.setAccessibleName("白平衡取样范围")
        self.wb_diameter.setToolTip("按分析预览的像素取样。噪点多时可在同色区域增大范围。")
        self.wb_diameter.setFixedWidth(79)
        self.wb_reset = tool("reset",self.reset_white_balance,"复位白平衡，包括指定色温、冷暖与色调微调")
        for control in (self.wb_auto,self.wb_pick,self.wb_diameter,self.wb_reset):
            row.addWidget(control)
        layout.addLayout(row)
        self.wb_mode.currentIndexChanged.connect(self._choose_kelvin)
        self.wb_kelvin.editingFinished.connect(self._submit_kelvin)

    def _wb_source(self):
        # Native inspection replaces the proxy document, even while the user
        # is typing. The editor preview persists for this load only. Binding
        # to it and the verified source keeps the edit alive at 100% without
        # letting a late editingFinished event modify another photograph.
        if self.doc is None:
            return None
        return id(self.preview), self.doc.path, self.doc.source_hash

    def _sync_white_balance(self):
        supported = wb.available(self.doc)
        self._wb_document = self._wb_source()
        self.wb_row.setVisible(supported)
        self.wb_info.setVisible(bool(self.doc and self.doc.metadata.get("raw")))
        for control in (self.wb_pick,self.wb_auto,self.wb_reset,self.wb_diameter):
            control.setEnabled(self.doc is not None)
        if not supported:
            self.wb_info.setText("缺少机身色温校准，可使用下方相对微调。")
            self.wb_info.setToolTip("")
            return
        meta = self.doc.metadata
        estimate = meta.get("camera_wb_kelvin")
        target = self.params["raw_kelvin"]
        self.wb_mode.blockSignals(True)
        index = self.wb_mode.findData(target)
        self.wb_mode.setCurrentIndex(index if index >= 0 else self.wb_mode.findData(-1))
        self.wb_mode.blockSignals(False)
        self._wb_displayed = int(target or estimate or 5500)
        self.wb_kelvin.setPrefix("" if target else "≈ " if estimate else "")
        self.wb_kelvin.setValue(self._wb_displayed)
        self.wb_kelvin.setVisible(bool(target or estimate))
        r,g,b = meta["camera_wb_gains"]
        text = f"拍摄时约 {estimate} K" if estimate and target else "机身增益"
        self.wb_info.setText(f"{text}   ·   R {r:.2f}   G {g:.2f}   B {b:.2f}")
        self.wb_info.setToolTip("拍摄白平衡为相机通道增益，G 归一化为 1。色温由机身矩阵估算。"
                                "指定色温使用这张原片的机身校准，保留下方两项相对微调。")
        self.wb_mode.setToolTip(self.wb_info.toolTip())
        self.wb_kelvin.setProperty("changed",bool(target))
        self.wb_kelvin.style().unpolish(self.wb_kelvin)
        self.wb_kelvin.style().polish(self.wb_kelvin)

    def _choose_kelvin(self,*_):
        if self.syncing or self.locked() or not wb.available(self.doc):
            return
        target = self.wb_mode.currentData()
        if target == -1:
            self.wb_kelvin.show()
            self.wb_kelvin.setPrefix("")
            self.wb_kelvin.setFocus()
            self.wb_kelvin.selectAll()
            return
        self._apply_white_balance({"raw_kelvin":target})

    def _submit_kelvin(self):
        if (self.syncing or self.locked() or not wb.available(self.doc)
                or self._wb_document != self._wb_source()):
            return
        target = int(self.wb_kelvin.value())
        if self.wb_mode.currentData() == -1 or target != self._wb_displayed:
            self._apply_white_balance({"raw_kelvin":target})

    def _apply_white_balance(self,patch,message=""):
        if self.locked() or not self.doc:
            return
        self.commit()
        unpacked = "temperature" in patch and self._materialize_style_for_edit("temperature")
        if unpacked or any(self.params.get(k)!=v for k,v in patch.items()):
            self.params.update(patch)
            self._sync_controls()
            self.commit()
            self.request_render()
        else:
            self._sync_white_balance()
        if message:
            self.statusBar().showMessage(message,6000)

    def reset_white_balance(self):
        self._apply_white_balance({"raw_kelvin":0,"temperature":0.,"tint":0.})

    def auto_white_balance(self):
        if self.locked() or not self.doc:
            return
        try:
            patch,_ = wb.automatic(self.preview)
        except ValueError as error:
            self.statusBar().showMessage(str(error),6000)
            return
        self._apply_white_balance(patch,"已按中性区域估计冷暖与色调，可继续微调")

    def focus_white_balance(self):
        if self.locked() or not self.doc:
            return
        self.set_workspace(1)
        self.tabs.setCurrentIndex(4)
        self.tabs.currentWidget().verticalScrollBar().setValue(0)
        parent = self.wb_pick.parentWidget()
        while parent is not None and parent != self.tabs:
            if hasattr(parent,"section_header"):
                parent.section_header.setChecked(True)
            parent = parent.parentWidget()
