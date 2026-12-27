"""Selection, resampling and revision of individual non-destructive repairs."""
from __future__ import annotations

from copy import deepcopy
from PySide6.QtWidgets import QHBoxLayout,QCheckBox
from . import healing
from .dialogs import choice
from .shell import button,box,label,tool


class SpotTools:
    def build_spot_controls(self,col):
        from .ui import Adjustment
        self.spot_area,panel=box("spotTools",True,gap=5)
        col.addWidget(self.spot_area)
        self.spot_size=Adjustment("修复半径 · 图宽 %",.05,10.,.05)
        self.spot_size.reset_value=.65
        self.spot_force=Adjustment("修复力度",0,100)
        self.spot_force.reset_value=100
        for w in (self.spot_size,self.spot_force):
            w.set_value(w.reset_value)
            w.changing.connect(lambda _:self._update_brush_settings())
            panel.addWidget(w)
        self.spot_note=label("","hint")
        self.spot_note.setWordWrap(True)
        panel.addWidget(self.spot_note)
        self.spot_records,edits=box("spotRecords",True,gap=4)
        panel.addWidget(self.spot_records)
        actions=QHBoxLayout()
        self.spot_list=choice([])
        self.spot_list.currentIndexChanged.connect(self.spot_selected)
        self.spot_list.setAccessibleName("已保存修复点")
        actions.addWidget(self.spot_list,1)
        self.spot_guide=QCheckBox("显示取样")
        self.spot_guide.setToolTip("实线圈是修复点，虚线圈是使用的原片纹理。")
        self.spot_guide.clicked.connect(self.spot_selected)
        actions.addWidget(self.spot_guide)
        edits.addLayout(actions)
        self.spot_edit_amount=Adjustment("当前点力度",0,100)
        self.spot_edit_amount.reset_value=100
        self.spot_edit_amount.changing.connect(self.adjust_spot)
        self.spot_edit_amount.committed.connect(self.commit)
        edits.addWidget(self.spot_edit_amount)
        ops=QHBoxLayout()
        self.new_sample=button("换一处取样",self.replace_donor,"reset","normal")
        ops.addWidget(self.new_sample)
        ops.addWidget(button("删除当前点",self.remove_spot,style="normal"))
        edits.addLayout(ops)
        self._donors=[]
        self._spot_owner=None
        self._spot_view=-1
        self.spot_area.hide()

    def refresh_spots(self,*,last=False):
        if not hasattr(self,"spot_area"):
            return
        active=self.canvas.tool in ("heal","clone")
        self.spot_area.setVisible(active)
        self.brush_size.setVisible(not active)
        self.brush_strength.setVisible(not active)
        self.retouch_hint.setVisible(not active)
        if self._spot_owner is not self.preview:
            self._spot_owner=self.preview
            self._donors=[]
            self._spot_view=-1
        if not active:
            self.canvas.spot_preview=None
            return
        self.spot_note.setText("半径略大于瑕疵，单击修复。Alt 取样，右键恢复自动。大片反光优先用去油光。" if self.canvas.tool=="heal"
                               else "按住 Alt 点击取样，再点击仿制到目标位置。")
        spots=self.portrait.get("spots",())
        self.spot_records.setVisible(bool(spots))
        self.spot_list.blockSignals(True)
        self.spot_list.clear()
        for n,spot in enumerate(spots,1):
            name={"smart":"智能修复","clone":"仿制","heal":"手动修复"}[spot["mode"]]
            self.spot_list.addItem(f"{n:02}    {name}",n-1)
        index=self._spot_view
        if last or not 0<=index<len(spots):
            index=len(spots)-1
        self.spot_list.setCurrentIndex(index)
        self.spot_list.blockSignals(False)
        self.spot_selected()

    def spot_selected(self,*_):
        spots=self.portrait.get("spots",())
        i=self.spot_list.currentIndex()
        if self._spot_view!=i:
            self._donors=[]
        self._spot_view=i
        self.canvas.spot_preview=None
        if 0<=i<len(spots):
            spot=spots[i]
            self.spot_edit_amount.set_value(spot["strength"]*100)
            if self.spot_guide.isChecked() and self.canvas.tool in ("heal","clone"):
                self.canvas.spot_preview=deepcopy(spot)
            self.new_sample.setEnabled(spot["mode"]!="clone")
        self.canvas.update()

    def adjust_spot(self,v):
        if self.locked() or self.syncing:
            return
        spots=self.portrait.get("spots",())
        if 0<=self._spot_view<len(spots):
            spots[self._spot_view]["strength"]=v/100.
            self.spot_edit_amount.set_value(v)
            self.request_render()

    def remove_spot(self):
        if self.locked():
            return
        spots=self.portrait.get("spots",[])
        if 0<=self._spot_view<len(spots):
            self.commit()
            spots.pop(self._spot_view)
            self._donors=[]
            self.refresh_spots()
            self.commit()
            self.request_render()

    def replace_donor(self):
        if self.locked():
            return
        spots=self.portrait.get("spots",())
        if not 0<=self._spot_view<len(spots):
            return
        spot=spots[self._spot_view]
        if spot["mode"]=="clone":
            return
        self.commit()
        past=self._donors+[spot["source"]]
        try:
            new=healing.automatic_spot(self.doc,spot["target"],spot["radius"],spot["strength"],past)
        except ValueError as error:
            self.statusBar().showMessage(str(error),6500)
            return
        spots[self._spot_view]=new
        self._donors=past[-12:]
        self.refresh_spots()
        self.commit()
        self.request_render()

    def finish_spot(self,record):
        if not self.doc or self.locked():
            return
        if record.get("mode")=="smart":
            try:
                record=healing.automatic_spot(self.doc,record["target"],record["radius"],record["strength"])
            except ValueError as error:
                self.statusBar().showMessage(str(error),6200)
                return
        if record["strength"]>0:
            self._manual_record("spots",record)
            self.refresh_spots(last=True)
