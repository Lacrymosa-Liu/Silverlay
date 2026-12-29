"""Inspect the measured edit, compare results and vary individual groups."""
from __future__ import annotations
from copy import deepcopy
from threading import Event

from PySide6.QtCore import Qt,Slot,QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog,QHBoxLayout,QVBoxLayout,QTableWidget,
        QTableWidgetItem,QHeaderView,QAbstractItemView,QPushButton,QCheckBox)
from . import beauty,engine,display_color,treatments
from .canvas import rgb_image
from .direction_ui import _cropped
from .dialogs import choice,dialog_height
from .mix import Mix
from .split_preview import SplitPreview
from .preview_cache import PreviewCache
from .shell import button,label,hline
from .analysis import INTENTS


def rationale(report,projection=None):
    m=report.get("measurements",{})
    fit=report.get("fit") or {}
    result=[]
    if fit.get("applied"):
        d=projection if projection is not None else fit["predicted_delta_pct"]
        def percent(key):
            return f"{d[key]:+.1f}%" if abs(d[key])>=.05 else "0.0%"
        result.append(f"预计下颌宽 {percent('jaw')}    眼宽 {percent('eyes')}    鼻翼 {percent('nose')}")
    if fit.get("reason"):
        result.append(fit["reason"])
    if m.get("lip_light_guard",0.)>.48:
        result.append("原片唇色与肤色相近，减少提亮和叠色")
    if m.get("smooth_surface",0.)>.58:
        result.append("面颊纹理已很平整，减少磨皮与柔光")
    if m.get("preserve_pigment"):
        result.append("原片唇色浓，减少叠色")
    if report.get("patch",{}).get("mark_guard") and m.get("mark_confidence",0.)>.70:
        result.append("发现深色小圆点，保留局部反差")
    if m.get("repeated_texture",0.)>.50:
        result.append("检测到密集点状纹理，增强细节保护")
    if m.get("light_pattern",0.)>.62:
        result.append("明暗变化密集，保留原有光影")
    if m.get("eye_frame_risk",0.)>.53:
        result.append("眼部边缘复杂，保护镜框和睫毛")
    if m.get("preserve_monochrome"):
        result.append("保留原片黑白影调")
    result.extend(w for w in report.get("warnings",()) if w not in result)
    return result


def _shown(key,value):
    if key=="lip_color":
        from .portrait_features import LIP_SHADES
        return dict(LIP_SHADES).get(value,value)
    return f"{value:+.2f} EV" if "exposure" in key else f"{value:g}"


def _picture(doc,p,state,profile,cache,cancel):
    rgb,alpha=engine.render_with_alpha(doc,p,portrait_state=state,cache=cache,cancel_check=cancel)
    return display_color.preview_image(rgb_image(rgb,alpha),profile)


class Breakdown(QDialog):
    def __init__(self,owner,baseline,report):
        super().__init__(owner)
        from .ui import Adjustment
        self._owner=owner
        self._doc=owner.preview
        self._profile=owner.display_profile
        self._baseline=deepcopy(baseline)
        self._state=deepcopy(owner.portrait)
        self._cache=PreviewCache(max_bytes=48*1024**2,extra_bytes=146*1024**2)
        self.report=report
        self.mix=Mix(baseline[0],owner._with_current_look(owner._last_auto[3])[0],report)
        if owner._mixed():
            for k,v in owner._last_mix[2].items():
                if k in self.mix.groups:
                    self.mix.set(k,v)
        self.before=self.after=None
        self._job=None
        self._revision=0
        self._cancel=Event()
        self._closing=False
        self._timer=QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._render)
        self.finished.connect(self._quit)
        self.jump=None
        self.setWindowTitle("Silverlay   ·   分项微调")
        available=dialog_height(owner)
        compact=available<580
        self.resize(min(1030,owner.width()-50),available if compact else min(692,owner.height()-86))
        self.setMinimumSize(790,402 if compact else 510)
        layout=QVBoxLayout(self)
        edge=9 if compact else 17
        layout.setContentsMargins(20,edge,20,edge)
        layout.setSpacing(7 if compact else 12)
        head=QHBoxLayout()
        head.addWidget(label("分项微调","largeTitle"))
        head.addSpacing(12)
        heading=[report.get("measurements",{}).get("scene",""),INTENTS[report["intent"]]]
        style=(report.get("direction") or {}).get("look")
        if style in beauty.LOOKS:
            heading.extend([beauty.LOOKS[style].name,treatments.get(report.get("subject","auto")).name])
        if self._state.get("people"):
            heading.append("当前人物与全图")
        head.addWidget(label("   /   ".join(s for s in heading if s)))
        head.addStretch()
        self.status=label("正在计算…","hint")
        head.addWidget(self.status)
        layout.addLayout(head)
        layout.addWidget(hline())
        area=QHBoxLayout()
        area.setSpacing(18)
        layout.addLayout(area,1)
        left=QVBoxLayout()
        area.addLayout(left,1)
        self.split=SplitPreview()
        self.split.setAccessibleName("应用前和当前调整分屏")
        self.split.setToolTip("正在渲染同一张照片…")
        left.addWidget(self.split,1)
        row=QHBoxLayout()
        left.addLayout(row)
        row.addWidget(label("应用前"))
        row.addStretch()
        self.focus=QCheckBox("放大面部")
        self.focus.setChecked(True)
        self.focus.setVisible(bool(self._state.get("face")) and not self._state.get("frame")
                              and owner.params["film_border"]=="none" and not owner.params["lens_distortion"])
        self.focus.clicked.connect(self._show)
        row.addWidget(self.focus)
        self.toggle=QCheckBox("拖动分屏")
        self.toggle.setChecked(True)
        self.toggle.toggled.connect(self.split.set_split)
        row.addWidget(self.toggle)
        self.hold=button("按住对照",style="normal")
        self.hold.pressed.connect(lambda:self.split.show_before(True))
        self.hold.released.connect(lambda:self.split.show_before(False))
        row.addWidget(self.hold)
        row.addStretch()
        row.addWidget(label("当前"))
        right=QVBoxLayout()
        right.setSpacing(6 if compact else 9)
        area.addLayout(right)
        self.groups=choice(self.mix.groups.items())
        self.groups.setAccessibleName("精修分组")
        self.groups.setMinimumWidth(338)
        right.addWidget(self.groups)
        self.amount=Adjustment("分组力度  %",0,125)
        self.amount.set_compact(compact)
        self.amount.reset_value=100
        self.amount.setToolTip("100 为本次精修结果，0 恢复这组参数在本次精修前的值。")
        right.addWidget(self.amount)
        self.table=QTableWidget(0,3)
        self.table.setAccessibleName("逐项数值")
        self.table.setHorizontalHeaderLabels(["参数","应用前","当前"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1,78)
        self.table.setColumnWidth(2,81)
        self.table.setToolTip("双击打开对应参数，保留当前分组力度。")
        right.addWidget(self.table,1)
        notes=rationale(report)
        self.note_count=2 if compact else 4
        self.notes=label("\n".join(notes[:self.note_count]),"muted")
        self.notes.setWordWrap(True)
        self.notes.setMaximumWidth(347)
        self.notes.setToolTip("\n".join(notes))
        self.notes.setVisible(bool(notes))
        right.addWidget(self.notes)
        layout.addWidget(hline())
        footer=QHBoxLayout()
        self.reset=button("重置各组",self.reset_groups,"reset","normal")
        footer.addWidget(self.reset)
        footer.addWidget(label("只修改已应用的参数，确认后可一次撤销。","hint"))
        footer.addStretch()
        self.locate=button("打开参数",self._locate,"inspect","normal")
        footer.addWidget(self.locate)
        footer.addWidget(button("取消",self.reject))
        self.confirm=button("完成",self.accept,style="primary")
        footer.addWidget(self.confirm)
        layout.addLayout(footer)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.groups.currentIndexChanged.connect(self._group)
        self.amount.changing.connect(self._change)
        self.table.currentCellChanged.connect(self._selection)
        self.table.cellDoubleClicked.connect(self._locate)
        self._group()
        self._schedule()

    def _group(self,*_):
        group=self.groups.currentData()
        if not group:
            self.amount.setEnabled(False)
            self.locate.setEnabled(False)
            return
        self.amount.blockSignals(True)
        for ctrl in (self.amount.number,self.amount.slider):
            ctrl.setMaximum(self.mix.maximum(group))
        self.amount.set_value(self.mix.amounts[group])
        self.amount.blockSignals(False)
        self._keys=self.mix.fields[group]
        self.table.setRowCount(len(self._keys))
        for i,k in enumerate(self._keys):
            for j,s in enumerate((self._owner.control_title(k),_shown(k,self.mix.before[k]),"")):
                cell=QTableWidgetItem(s)
                if j:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
                if j==2:
                    cell.setForeground(QColor("#BDCAFF"))
                cell.setToolTip(self._owner.control_title(k))
                self.table.setItem(i,j,cell)
        self.table.setCurrentCell(0,0)
        self._numbers()

    def _selection(self,*_):
        row=self.table.currentRow()
        self.locate.setEnabled(self.confirm.isEnabled() and 0<=row<len(getattr(self,"_keys",[]))
                               and self._keys[row] in self._owner.controls)

    def _numbers(self):
        p=self.mix.resolve()
        for i,k in enumerate(getattr(self,"_keys",[])):
            self.table.item(i,2).setText(_shown(k,p[k]))
        self.reset.setEnabled(any(v!=100. for v in self.mix.amounts.values()))
        self._selection()

    def _change(self,value):
        self.mix.set(self.groups.currentData(),value)
        self._numbers()
        self._schedule()

    def reset_groups(self):
        for k in self.mix.groups:
            self.mix.set(k,100.)
        self._group()
        self._schedule()

    def _locate(self,*_):
        if self.locate.isEnabled():
            self.jump=self._keys[self.table.currentRow()]
            self.accept()

    def _quit(self,*_):
        self._closing=True
        self._timer.stop()
        self._cancel.set()

    def _schedule(self):
        self._revision+=1
        self._cancel.set()
        self.status.setText("更新预览…")
        self.confirm.setEnabled(False)
        self._selection()
        self._timer.start(125)

    def _render(self):
        if self._job or self._closing:
            return
        from .ui import Job
        self._cancel=Event()
        cancel=self._cancel.is_set
        baseline=self._baseline
        doc,profile,cache=self._doc,self._profile,self._cache
        p,st=self.mix.resolve(),self._state
        start=self.before
        def render():
            first=start
            if first is None:
                first=_picture(doc,*baseline,profile,cache,cancel)
            if cancel():
                raise engine.RenderCancelled()
            second=_picture(doc,p,st,profile,cache,cancel)
            projection=None
            if self.report.get("fit",{}).get("applied"):
                from .fit_face import predicted
                projection=predicted(st["face"],doc.width,doc.height,self.mix.before,p)
            return first,second,projection
        worker=Job(self._revision,render)
        self._job=worker
        worker.signals.result.connect(self._arrived)
        self._owner.thumbnail_pool.start(worker)

    @Slot(object,object,object)
    def _arrived(self,rid,frames,error):
        self._job=None
        if self._closing:
            return
        if rid!=self._revision:
            if not self._timer.isActive():
                self._timer.start(0)
            return
        if error:
            self.status.setText("预览未完成")
            self.split.setToolTip(error[0])
            self.notes.setText(error[0][:108])
            self.notes.show()
            return
        self.status.setText("清晰预览")
        self.before,self.after,projection=frames
        notes=rationale(self.report,projection)
        self.notes.setText("\n".join(notes[:self.note_count]))
        self.notes.setToolTip("\n".join(notes))
        self.confirm.setEnabled(True)
        self._show()
        self._selection()

    def _show(self,*_):
        before,after=self.before,self.after
        if not before or not after:
            return
        if not self.focus.isHidden() and self.focus.isChecked():
            before=_cropped(before,self._state["face"])
            after=_cropped(after,self._state["face"])
        self.split.set_pair(before,after)
        self.split.setToolTip("拖动分界线查看前后差别。")
