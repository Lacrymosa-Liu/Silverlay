"""Read-only inspection of project snapshots. Only the caller commits a jump."""
from __future__ import annotations

from collections import Counter,OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt,QTimer,Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox,QHBoxLayout,QVBoxLayout,QListWidget,QListWidgetItem,
       QAbstractItemView,QTableWidget,QTableWidgetItem,QHeaderView,QSizePolicy,QPushButton)

from . import display_color,engine,local_masks,mix,treatments
from .canvas import rgb_image
from .dialogs import Panel,dialog_height
from .shell import button,label
from .split_preview import SplitPreview
from .preview_cache import PreviewCache

STATE_NAMES={"face":"选择人物","people":"多人精修","strokes":"皮肤蒙版","masks":"局部蒙版","frame":"裁剪与校平",
             "liquify_protect":"液化保护","liquify":"液化","hair_fill":"填充发缝","hairline":"描绘发际线",
             "hair_cleanup":"手动去碎发","hair_restore":"头发擦回","spots":"局部修复","local_strokes":"局部画笔","hair_protect":"人物保护",
             "head":"头部轮廓"}
MASK_FIELDS={"enabled":"启用","inverse":"反选","feather":"羽化","opacity":"不透明度","low":"亮度下限",
             "high":"亮度上限","tolerance":"容差","qualifier":"第二选区","combine":"组合方式","name":"名称",
             "brushes":"蒙版笔画","start":"起点","end":"终点","kind":"类型"}


def _short(value):
    if value is None:
        return "—"
    if isinstance(value,bool):
        return "开启" if value else "关闭"
    if isinstance(value,(int,float)):
        return f"{value:.4f}".rstrip("0").rstrip(".") or "0"
    if isinstance(value,(tuple,list,dict)):
        return f"{len(value)} 项"
    return " ".join(str(value).split()) or "—"


def _value(owner,k,v):
    if k=="hair_dye":
        from .hair_specs import SWATCHES
        return SWATCHES[v][0] if v in SWATCHES else "原色"
    if k=="subject_treatment":
        return treatments.get(v).name
    if k in ("film_stock","film_paper","lip_color","portrait_mode","grade_scope"):
        widget=getattr(owner,k,None)
        if hasattr(widget,"findData"):
            index=widget.findData(v)
            if index>=0:
                return widget.itemText(index).strip()
    if k=="raw_kelvin":
        return f"{int(v)} K" if v else "拍摄时"
    if k=="lut_path":
        return Path(v).name or "—"
    if k=="film_border":
        return {"none":"无","black":"黑边","white":"白边","135":"135 齿孔"}.get(v,_short(v))
    if k=="frame" and v:
        l,t,r,b=v["bounds"]
        return f"{(r-l)*100:.0f}% × {(b-t)*100:.0f}%"
    if k=="face" and v:
        if not v.get("bbox"):
            return "已选人物"
        x,y,w,h=v["bbox"]
        return f"{(x+w*.5)*100:.0f}% / {(y+h*.5)*100:.0f}%"
    if k in ("kind","qualifier"):
        return local_masks.QUALIFIERS.get(v,local_masks.KINDS.get(v,_short(v)))
    if k=="combine":
        return local_masks.COMBINE.get(v,_short(v))
    if k in ("start","end") and v:
        return f"{v[0]*100:.0f}% / {v[1]*100:.0f}%"
    return _short(v)


def _layer_delta(owner,old,new):
    """Report named additions, removal, reordering and isolated parameter changes."""
    labels=[]
    rows=[]
    if len(old)!=len(new):
        larger,smaller=(new,old) if len(new)>len(old) else (old,new)
        added=larger is new
        unused=list(smaller)
        for i,m in enumerate(larger):
            if m in unused:
                unused.remove(m)
                continue
            name=_short(m["name"])
            labels.append(("新增" if added else "移除")+"蒙版 · "+name)
            rows.append((f"第 {i+1} 层", "—" if added else name,name if added else "—"))
            if added:
                for k,v in m["adjust"].items():
                    if v:
                        rows.append((local_masks.LABELS[k],"—",_short(v)))
        if not unused:
            return labels,rows
    elif all(a in new for a in old) and all(b in old for b in new):
        return ["调整蒙版顺序"],[(f"第 {i+1} 层",_short(a["name"]),_short(b["name"]))
                                 for i,(a,b) in enumerate(zip(old,new)) if a!=b]
    for i,(a,b) in enumerate(zip(old,new)):
        if a==b:
            continue
        labels.append("蒙版 · "+_short(b["name"]))
        for area,names in (("adjust",local_masks.LABELS),(None,MASK_FIELDS)):
            left,right=(a[area],b[area]) if area else (a,b)
            for k,title in names.items():
                if left.get(k)!=right.get(k):
                    rows.append((f"{i+1} · {title}",_value(owner,k,left.get(k)),_value(owner,k,right.get(k))))
    return labels,rows


def describe(owner,previous,current):
    """Use recorded operations or actual changes, never infer a preset name."""
    if previous is None:
        return "初始状态",[]
    old,s=previous
    p,t=current
    keys=sorted(k for k in p if p[k]!=old.get(k))
    records=[]
    rows=[]
    for key,name in STATE_NAMES.items():
        left,right=s.get(key),t.get(key)
        if left==right:
            continue
        if key=="masks":
            labels,changes=_layer_delta(owner,left or [],right or [])
            rows.extend(changes)
            records.extend(labels)
            continue
        records.append(name)
        if key=="frame":
            a=left or dict(turns=0,angle=0.,mirror=False,bounds=[0.,0.,1.,1.])
            b=right or dict(turns=0,angle=0.,mirror=False,bounds=[0.,0.,1.,1.])
            for field,label_text in (("turns","顺时针旋转"),("mirror","水平镜像"),("angle","校平角度")):
                if a[field]!=b[field]:
                    show=lambda v:_short(v) if field=="mirror" else _short(v*(90 if field=="turns" else 1))+"°"
                    rows.append((label_text,show(a[field]),show(b[field])))
            for field,tit in (("start","裁剪左上"),("end","裁剪右下")):
                part=slice(0,2) if field=="start" else slice(2,4)
                aa,bb=a["bounds"][part],b["bounds"][part]
                if aa!=bb:
                    rows.append((tit,_value(owner,field,aa),_value(owner,field,bb)))
        else:
            rows.append((name,_value(owner,key,left),_value(owner,key,right)))
    for k in keys:
        rows.append((owner.control_title(k),_value(owner,k,old.get(k)),_value(owner,k,p[k])))
    if records and (not keys or s.get("face")!=t.get("face")):
        title=records[0] if len(records)==1 else f"{records[0]} 等 {len(records)} 项"
    elif "subject_treatment" in keys:
        title=treatments.get(p["subject_treatment"]).name
    elif "film_stock" in keys or ("film_enabled" in keys and p["film_enabled"]):
        title="胶片 · "+_value(owner,"film_stock",p["film_stock"])
    elif len(keys)==1:
        title=owner.control_title(keys[0])+"   "+rows[-1][2]
    elif len(keys)>1:
        groups=Counter("胶片冲印" if k.startswith("film_") else
                       mix.GROUPS[mix.category(k)] for k in keys)
        title=("人像与光色" if len(groups)>=4 else "、".join(k for k,_ in groups.most_common(2)))
        title+=f"   ·   {len(keys)} 项"
    else:
        title="参数调整"
    step=getattr(owner,"_direction_history",{}).get(id(p))
    if step and step.params is p and any(not owner._look_layer_key(k) for k in keys):
        choices=step.auto[2]
        scope=choices.get("scope","full")
        if step.mixed:
            title="分项微调"
        elif scope=="full":
            name="仅人像" if step.controls["person"] else "人像精修"
            if not t.get("face") or choices.get("intent")=="balance":
                name="全图调整"
            title=f"{name}   ·   整体力度 {step.controls['strength']:g}"
        elif scope=="makeup":
            title=f"妆容浓度   {choices['makeup_strength']:g}"
        elif scope in ("outline","shape"):
            title=("下颌" if scope=="outline" else "脸型")+f"   ·   塑形力度 {choices['shape']:g}"
    return title,rows


class History(Panel):
    """Compare the selected step with the current one, without changing either."""
    def __init__(self,owner):
        super().__init__(owner,"历史记录","选择一步查看照片和参数变化。回到该步骤后，可用重做向前恢复。",790)
        available=dialog_height(owner)
        compact=available<550
        if compact:
            self.body.setContentsMargins(16,10,16,10)
            self.body.setSpacing(6)
        self.resize(min(940,owner.width()-46),available if compact else min(666,owner.height()-60))
        self.current=owner.history_index
        self.source=owner.preview
        self.profile=owner.display_profile
        self.job=None
        self.closed=False
        self.request=Event()
        self.frames=OrderedDict()
        self.lut_notes={}
        current=owner.history[self.current][0]
        if current["lut_path"]!=owner.params["lut_path"]:
            self.lut_notes[self.current]="LUT 已重连"
        elif current["lut_amount"] and not owner.params["lut_amount"]:
            self.lut_notes[self.current]="LUT 已暂停"
        self.memo=PreviewCache(max_bytes=16*1024**2,extra_bytes=52*1024**2)
        self.work=engine.prepare_preview(self.source,860) if self.source is not None else None
        self.delay=QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.render)
        area=QHBoxLayout()
        area.setSpacing(18)
        self.body.addLayout(area,1)
        left=QVBoxLayout()
        area.addLayout(left,1)
        self.preview=SplitPreview()
        self.preview.setAccessibleName("历史与当前照片预览")
        self.preview.setToolTip("正在准备预览…")
        self.preview.set_split(False)
        left.addWidget(self.preview,1)
        ctrl=QHBoxLayout()
        left.addLayout(ctrl)
        self.status=label("","fileInfo")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        ctrl.addWidget(self.status,1)
        self.split=QCheckBox("分屏")
        self.split.toggled.connect(self.preview.set_split)
        self.split.toggled.connect(self._caption)
        ctrl.addWidget(self.split)
        self.hold=button("按住看当前",style="normal")
        self.hold.pressed.connect(lambda:self.preview.show_before(True))
        self.hold.released.connect(lambda:self.preview.show_before(False))
        ctrl.addWidget(self.hold)
        right=QVBoxLayout()
        area.addLayout(right)
        self.steps=QListWidget()
        self.steps.setObjectName("history")
        self.steps.setAccessibleName("编辑步骤")
        self.steps.setMinimumSize(338,92 if compact else 134)
        self.steps.setMaximumWidth(362)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.deltas=[]
        for i,pair in enumerate(owner.history):
            title,changes=describe(owner,owner.history[i-1] if i else None,pair)
            self.deltas.append(changes)
            prefix="●  " if i==self.current else ""
            item=QListWidgetItem(f"{i+1:02}    "+prefix+title)
            item.setToolTip(("当前步骤   " if i==self.current else "")+title)
            if i==self.current:
                item.setForeground(QColor("#B5C6FF"))
            self.steps.addItem(item)
        right.addWidget(self.steps,3)
        self.subtitle=label("","fileInfo")
        right.addWidget(self.subtitle)
        self.table=QTableWidget(0,3)
        self.table.setAccessibleName("与上一步的参数变化")
        self.table.setHorizontalHeaderLabels(["参数","上一步","这一步"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1,83)
        self.table.setColumnWidth(2,83)
        self.table.setMinimumSize(338,88 if compact else 123)
        self.table.setMaximumWidth(362)
        right.addWidget(self.table,2)
        self.footer("回到这一步")
        self.finished.connect(self.stop)
        self.steps.currentRowChanged.connect(self.select)
        self.steps.itemDoubleClicked.connect(self.accept)
        for b in self.findChildren(QPushButton):
            if b is not self.ok:
                b.setAutoDefault(False)
        # A visible canvas makes the initial view immediate. Never compare
        # that shortcut to a different scale of grain, masks or sharpening.
        self.initial=None
        if owner.canvas.after is not None and owner.canvas.edit_ready and owner.clipping=="off":
            self.initial=owner.canvas.after.scaled(
                860,860,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
        self.steps.setCurrentRow(self.current)
        self.steps.setFocus()

    def stop(self,*_):
        self.closed=True
        self.request.set()
        self.delay.stop()

    def select(self,index):
        if index<0 or self.closed:
            return
        self.request.set()
        self.delay.stop()
        self.ok.setEnabled(index!=self.current)
        rows=self.deltas[index]
        self.subtitle.setText((f"相对上一步   ·   {len(rows)} 项变化" if rows else "初始记录"))
        self.table.setVisible(bool(rows))
        self.table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,text in enumerate(row):
                item=QTableWidgetItem(text)
                item.setToolTip(text)
                if j:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
                if j==2:
                    item.setForeground(QColor("#B8C8FF"))
                self.table.setItem(i,j,item)
        self.table.scrollToTop()
        self.update_frame()

    def _caption(self,*_):
        i=self.steps.currentRow()
        if i<0:
            return
        if i==self.current:
            text=f"当前   ·   第 {i+1:02} 步"
        elif self.split.isChecked():
            text=f"左 当前 {self.current+1:02}   /   右 第 {i+1:02} 步"
        else:
            changed=self.owner.history[i][1].get("frame")!=self.owner.history[self.current][1].get("frame")
            text=f"第 {i+1:02} 步   ·   "+("构图不同" if changed else f"当前 {self.current+1:02}")
        if self.lut_notes.get(i):
            text+="   ·   "+self.lut_notes[i]
        self.status.setText(text)

    def update_frame(self):
        if self.closed:
            return
        i=self.steps.currentRow()
        if i<0:
            return
        reference=self.frames.get(self.current)
        selected=self.frames.get(i)
        if i==self.current and reference is None and self.initial is not None:
            reference=selected=self.initial
        ready=selected is not None and reference is not None
        fits=self.owner.history[i][1].get("frame")==self.owner.history[self.current][1].get("frame")
        compare=ready and i!=self.current
        self.hold.setEnabled(compare)
        self.split.setEnabled(compare and fits)
        if not self.split.isEnabled():
            self.split.setChecked(False)
        if ready:
            self.preview.set_pair(reference,selected)
            self._caption()
            self.status.setToolTip("")
            self.preview.setToolTip("左侧为当前照片，右侧为选中步骤。" if fits else "构图不同，可按住查看当前照片。")
        else:
            self.status.setText("更新预览…")
            self.preview.setToolTip("正在准备预览…")
            self.preview.set_pair(None)
            if self.work is not None and self.job is None:
                self.delay.start(90)

    def render(self):
        if self.closed or self.job is not None:
            return
        from .ui import Job
        index=self.steps.currentRow()
        i=self.current if self.current not in self.frames else index
        if i<0 or i in self.frames:
            return
        self.request=Event()
        cancel=self.request.is_set
        doc,profile,cache=self.work,self.profile,self.memo
        p,s=self.owner.snapshot() if i==self.current else deepcopy(self.owner.history[i])
        note=self.lut_notes.get(i,"") if i==self.current else ""
        choice=None
        if i!=self.current and p.get("lut_path") and p.get("lut_amount"):
            choice=self.owner._history_lut_choice(self.owner.current_path,p["lut_path"])
        def work():
            # Only reuse a choice already made for this photograph. Reading
            # another step must never request a file or mutate the project.
            label=note
            if choice is not None:
                from .lut_recovery import problem
                if problem(p["lut_path"]):
                    if choice.replacement:
                        p["lut_path"]=choice.replacement
                        label="LUT 已重连"
                    else:
                        p["lut_amount"]=0.
                        label="LUT 已暂停"
            rgb,alpha=engine.render_with_alpha(doc,p,portrait_state=s,cache=cache,cancel_check=cancel)
            return display_color.preview_image(rgb_image(rgb,alpha),profile),label
        self.job=Job(i,work)
        self.job.signals.result.connect(self.arrived)
        self.owner.thumbnail_pool.start(self.job)

    @Slot(object,object,object)
    def arrived(self,i,photo,error):
        self.job=None
        if self.closed:
            return
        if not error:
            self.frames[i],self.lut_notes[i]=photo
            while len(self.frames)>8:
                old=next(k for k in self.frames if k!=self.current)
                del self.frames[old]
        elif not self.request.is_set() and error[0]!="cancelled":
            self.status.setText("预览不可用")
            self.preview.setToolTip("未能生成此步预览")
            self.status.setToolTip(error[0])
            self.preview.set_pair(None)
            return
        self.update_frame()
