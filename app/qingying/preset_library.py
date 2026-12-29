"""A local, group-aware preset browser with isolated, cancellable previews."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import os
import re
import threading
import uuid

from PySide6.QtCore import QRect, Qt, QTimer, QSize, Slot
from PySide6.QtGui import QColor, QFont
from .split_preview import SplitPreview
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout,
                               QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QScrollArea, QSizePolicy, QStyledItemDelegate, QStyle,
                               QVBoxLayout, QWidget)

from . import display_color, engine, sync, theme
from .canvas import rgb_image
from .dialogs import choice, dialog_height
from .shell import button, hline, label

ROLE = Qt.ItemDataRole.UserRole
CENTER = Qt.AlignmentFlag.AlignCenter
VCENTER = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft


def export_name(name):
    """Suggest a single ordinary Windows filename, even for imported titles."""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not stem or re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])", stem.split(".")[0]):
        stem = "Silverlay 预设"
    return stem + ".qypreset"


def change_archive(path, directory, restore=False):
    """Move only an entry in this library, without replacing an older archive."""
    src = Path(path)
    old, new = (".archive", ".qypreset") if restore else (".qypreset", ".archive")
    if (src.is_symlink() or src.parent.resolve() != Path(directory).resolve()
            or not src.is_file() or src.suffix.lower() != old):
        raise ValueError("预设已移动或文件类型无效，请刷新预设库")
    target = src.with_suffix(new)
    for _ in range(5):
        try:
            if os.name == "nt":
                # MoveFile on Windows fails if the destination already exists.
                os.rename(src, target)
            else:
                # Do not let POSIX rename silently replace an existing item.
                os.link(src, target)
                src.unlink()
            return target
        except FileExistsError:
            target = src.with_name(uuid.uuid4().hex+new)
    raise FileExistsError("本地已有同名预设，未覆盖原文件")


def subset(preset, groups):
    """Only the explicitly enabled, complete groups; never include coordinates."""
    value = sync.validate_preset(preset)
    if not set(groups).issubset(value["groups"]):
        raise ValueError("预设不含所选参数分组")
    keys = sync.group_keys(groups)
    value = {**value, "groups":list(groups), "values":{k:deepcopy(value["values"][k]) for k in keys
                                                       if k in value["values"]}}
    if value["version"]==2:
        if sync.FACE_GROUPS.intersection(groups):
            value["adjustments"]={k:v for k,v in value["adjustments"].items() if k in keys}
            if "mix" in value:
                from .adaptive_preset import subset_mix
                value["mix"]=subset_mix(value["mix"],groups,value["strategy"])
        else:
            value.pop("strategy")
            value.pop("adjustments")
            value.pop("mix",None)
            value["version"]=1
    return sync.validate_preset(value)


def render_application(doc, params, state, faces, preset, everyone=False, cancel=None,
                       *,measure_doc=None,keep_current_person=False,baseline_out=None):
    """Identical application semantics for the browser and live document."""
    source=measure_doc if measure_doc is not None and preset["version"]==2 else doc
    result = sync.apply_preset(params,state,preset,faces,all_people=everyone,doc=source,
                               cancel=cancel,skip_active=keep_current_person,baseline_out=baseline_out)
    frames = engine.render_with_alpha(doc,result[0],portrait_state=result[1],cancel_check=cancel)
    return result, frames


@dataclass
class _Entry:
    path: Path
    stamp: tuple
    value: dict | None
    error: str = ""

    @property
    def name(self):
        return self.value["name"] if self.value else self.path.name

    @property
    def archived(self):
        return self.path.suffix.lower() == ".archive"

    @property
    def titles(self):
        return [sync.GROUPS[k][0] for k in self.value["groups"]] if self.value else []

    @property
    def adaptive(self):
        return bool(self.value and self.value["version"]==2)

    @property
    def mode(self):
        return "智能适配" if self.adaptive else "固定数值"


def _stamp(path):
    st = path.stat()
    return st.st_size,st.st_mtime_ns


def _entries(directory):
    entries = []
    if not directory.exists():
        return entries
    for path in directory.iterdir():
        if path.suffix.lower() not in (".qypreset",".archive") or not path.is_file() or path.is_symlink():
            continue
        stamp = ()
        try:
            stamp = _stamp(path)
            entries.append(_Entry(path,stamp,sync.load_preset(path)))
        except (ValueError,OSError,RecursionError) as exc:
            entries.append(_Entry(path,stamp,None,str(exc)))
    return sorted(entries,key=lambda e:(-(e.stamp[1] if e.stamp else 0),e.name.casefold()))


class _EntryDelegate(QStyledItemDelegate):
    def sizeHint(self,option,index):
        return QSize(100,56)

    def paint(self,p,option,index):
        title,description,failed = index.data(ROLE)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        box = option.rect.adjusted(0,1,-2,-2)
        p.save()
        if selected or hover:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#303748" if selected else "#292c30"))
            p.drawRoundedRect(box,4,4)
            if selected:
                p.fillRect(box.left(),box.top()+8,3,box.height()-16,QColor(theme.ACCENT))
        font = QFont(option.font)
        font.setPixelSize(14)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor("#f2aa86" if failed else "#f0f1f5"))
        area = QRect(box.left()+12,box.top()+4,box.width()-22,23)
        p.drawText(area,VCENTER,p.fontMetrics().elidedText(title,Qt.TextElideMode.ElideRight,area.width()))
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        p.setFont(font)
        p.setPen(QColor(theme.ACCENT_SOFT if selected else "#abadb7"))
        p.drawText(area.translated(0,21),VCENTER,p.fontMetrics().elidedText(
            description,Qt.TextElideMode.ElideRight,area.width()))
        p.restore()


class PresetLibrary(QDialog):
    def __init__(self,owner):
        super().__init__(owner)
        self.owner = owner
        self.directory = owner.work_folder/"Presets"
        self.master = owner.current_path
        self.targets = owner.selected_paths()
        self.source = owner.preview if self.master and owner.doc is not None else None
        self.initial = owner.snapshot() if self.source is not None else None
        self.faces = deepcopy(owner.faces) if self.source is not None else []
        self.profile = owner.display_profile
        self.application = None
        self.entries = []
        self.visible_entries = []
        self.entry = None
        self.preferences = {}
        self.before = None
        self.proxy = None
        self.valid = self.changed = False
        self._generation = 0
        self._alive = True
        self._active = None
        self._loading = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._begin_preview)
        self.setWindowTitle("Silverlay  ·  个人预设库")
        height = dialog_height(owner)
        compact = height < 570
        self.setMinimumSize(854, 402 if compact else 510)
        self.resize(min(1110,owner.width()-28),height if compact else min(632,owner.height()-52))
        body = QVBoxLayout(self)
        edge = 9 if compact else 15
        body.setContentsMargins(18,edge,18,edge)
        body.setSpacing(6 if compact else 10)
        top = QHBoxLayout()
        top.addWidget(label("个人预设库","largeTitle"))
        self.count = label("","count")
        top.addWidget(self.count)
        top.addStretch()
        self.refresh_button = button("刷新",self.reload,tip="重新读取本地预设文件")
        self.import_button = button("导入预设",self.import_file,"open","normal")
        self.save_button = button("保存当前参数",self.save_current,"plus","normal")
        self.save_button.setEnabled(self.source is not None)
        for b in (self.refresh_button,self.import_button,self.save_button):
            top.addWidget(b)
        body.addLayout(top)
        body.addWidget(hline())

        main = QHBoxLayout()
        main.setSpacing(14)
        left = QWidget()
        left.setFixedWidth(238)
        col = QVBoxLayout(left)
        col.setContentsMargins(0,0,0,0)
        col.setSpacing(8)
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("搜索名称或参数分组")
        col.addWidget(self.search)
        self.filter = choice([("all","全部预设"),("adaptive","智能适配"),("fixed","固定数值")]
                             +[(key,name) for key,(name,_) in sync.GROUPS.items()]
                             +[("issues","需要检查"),("archive","已归档")])
        col.addWidget(self.filter)
        self.list = QListWidget()
        self.list.setMouseTracking(True)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.list.setItemDelegate(_EntryDelegate(self.list))
        self.list.setStyleSheet("QListWidget{background:#18191c;border:0;border-radius:5px;padding:4px;}")
        col.addWidget(self.list,1)
        self.empty = label("")
        self.empty.setAlignment(CENTER)
        self.empty.setWordWrap(True)
        col.addWidget(self.empty,1)
        tools = QHBoxLayout()
        tools.setSpacing(5)
        self.rename = button("重命名",self.rename_entry,style="normal")
        self.export = button("导出",self.export_entry,style="normal",tip="导出整个预设。分组勾选仅控制本次应用。")
        self.archive = button("归档",self.archive_entry,style="normal")
        for b in (self.rename,self.export,self.archive):
            tools.addWidget(b,1)
        col.addLayout(tools)
        main.addWidget(left)

        middle = QVBoxLayout()
        title = QHBoxLayout()
        self.subject = label("","accent")
        self.subject.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        title.addWidget(self.subject,1)
        self.split = button("分屏对比",style="quiet",check=True,tip="左侧为当前调整，右侧为预设效果。拖动图中分隔线进行比较")
        self.split.setChecked(True)
        self.hold = button("按住看当前",style="normal")
        title.addWidget(self.split)
        title.addWidget(self.hold)
        middle.addLayout(title)
        self.canvas = SplitPreview()
        self.canvas.setToolTip("先打开一张照片即可预览" if self.source is None else "正在读取当前调整…")
        self.split.toggled.connect(self.canvas.set_split)
        self.hold.pressed.connect(lambda:self.canvas.show_before(True))
        self.hold.released.connect(lambda:self.canvas.show_before(False))
        middle.addWidget(self.canvas,1)
        self.caption = label("","count")
        self.caption.setAlignment(CENTER)
        middle.addWidget(self.caption)
        self.split.toggled.connect(self._caption)
        main.addLayout(middle,1)

        right = self.right = QWidget()
        right.setObjectName("presetGroups")
        right.setStyleSheet("QWidget#presetGroups{background:#18191c;border-radius:5px;}")
        right.setFixedWidth(242)
        side = QVBoxLayout(right)
        side.setContentsMargins(12,8,12,11)
        side.setSpacing(9)
        row = QHBoxLayout()
        row.addWidget(label("应用分组","accent"))
        row.addStretch()
        self.toggle = button("全选",self.toggle_groups)
        row.addWidget(self.toggle)
        side.addLayout(row)
        self.summary = label("","count")
        side.addWidget(self.summary)
        self.strategy = label("","accent")
        self.strategy.setWordWrap(True)
        side.addWidget(self.strategy)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea{border:0;background:transparent;}")
        group = QWidget()
        group.setStyleSheet("QWidget{background:transparent;}")
        stack = QVBoxLayout(group)
        stack.setContentsMargins(1,2,1,3)
        stack.setSpacing(5)
        self.checks = {}
        for key,(title,_) in sync.GROUPS.items():
            c = QCheckBox(title)
            c.setMinimumHeight(26)
            c.toggled.connect(self._schedule)
            self.checks[key] = c
            stack.addWidget(c)
        stack.addStretch()
        scroll.setWidget(group)
        side.addWidget(scroll,1)
        self.changes = label("","accent")
        self.changes.setWordWrap(True)
        self.changes.setMaximumHeight(56)
        side.addWidget(self.changes)
        self.everyone = QCheckBox("应用到所有已定位人物")
        self.everyone.setStyleSheet("QCheckBox{background:transparent;}")
        self.everyone.setToolTip("不勾选时仅使用当前人物。批量任务会对每张照片分别定位。")
        self.everyone.toggled.connect(self._schedule)
        side.addWidget(self.everyone)
        side.addWidget(hline())
        note = self.group_note = label("","count")
        note.setWordWrap(True)
        side.addWidget(note)
        main.addWidget(right)
        body.addLayout(main,1)
        body.addWidget(hline())
        foot = QHBoxLayout()
        self.status = label("","count")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.status.setWordWrap(True)
        self.status.setMaximumHeight(42)
        foot.addWidget(self.status,1)
        foot.addWidget(button("关闭",self.reject))
        self.batch = button(f"应用到已选  ·  {len(self.targets)} 张",lambda:self.apply("selected"),style="normal")
        self.current = button("应用当前照片",lambda:self.apply("current"),style="primary")
        foot.addWidget(self.batch)
        foot.addWidget(self.current)
        body.addLayout(foot)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
        self.search.textChanged.connect(self._filter)
        self.filter.currentIndexChanged.connect(self._filter)
        self.list.currentRowChanged.connect(self._select)
        self.reload()
        self.search.setFocus()

    def _message(self,text,warning=False):
        self.status.setToolTip(text)
        self.status.setText(self.status.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideMiddle, max(360,self.width()-490)))
        self.status.setStyleSheet("color:#f1b08f;" if warning else "")

    def reload(self,select=None):
        desired = select or (self.entry.path if self.entry else None)
        try:
            self.entries = _entries(self.directory)
        except OSError as exc:
            self.owner.error(str(exc))
            self.entries = []
        if select is not None:
            self._loading = True
            self.search.clear()
            self.filter.setCurrentIndex(0)
            self._loading = False
        self._filter(prefer=desired)

    def _filter(self,*_,prefer=None):
        if self._loading:
            return
        target = prefer or (self.entry.path if self.entry else None)
        category = self.filter.currentData()
        words = self.search.text().casefold().split()
        self.visible_entries = []
        restore = 0
        self.list.blockSignals(True)
        self.list.clear()
        for item in self.entries:
            if item.archived != (category == "archive"):
                continue
            if category == "issues" and not item.error:
                continue
            if category in sync.GROUPS and (not item.value or category not in item.value["groups"]):
                continue
            if category in ("fixed","adaptive") and (not item.value or item.adaptive!=(category=="adaptive")):
                continue
            direction=""
            if item.adaptive:
                from .adaptive_preset import describe
                direction=describe(item.value["strategy"])
            text = " ".join((item.name,item.mode,direction,*item.titles)).casefold()
            if not all(word in text for word in words):
                continue
            if target == item.path:
                restore = len(self.visible_entries)
            self.visible_entries.append(item)
            entry = QListWidgetItem()
            desc = ("文件异常，请检查" if item.error else
                    f"{item.mode}  ·  {len(item.titles)} 组   "+(direction.split("   ")[0] or "、".join(item.titles)))
            entry.setData(ROLE,(item.name,desc,bool(item.error)))
            entry.setToolTip(item.error or (item.name+"\n"+item.mode+"  "+direction+"\n"+
                                            "、".join(item.titles)+"\n"+item.path.name))
            self.list.addItem(entry)
        if self.visible_entries:
            self.list.setCurrentRow(restore)
        self.list.blockSignals(False)
        self.count.setText(f"  {len(self.visible_entries)} 个")
        self.list.setVisible(bool(self.visible_entries))
        self.empty.setVisible(not self.visible_entries)
        self.right.setVisible(bool(self.entries))
        self.split.setVisible(bool(self.entries))
        self.hold.setVisible(bool(self.entries))
        self.current.setVisible(bool(self.entries))
        self.batch.setVisible(bool(self.entries))
        self.refresh_button.setVisible(bool(self.entries))
        self.save_button.setObjectName("normal" if self.entries else "primary")
        self.save_button.style().unpolish(self.save_button)
        self.save_button.style().polish(self.save_button)
        for b in (self.rename,self.export,self.archive):
            b.setVisible(bool(self.entries))
        if category=="all" and not words and self.entries:
            self.empty.setText("暂无启用的预设\n\n从“已归档”中恢复，或保存当前参数")
        elif category!="all" or words:
            self.empty.setText("没有符合条件的预设")
        else:
            self.empty.setText("还没有个人预设\n\n保存当前参数，或导入本地\n.qypreset 文件")
        self._select(self.list.currentRow())

    def _select(self,row):
        self._loading = True
        self.entry = self.visible_entries[row] if 0 <= row < len(self.visible_entries) else None
        entry = self.entry
        available = bool(entry and entry.value)
        archived = bool(entry and entry.archived)
        self.rename.setEnabled(available and not archived)
        self.archive.setEnabled(bool(entry))
        self.archive.setText("恢复" if archived else "归档")
        self.archive.setToolTip("恢复至个人预设列表" if archived else "移入本地归档，可恢复")
        self.export.setEnabled(available)
        # Searching or changing the group filter must not silently re-enable
        # options the photographer excluded in this session.
        selected,everyone = self.preferences.get((entry.path,entry.stamp),
            (entry.value["groups"],False)) if available else ([],False)
        self.everyone.setChecked(everyone)
        for key,box in self.checks.items():
            included = bool(available and key in entry.value["groups"])
            box.setVisible(included)
            box.setChecked(included and key in selected)
            box.setEnabled(not archived)
            adaptive=bool(included and entry.adaptive and key in sync.FACE_GROUPS)
            outline=adaptive and key=="shape" and entry.value["strategy"]["scope"]=="outline"
            box.setText(("仅下颌轮廓" if outline else sync.GROUPS[key][0])+("  ·  适配" if adaptive else ""))
            if adaptive:
                box.setToolTip("只适配 V 形轮廓、下巴宽度和长度" if outline else
                               "重新测量每位目标人物。不会复制来源照片的脸型数值或人物方案。")
                continue
            if included:
                params = [k for k in sync.GROUPS[key][1] if k in entry.value["values"]]
                titles = [self.owner.control_title(k) for k in params]
                box.setToolTip(f"共 {len(params)} 项，含默认值\n"+"、".join(titles[:15])
                               +("…" if len(titles)>15 else ""))
        self._loading = False
        self._subject()
        self._schedule()

    def _subject(self):
        name = self.entry.name if self.entry else "当前照片"
        self.subject.setToolTip(name)
        self.subject.setText(self.subject.fontMetrics().elidedText(
            name,Qt.TextElideMode.ElideMiddle,max(90,self.subject.width()-5)))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"subject"):
            self._subject()

    def groups(self):
        return [key for key,box in self.checks.items() if box.isChecked()]

    def toggle_groups(self):
        if not self.entry or not self.entry.value:
            return
        self._loading = True
        value = len(self.groups()) < len(self.entry.value["groups"])
        for key in self.entry.value["groups"]:
            self.checks[key].setChecked(value)
        self._loading = False
        self._schedule()

    def candidate(self):
        if not self.entry or self.entry.archived or not self.entry.value:
            return None
        groups = self.groups()
        if self.entry.adaptive and groups and sync.FACE_GROUPS.issuperset(groups):
            from .adaptive_preset import muted
            value=self.entry.value
            if muted(groups,value["strategy"],value.get("mix")):
                return None
        return subset(self.entry.value,groups) if groups else None

    def _everyone(self):
        return self.everyone.isEnabled() and self.everyone.isChecked()

    def _caption(self,*_):
        if not self.master:
            self.caption.clear()
            return
        if self.canvas.can_drag:
            self.caption.setText("左侧  当前调整     /     右侧  预设效果    ·    拖动分隔线比较")
        else:
            note = "预设效果" if self.canvas.after is not None else "当前调整"
            name = Path(self.master).name
            self.caption.setText(note+"   ·   "+self.caption.fontMetrics().elidedText(
                name,Qt.TextElideMode.ElideMiddle,max(135,self.width()-690)))
        self.caption.setToolTip(self.master)

    def _buttons(self):
        comparable = self.canvas.after is not None and self.canvas.before is not None
        self.split.setEnabled(comparable)
        self.hold.setEnabled(comparable)
        self._caption()
        self.current.setEnabled(self.valid and self.changed and self.source is not None)
        self.current.setToolTip("只修改当前照片，可撤销" if self.changed else "当前照片没有可应用的变化")
        only_master = self.targets == [self.master]
        self.batch.setEnabled(self.valid and bool(self.targets) and not only_master)
        note = ("只选了当前照片，请使用右侧按钮" if only_master else
                "已选范围包含当前照片" if self.master in self.targets else
                "已选范围不含当前照片" if self.targets else "请先在图库或底栏多选照片")
        self.batch.setToolTip(note)

    def _schedule(self,*_):
        if self._loading or not self._alive:
            return
        self._generation += 1
        self._timer.stop()
        if self._active:
            self._active[1].set()
        self.valid = self.changed = False
        self.canvas.set_pair(self.before)
        selected = self.groups()
        entry = self.entry
        present = len(entry.value["groups"]) if entry and entry.value else 0
        if present:
            self.preferences[(entry.path,entry.stamp)] = (selected,self.everyone.isChecked())
        self.changes.clear()
        self.changes.hide()
        count = sum(k in entry.value["values"] for k in sync.group_keys(selected)) if selected else 0
        dynamic=bool(entry and entry.adaptive and sync.FACE_GROUPS.intersection(selected))
        self.strategy.setVisible(dynamic)
        if dynamic:
            from . import mix
            from .adaptive_preset import describe,subset_mix
            policy=entry.value["strategy"]
            changes=[key for key in entry.value["adjustments"] if key in sync.group_keys(selected)]
            amounts=subset_mix(entry.value.get("mix",{}),selected,policy)
            description=describe(policy,compact=True)
            brief=[f"{mix.GROUPS[k]} {v:g}%" for k,v in amounts.items()]
            line="  ·  ".join(brief)
            self.strategy.setText(description+("\n"+self.strategy.fontMetrics().elidedText(
                line,Qt.TextElideMode.ElideRight,210) if brief else ""))
            self.strategy.setToolTip(description+"\n"+line+"\n"+"、".join(
                f"{self.owner.control_title(k)} {entry.value['adjustments'][k]:+g}" for k in changes))
            self.summary.setText(f"智能适配   ·   {len(selected)} / {present} 组"+
                                 (f"   ·   微调 {len(changes)} 项" if changes else ""))
            self.group_note.setText("适配组按目标人物重算，其他组使用固定数值。")
        else:
            self.summary.setText(f"已选 {len(selected)} / {present} 组  ·  {count} 项参数")
            self.group_note.setText("按固定数值替换组内参数，含默认值。裁剪、局部蒙版、手动笔迹和液化保留在各自照片中。")
        self.toggle.setEnabled(bool(present) and not entry.archived)
        self.toggle.setText("清空" if present and len(selected)==present else "全选")
        self.everyone.setEnabled(bool(sync.PERSON_GROUPS.intersection(selected)) and not entry.archived)
        self.everyone.setVisible(bool(entry and entry.value and sync.PERSON_GROUPS.intersection(entry.value["groups"])))
        candidate = self.candidate()
        active = candidate is not None
        if entry and entry.error:
            self._message("无法读取预设  ·  "+entry.error,True)
        elif entry and entry.archived:
            self._message("该预设已归档，恢复至列表后即可应用")
        elif entry and not active and selected:
            self._message("所选人像分项力度均为 0，请勾选其他分组")
        elif entry and not active:
            self._message("请选择至少一个分组，未勾选的分组保留各照片原有参数")
        elif self.source is None:
            self.valid = active
            patch = candidate["values"] if candidate else {}
            if patch.get("lut_path") and patch.get("lut_amount") and not Path(patch["lut_path"]).is_file():
                self.valid = False
                self._message("预设引用的 LUT 文件不存在，可取消勾选滤镜分组",True)
            else:
                self._message("没有打开的主图。批量应用会逐张校验，异常项不写入调整。")
        elif active:
            self._message("正在使用当前照片生成预览…")
        else:
            self._message("预览和关闭不会修改当前调整")
        self._buttons()
        if self.source is not None and (active or self.before is None):
            self._timer.start(90)

    def _begin_preview(self):
        if not self._alive or self._active or self.source is None:
            return
        from .ui import Job
        value = self.candidate()
        if value is None and self.before is not None:
            return
        cancel = threading.Event()
        master,small,existing = self.source,self.proxy,self.before
        params,state = self.initial
        faces,profile,everyone = self.faces,self.profile,self._everyone()
        def work():
            def check():
                if cancel.is_set():
                    raise engine.RenderCancelled("已取消预览")
            def screen(frames):
                check()
                result = display_color.preview_image(rgb_image(*frames),profile)
                check()
                return result
            check()
            proxy = small if small is not None else engine.prepare_preview(master,720)
            before = existing
            notices = []
            if before is None:
                try:
                    before = screen(engine.render_with_alpha(proxy,params,portrait_state=state,
                                                            cancel_check=cancel.is_set))
                except engine.RenderCancelled:
                    raise
                except (ValueError,OSError,RuntimeError) as exc:
                    # A valid look can replace an old missing LUT. Do not
                    # prevent that repair just because the before-image fails.
                    if value is None:
                        raise
                    notices.append("原调整无法显示，仅预览应用结果。"+str(exc))
            if value is None:
                return proxy,before,None,[],False,[],""
            try:
                applied,frames = render_application(proxy,params,state,faces,value,everyone,cancel.is_set,
                                                    measure_doc=master)
                keys=sync.group_keys(value["groups"]) if value["version"]==2 else value["values"]
                changed = {key:applied[0][key] for key in keys if params[key]!=applied[0][key]}
                return proxy,before,screen(frames),notices+applied[2],(params,state)!=applied[:2],changed,""
            except engine.RenderCancelled:
                raise
            except Exception as exc:
                return proxy,before,None,[],False,[],str(exc) or type(exc).__name__
        job = Job("preset-preview",work)
        job.signals.result.connect(self._ready,Qt.ConnectionType.QueuedConnection)
        self._active = self._generation,cancel,job
        # The main renderer owns the pool lifetime. Only one preview may be
        # queued at once, and a closed library never receives its pixels.
        self.owner.pool.start(job)

    @Slot(object,object,object)
    def _ready(self,kind,result,error):
        if not self._alive or self._active is None:
            return
        generation,cancel,_ = self._active
        self._active = None
        if generation!=self._generation or cancel.is_set():
            if not self._timer.isActive():
                self._begin_preview()
            return
        if error:
            self.canvas.setToolTip("无法读取当前调整")
            self.canvas.update()
            self._message("无法预览  ·  "+error[0],True)
            return
        self.proxy,self.before,after,warnings,self.changed,changed,issue = result
        self.canvas.set_pair(self.before,after)
        self.valid = after is not None
        self._buttons()
        if changed:
            titles = [self.owner.control_title(k).split("·")[0].strip() for k in changed]
            self.changes.setToolTip("、".join(
                f"{title} {value:g}" if type(value) in (int,float) else title
                for title,value in zip(titles,changed.values())))
            text = self.changes.fontMetrics().elidedText("、".join(titles),Qt.TextElideMode.ElideRight,210)
            if self.entry.adaptive and sync.FACE_GROUPS.intersection(self.groups()):
                highlights=[f"{name} {changed[key]:g}" for key,name in (
                    ("eye_size","眼睛大小"),("nose_width","鼻翼"),("v_face","V 脸"),
                    ("skin_smooth","磨皮"),("skin_uniform","匀色"),("eye_detail","眼部细节"),
                    ("lip_tint","唇妆"),("body_match","脸颈协调")) if key in changed]
                if highlights:
                    text="   ·   ".join(highlights[:2])
            self.changes.setText(f"主图分组内变化 {len(changed)} 项\n"+text)
            self.changes.show()
        if issue:
            self._message("未应用  ·  "+issue,True)
        elif warnings:
            self._message("  ·  ".join(warnings),True)
        elif after is not None:
            self._message("预览完成，可应用或继续选择参数分组" if self.changed else "所选参数与当前照片一致")

    def _unchanged(self):
        entry = self.entry
        if entry is None:
            return False
        try:
            if entry.path.is_symlink() or _stamp(entry.path)!=entry.stamp:
                raise ValueError("预设文件已更改，请重新确认")
            if entry.value and sync.load_preset(entry.path)!=entry.value:
                raise ValueError("预设内容已更改，请重新确认")
            return True
        except (OSError,ValueError,RecursionError) as exc:
            self.reload()
            self.owner.error(str(exc))
            return False

    def apply(self,mode):
        target = self.current if mode=="current" else self.batch
        if not target.isEnabled() or not self.valid or not self._unchanged():
            return
        if self.initial is not None and self.owner.snapshot()!=self.initial:
            self.valid = False
            self._buttons()
            self._message("主图调整已经改变，请关闭并重新打开预设库",True)
            return
        candidate = self.candidate()
        if candidate is not None:
            self.application = mode,candidate,self._everyone()
            self.accept()

    def save_current(self):
        path = self.owner.save_preset(parent=self)
        if path:
            self.reload(path)

    def import_file(self):
        path = self.owner.import_preset(parent=self)
        if path:
            self.reload(path)

    def rename_entry(self):
        if self._unchanged() and self.entry.value:
            preference = self.preferences.get((self.entry.path,self.entry.stamp))
            path = self.owner.rename_preset(self.entry.path,self.entry.value,parent=self)
            if path:
                if preference:
                    self.preferences[(path,_stamp(path))] = preference
                self.reload(path)

    def export_entry(self):
        if self._unchanged() and self.entry.value:
            target = self.owner.export_preset(self.entry.value,parent=self)
            if target:
                if target.parent.resolve() == self.directory.resolve():
                    self.reload(target)
                self._message("已导出完整预设  ·  "+target.name)

    def archive_entry(self):
        if self._unchanged():
            restore = self.entry.archived
            dest = self.owner.retire_preset(self.entry.path,parent=self,restore=restore)
            if dest:
                self.reload(dest if restore else None)
                self._message("已恢复到个人预设" if restore else "已移至归档，可从上方分组筛选恢复")

    def shutdown(self):
        self._alive = False
        self._timer.stop()
        if self._active:
            self._active[1].set()
        self.deleteLater()
