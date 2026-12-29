"""Photographer-reviewed RAW star and colour transfer, kept out of image data."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor,QPainter,QPixmap
from PySide6.QtWidgets import (QAbstractItemView,QButtonGroup,QCheckBox,QFileDialog,
    QHBoxLayout,QHeaderView,QMessageBox,QSizePolicy,QTableView)

from . import catalog,xmp
from .dialogs import Panel,choice,dialog_height
from .proof_dialog import ProofTask
from .shell import button,label,SourceCaption

ROLE=Qt.ItemDataRole
FLAGS=Qt.ItemFlag
CHECK=Qt.CheckState
STATUS={"keep":"留用","reject":"排除","none":""}


def describe(rating,color,flag):
    stars=f"{rating} 星" if rating else "无星"
    return "  ·  ".join(s for s in (stars,catalog.LABELS[color],STATUS[flag]) if s)


def describe_packet(packet):
    if packet.rating==-1:
        text="−1 排除"
    elif packet.rating is not None:
        text=f"{packet.rating} 星"
    else:
        text=""
    if packet.label is not None:
        text+=("  ·  " if text else "")+(packet.label or "无色标")
    return text or "—"


class Changes(QAbstractTableModel):
    def __init__(self,owner):
        super().__init__(owner)
        self.owner=owner
        self.rows=()
        self.columns=()
        self.active=set()
        self.wanted=set()
        self.info=[]
        self.swatches={}
        for i,hex_color in enumerate(catalog.SWATCHES):
            dot=QPixmap(22,22)
            dot.setDevicePixelRatio(2.)
            dot.fill(Qt.GlobalColor.transparent)
            painter=QPainter(dot)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(hex_color))
            painter.drawEllipse(1,1,9,9)
            painter.end()
            self.swatches[i]=dot

    def rowCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self,n,orientation,role):
        if role==ROLE.DisplayRole and orientation==Qt.Orientation.Horizontal:
            return self.columns[n]

    def load(self,rows):
        self.wanted={i for i,row in enumerate(rows) if not row.paired and
                     not (self.owner.folder and row.data and not row.data.digest)}
        self.configure(rows)

    def configure(self,rows=None):
        self.beginResetModel()
        if rows is not None:
            self.rows=tuple(rows)
        write=self.owner.write
        opts=self.owner.options()
        self.columns=("选中","相机原片","图库标记","写入 XMP" if write else "应用后","核对结果")
        self.active.clear()
        self.info=[]
        for i,row in enumerate(self.rows):
            s=row.shot
            after="—"
            tint=None
            warning=False
            if row.error:
                explain=row.error
            elif write:
                packet=xmp.packet_for(s,opts)
                if packet.rating is not None or packet.label is not None:
                    after=describe_packet(packet)
                    tint=packet.color
                    explain="新建 "+Path(row.path).name
                    self.active.add(i)
                else:
                    explain="无待写标记"
            else:
                patch=row.changes(opts)
                if patch:
                    tint=patch.get("label",s.label)
                    after=describe(patch.get("rating",s.rating),patch.get("label",s.label),patch.get("flag",s.flag))
                    self.active.add(i)
                    explain="将核对原片指纹" if row.data.digest else "按同名匹配"
                else:
                    explain="没有变化"
                if opts.colors and row.data.label is not None and row.data.color is None:
                    explain="忽略自定义色标，"+explain
                    warning=True
                if row.data.rating==-1 and not opts.rejects:
                    explain="已忽略 −1，"+explain
                    warning=True
            if row.paired:
                explain="同名 JPEG  ·  "+explain
                warning=True
            self.info.append((Path(s.path).name,describe(s.rating,s.label,s.flag),after,explain,warning,tint))
        self.endResetModel()
        self.owner.refresh()

    def flags(self,index):
        val=FLAGS.ItemIsSelectable|FLAGS.ItemIsEnabled
        if index.column()==0 and index.row() in self.active:
            val|=FLAGS.ItemIsUserCheckable
        return val

    def data(self,index,role=ROLE.DisplayRole):
        if not index.isValid():
            return None
        i,k=index.row(),index.column()
        row=self.rows[i]
        if role==ROLE.DecorationRole and k in (2,3):
            color=row.shot.label if k==2 else self.info[i][5]
            return self.swatches.get(color)
        if role==ROLE.CheckStateRole and k==0 and i in self.active:
            return CHECK.Checked if i in self.wanted else CHECK.Unchecked
        if role==ROLE.DisplayRole and k:
            return self.info[i][k-1]
        if role==ROLE.ToolTipRole:
            names=[row.shot.path,row.path]
            if row.data:
                names.append("XMP　"+describe_packet(row.data))
            names.append(self.info[i][3])
            # Keep file names and colour labels as literal, non-rich tooltip text.
            from html import escape
            return "<qt>"+"<br>".join(escape(v) for v in names if v)+"</qt>"
        if role==ROLE.ForegroundRole:
            if k==4 and (self.info[i][4] or row.error):
                return QColor("#ecc28a")
            if i not in self.active:
                return QColor("#a2a6b0")
            if k==3:
                return QColor("#b7c6ff")

    def setData(self,index,value,role):
        if role!=ROLE.CheckStateRole or index.column()!=0 or index.row() not in self.active:
            return False
        if value in (CHECK.Checked,CHECK.Checked.value):
            self.wanted.add(index.row())
        else:
            self.wanted.discard(index.row())
        self.dataChanged.emit(index,index,[ROLE.CheckStateRole])
        self.owner.refresh()
        return True

    def set_all(self,value):
        self.wanted=set(self.active) if value else set()
        if self.rows:
            self.dataChanged.emit(self.index(0,0),self.index(len(self.rows)-1,0),[ROLE.CheckStateRole])
        self.owner.refresh()

    def checked(self):
        return tuple(self.rows[i] for i in sorted(self.active & self.wanted))


class TransferPanel(Panel):
    def __init__(self,owner):
        super().__init__(owner,"XMP 星级与色标","仅交换相机 RAW 旁的独立选片标记。原片像素、显影参数与项目备注保持不变。",795)
        screen=owner.screen().availableGeometry()
        height=dialog_height(owner)
        compact=height<565
        self.resize(min(screen.width()-36,956),min(618,height))
        self.folder=None
        self.write=False
        self.complete=False
        self.setObjectName("xmpPanel")
        self.action_result=None
        if compact:
            self.body.setContentsMargins(16,9,16,9)
        self.body.setSpacing(5 if compact else 10)
        mode=QHBoxLayout()
        self.body.addLayout(mode)
        buttons=QButtonGroup(self)
        self.read_tab=button("读取到图库",None,"in","seg",check=True)
        self.new_tab=button("新建 XMP",None,"export","seg",check=True)
        self.read_tab.setChecked(True)
        for switch in (self.read_tab,self.new_tab):
            buttons.addButton(switch)
            switch.setMinimumWidth(114)
            mode.addWidget(switch)
        mode.addStretch()
        self.scope=choice([("selected",f"当前选区  ·  {len(owner.selected_paths())} 张"),
                           ("visible",f"筛选结果  ·  {len(owner.shown)} 张"),
                           ("all",f"整个项目  ·  {len(owner.paths)} 张")])
        self.scope.setAccessibleName("选择处理范围")
        self.scope.setMinimumWidth(158)
        mode.addWidget(self.scope)
        mode.addWidget(button("重新检查",self.scan,"reset","normal"))
        area=QHBoxLayout()
        self.body.addLayout(area)
        self.location=SourceCaption()
        self.location.setMinimumWidth(0)
        self.location.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        area.addWidget(self.location,1)
        self.local=button("原片目录",self.use_local,style="normal")
        self.custom=button("选择文件夹",self.choose_folder,"open","normal")
        area.addWidget(self.local)
        area.addWidget(self.custom)
        toggles=QHBoxLayout()
        self.body.addLayout(toggles)
        self.rating=QCheckBox("星级")
        self.color=QCheckBox("色标")
        self.rejects=QCheckBox("交换排除标记（−1）")
        self.language=choice([("en","英文色标"),("zh","中文色标")])
        self.language.setAccessibleName("写出的 XMP 色标名称")
        self.rating.setChecked(True)
        self.color.setChecked(True)
        self.rejects.setToolTip("XMP 的 −1 表示排除。读取时只设置排除旗标，保留原星级。写出时用 −1 代替星级。")
        self.color.setToolTip("读取中英文颜色名称。空色标可清除原色标，未知名称会保留图库原值。")
        for w in (self.rating,self.color,self.rejects):
            toggles.addWidget(w)
            w.toggled.connect(self.configure)
        toggles.addStretch()
        toggles.addWidget(self.language)
        self.language.hide()
        self.language.currentIndexChanged.connect(self.configure)
        self.rows=Changes(self)
        self.table=QTableView()
        self.table.setObjectName("xmpRows")
        self.table.setAccessibleName("各张相机原片的调整前后标记")
        self.table.setModel(self.rows)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(86 if compact else 136)
        self.table.clicked.connect(self.toggle_row)
        self.body.addWidget(self.table,1)
        choice_row=QHBoxLayout()
        self.body.addLayout(choice_row)
        self.every=button("勾选可用项",lambda:self.rows.set_all(True),style="normal")
        self.none=button("清空勾选",lambda:self.rows.set_all(False),style="normal")
        choice_row.addWidget(self.every)
        choice_row.addWidget(self.none)
        choice_row.addStretch()
        self.stats=label("","accent")
        choice_row.addWidget(self.stats)
        self.explain=label("","hint")
        self.explain.setWordWrap(True)
        self.explain.setMinimumHeight(34)
        self.body.addWidget(self.explain)
        self.footer("应用",self.commit)
        self.ok.setAutoDefault(False)
        self.ok.setDefault(False)
        self.ok.setEnabled(False)
        self.new_tab.toggled.connect(self.set_mode)
        self.scope.currentIndexChanged.connect(self.scan)

    def toggle_row(self,index):
        # The first column already delegates to Qt's native checkbox.
        if index.column() and index.row() in self.rows.active:
            target=self.rows.index(index.row(),0)
            old=self.rows.data(target,ROLE.CheckStateRole)
            self.rows.setData(target,CHECK.Unchecked if old==CHECK.Checked else CHECK.Checked,ROLE.CheckStateRole)

    def paths(self):
        return {"selected":self.owner.selected_paths(),"visible":self.owner.shown,
                "all":self.owner.paths}[self.scope.currentData()]

    def set_mode(self,write):
        self.write=write
        self.language.setVisible(write)
        self.scan()

    def choose_folder(self):
        path=QFileDialog.getExistingDirectory(self,"选择 XMP 文件夹",str(self.folder or Path(self.paths()[0]).parent))
        if path:
            self.folder=Path(path)
            self.scan()

    def use_local(self):
        self.folder=None
        self.scan()

    def options(self):
        return xmp.Options(self.rating.isChecked(),self.color.isChecked(),self.rejects.isChecked(),
                           self.language.currentData()=="zh")

    def configure(self,*_):
        self.language.setEnabled(self.color.isChecked())
        self.rows.configure()

    def scan(self,*_):
        owner=self.owner
        targets=tuple(xmp.Shot.from_info(p,owner.records[p],unverified=owner._needs_relink(p),
                                  stamp=owner._import_stamps.get(p)) for p in self.paths())
        target="写到" if self.write else "读取"
        self.location.setText(target+"    "+(str(self.folder) if self.folder else "每张 RAW 所在的文件夹"))
        self.location.setToolTip(str(self.folder) if self.folder else "同名后缀 .xmp")
        self.local.setEnabled(self.folder is not None)
        self.explain.setText(
            ("保留已有的 XMP。新文件含原片指纹，同名 JPEG 可能共用标记，默认不勾选。"
             "新建文件不会随图库撤销。")
            if self.write else
            ("同名匹配需核实拍摄内容。外部目录缺少原片指纹、同名 JPEG 的条目默认不勾选。"
             "只更新勾选的 RAW，图库内可按 Ctrl+Z 撤销。"))
        folder,write=self.folder,self.write
        def run(cancel,progress):
            return xmp.inspect(targets,directory=folder,write=write,cancel=cancel,progress=progress)
        if not targets:
            rows=()
        else:
            rows=ProofTask(owner,"正在检查 XMP",len(targets),run).run()
        self.rows.load(rows or ())
        if len(self.rows.rows)>0:
            self.table.scrollToTop()
        head=self.table.horizontalHeader()
        head.setStretchLastSection(True)
        for n,width in enumerate((58,173,151,161)):
            head.setSectionResizeMode(n,QHeaderView.ResizeMode.Interactive)
            head.resizeSection(n,width)
        if targets and rows is None:
            self.stats.setText("未完成检查，请重新检查")

    def refresh(self):
        count=len(self.rows.active & self.rows.wanted)
        total=len(self.rows.rows)
        self.stats.setText(f"共 {total} 张    ·    可处理 {len(self.rows.active)} 张    ·    已勾选 {count} 张")
        self.every.setEnabled(bool(len(self.rows.active)-count))
        self.none.setEnabled(bool(count))
        self.ok.setText(f"新建 {count} 份 XMP" if self.write else f"应用到 {count} 张")
        self.ok.setEnabled(count>0)

    def commit(self):
        chosen=self.rows.checked()
        if not chosen or self.owner.locked():
            return
        folder,write,opts=self.folder,self.write,self.options()
        def run(cancel,progress):
            return xmp.transfer(chosen,opts,directory=folder,write=write,cancel=cancel,progress=progress)
        result=ProofTask(self.owner,"核对原片并新建 XMP" if write else "核对原片与选片标记",len(chosen),run).run()
        if result is None:
            return
        self.action_result=result
        if write:
            n=len(result.completed)
            message=f"新建 {n} 份 XMP，保留所有原片与已有文件。"
            if result.cancelled:
                message+="已取消剩余任务。"
            if result.errors:
                message+=f"\n有 {len(result.errors)} 份未能写出。\n"+"\n".join(
                         f"{name}　{error}" for name,error in result.errors[:6])
            report=QMessageBox(QMessageBox.Icon.Information,"XMP 写出结果","",parent=self)
            report.setTextFormat(Qt.TextFormat.PlainText)
            report.setText(message)
            report.exec()
        else:
            try:
                updates,step=xmp.metadata_transaction(result,self.owner.records)
            except ValueError as error:
                self.owner.error(str(error))
                return
            if updates:
                self.owner.records.update(updates)
                self.owner._order_actions=(self.owner._order_actions+[step])[-50:]
                self.owner._redo_order_actions=[]
                self.owner._state_changed()
                self.owner.sort_photos()
                self.owner.statusBar().showMessage(f"已读取 {len(updates)} 张 RAW 的标记。图库中 Ctrl+Z 撤销。",8000)
        self.complete=True
        super().accept()


def review_selection(owner):
    if owner.locked() or not owner.selected_paths():
        return
    dialog=TransferPanel(owner)
    try:
        dialog.scan()
        dialog.exec()
    finally:
        dialog.deleteLater()
