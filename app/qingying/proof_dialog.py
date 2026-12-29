"""Make a local proof book and verify returning client choices before applying."""
from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt,Signal,Slot,QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView,QCheckBox,QDialog,QFileDialog,QFormLayout,
        QHBoxLayout,QHeaderView,QLineEdit,QMenu,QMessageBox,QProgressBar,QTableWidget,QTableWidgetItem)

from . import proofbook
from .dialogs import Panel,choice,dialog_height
from .shell import button,label,hline


class BookPanel(Panel):
    def __init__(self,owner):
        super().__init__(owner,"客户选片册","生成单个离线网页，客户可以浏览、挑片、写备注，下载选片结果后交回工作室。",526,scrollable=True)
        self.body.addWidget(hline())
        scope=[("selection","已选照片",owner.selected_paths()),
               ("visible","图库当前可见",owner.shown),
               ("keep","全项目留用",[p for p in owner.paths if owner.records[p]["flag"]=="keep"])]
        self.paths={k:[p for p in paths if owner.records[p]["flag"]!="reject"] for k,_,paths in scope}
        self.group=choice([(k,f"{name}    ·    {len(self.paths[k])} 张") for k,name,_ in scope])
        self.group.setAccessibleName("校样范围")
        self.title=QLineEdit("选片校样")
        self.title.setMaxLength(48)
        self.title.setAccessibleName("客户看到的选片册标题")
        self.watermark=QLineEdit()
        self.watermark.setMaxLength(32)
        self.watermark.setPlaceholderText("可选，显示在每张小样右下角")
        self.watermark.setAccessibleName("文字水印")
        for w in (self.title,self.watermark):
            w.setObjectName("field")
        self.edge=choice([(n,f"{n} 像素") for n in (800,960,1280,1600)])
        self.edge.setCurrentIndex(2)
        self.edge.setAccessibleName("小样长边")
        form=QFormLayout()
        form.setVerticalSpacing(11)
        form.setHorizontalSpacing(19)
        for name,w in (("标题",self.title),("范围",self.group),("长边上限",self.edge),("水印",self.watermark)):
            form.addRow(name,w)
        self.body.addLayout(form)
        self.note=label("","accent")
        self.note.setWordWrap(True)
        self.body.addWidget(self.note)
        self.body.addWidget(hline())
        self.body.addWidget(label("文件中有哪些内容","sectionTitle"))
        privacy=label("按当前编辑制作 sRGB 小样，保留画面和您填写的文字。自动略过排除项，不含原片路径、EXIF、配方或工作室备注。","count")
        privacy.setWordWrap(True)
        self.body.addWidget(privacy)
        tip=label("仅在本机生成。网页中的图像可以被提取，水印只作标识。对应关系保存在本机 Proofs 目录，回传时需要它。","muted")
        tip.setWordWrap(True)
        tip.setToolTip(str(Path(owner.work_folder)/"Proofs"))
        self.body.addWidget(tip)
        self.footer("选择保存位置")
        self.group.currentIndexChanged.connect(self.refresh)
        self.title.textChanged.connect(self.refresh)
        self.refresh()

    def refresh(self,*_):
        count=len(self.selected())
        valid=1<=count<=proofbook.MAX_PHOTOS
        if not count:
            message="此范围内没有可交付照片，请调整范围。"
        elif not valid:
            message=f"单册最多 {proofbook.MAX_PHOTOS} 张，请缩小范围后分册。"
        else:
            message=f"按当前图库顺序编号    001 – {count:03d}    ·    共 {count} 张"
        self.note.setText(message)
        self.ok.setEnabled(valid and bool(self.title.text().strip()))

    def selected(self):
        return self.paths[self.group.currentData()]

    def settings(self):
        return proofbook.Options(self.title.text(),self.edge.currentData(),self.watermark.text()).checked()


class ProofTask(Panel):
    """Keep the modal open until the worker has released temporary files."""
    progress=Signal(int)

    def __init__(self,owner,title,total,fn):
        super().__init__(owner,title,width=456)
        self.fn=fn
        self.total=total
        self.stop=Event()
        self.result_data=None
        self.failure=None
        self.status=label("正在准备…","count")
        self.body.addWidget(self.status)
        self.bar=QProgressBar()
        self.bar.setRange(0,total)
        self.bar.setValue(0)
        self.body.addWidget(self.bar)
        self.dismiss=button("取消",self.reject)
        row=QHBoxLayout()
        row.addStretch()
        row.addWidget(self.dismiss)
        self.body.addLayout(row)
        self.progress.connect(self.display,Qt.ConnectionType.QueuedConnection)
        self.job=None
        self.busy=True

    def start(self):
        from .ui import Job
        fn=self.fn
        signal=self.progress
        cancel=self.stop
        self.job=Job("proof",lambda:fn(cancel.is_set,signal.emit))
        self.job.signals.result.connect(self.done_work)
        self.owner.pool.start(self.job)

    @Slot(int)
    def display(self,n):
        if self.stop.is_set():
            return
        if self.total:
            self.bar.setValue(n)
        self.status.setText(f"已完成 {n} / {self.total} 张" if self.total else f"已核对 {n} 条选择")

    @Slot(object,object,object)
    def done_work(self,key,value,error):
        self.busy=False
        self.job=None
        if error:
            self.failure=error[0] if error[0]!="cancelled" else None
            super().reject()
            return
        self.result_data=value
        super().accept()

    def reject(self):
        if self.busy:
            self.stop.set()
            self.dismiss.setEnabled(False)
            self.status.setText("正在取消…")
        else:
            super().reject()

    def closeEvent(self,event):
        if self.busy:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)

    def run(self):
        QTimer.singleShot(0,self.start)
        try:
            self.exec()
            if self.failure:
                self.owner.error(self.failure)
            return self.result_data
        finally:
            self.deleteLater()


class ReplyPanel(Panel):
    """A local, explicit review. Notes append and excluded photos start unchecked."""
    def __init__(self,owner,report):
        super().__init__(owner,"核对客户选择",f"{report.title}    /    {report.id[:8]}    ·    共 {report.count} 张，客户选择 {len(report.rows)} 张",740)
        self.report=report
        self.resize(min(966,max(760,owner.width()-64)),min(670,dialog_height(owner),max(520,owner.height()-82)))
        self.table=QTableWidget(len(report.rows),5)
        self.table.setAccessibleName("选片核对结果")
        self.table.setHorizontalHeaderLabels(["选中","编号","项目照片","核对结果","客户备注"])
        self.table.verticalHeader().hide()
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        for i,n in enumerate((55,56,158,185)):
            self.table.setColumnWidth(i,n)
        self.table.horizontalHeader().setSectionResizeMode(4,QHeaderView.ResizeMode.Stretch)
        self.body.addWidget(self.table,1)
        self.total=0
        self.rejected=set()
        for i,row in enumerate(report.rows):
            check=QTableWidgetItem()
            flags=Qt.ItemFlag.ItemIsSelectable
            reason=[]
            if not row.error:
                self.total+=1
                info=owner.records[row.path]
                if info["flag"]=="reject":
                    reason.append("已排除")
                    self.rejected.add(row.number)
                if row.modified:
                    reason.append("编辑已变化")
                if row.moved:
                    reason.append("同图新路径")
                flags|=Qt.ItemFlag.ItemIsUserCheckable|Qt.ItemFlag.ItemIsEnabled
                check.setCheckState(Qt.CheckState.Unchecked if row.number in self.rejected else Qt.CheckState.Checked)
            check.setFlags(flags)
            self.table.setItem(i,0,check)
            state=row.error or " · ".join(reason) or "原片一致"
            for j,text in enumerate((f"{row.number:03d}",Path(row.path).name if row.path else "—",state,
                                     row.note or "—"),1):
                cell=QTableWidgetItem(text)
                cell.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsSelectable)
                cell.setToolTip(row.path if j==2 else text)
                if j==3:
                    cell.setForeground(QColor("#F0B4A9" if row.error else "#F1D099" if reason else "#97CFBF"))
                self.table.setItem(i,j,cell)
        self.long_note=label("","count")
        self.long_note.setWordWrap(True)
        self.long_note.setMinimumHeight(36)
        self.long_note.setMaximumHeight(76)
        self.long_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(self.long_note)
        self.table.currentCellChanged.connect(self.inspect)
        self.table.setCurrentCell(0,2)
        self.body.addWidget(hline())
        row=QHBoxLayout()
        self.flag=QCheckBox("同时标记为留用")
        self.notes=QCheckBox("追加客户备注")
        have_notes=any(r.note and not r.error for r in report.rows)
        self.notes.setChecked(have_notes)
        self.notes.setEnabled(have_notes)
        row.addWidget(self.flag)
        row.addWidget(self.notes)
        row.addStretch()
        self.body.addLayout(row)
        self.summary=label("","accent")
        self.summary.setWordWrap(True)
        self.body.addWidget(self.summary)
        self.body.addWidget(label("未勾选照片保留原状。已排除项默认不勾选，启用留用后将改变勾选项的原旗标。","hint"))
        self.footer("在图库中选中",self.confirm)
        self.table.itemChanged.connect(self.refresh)
        self.flag.toggled.connect(self.refresh)
        self.refresh()

    def inspect(self,i,*_):
        if 0<=i<len(self.report.rows):
            row=self.report.rows[i]
            self.long_note.setText(f"{row.number:03d}    "+(row.note or "此张没有附加备注"))

    def chosen(self):
        return {r.number for i,r in enumerate(self.report.rows)
                if not r.error and self.table.item(i,0).checkState()==Qt.CheckState.Checked}

    def refresh(self,*_):
        selected=self.chosen()
        msg=f"可核对 {self.total} 张    ·    未匹配 {len(self.report.rows)-self.total} 张"
        if self.flag.isChecked() and selected.intersection(self.rejected):
            msg+=f"    ·    {len(selected.intersection(self.rejected))} 张将从排除改为留用"
        self.summary.setText(msg)
        self.ok.setText(f"在图库选中 {len(selected)} 张")
        self.ok.setEnabled(bool(selected))

    def confirm(self):
        try:
            self.items=proofbook.changes(self.report,self.chosen(),self.owner.records,
                         flag=self.flag.isChecked(),notes=self.notes.isChecked())
        except (ValueError,OSError) as exc:
            self.owner.error(str(exc))
            return
        self.accept()


class ClientProofs:
    def client_menu(self):
        if self.locked():
            return
        menu=QMenu(self)
        make=menu.addAction("制作离线选片册…")
        receive=menu.addAction("读取客户选择…")
        make.setEnabled(bool(self.paths))
        receive.setEnabled(bool(self.paths))
        # Close the popup before entering a modal dialog. The window system
        # can then return keyboard focus directly to the gallery.
        chosen=menu.exec(self.proof_button.mapToGlobal(self.proof_button.rect().bottomLeft()))
        menu.deleteLater()
        if chosen is make:
            self.create_proofs()
        elif chosen is receive:
            self.read_picks()

    def create_proofs(self):
        if self.locked() or not self.paths:
            return
        if self.pairs.job is not None:
            self.statusBar().showMessage("请等待同拍核对完成，或先关闭配对。",4500)
            return
        panel=BookPanel(self)
        try:
            if not panel.exec():
                return
            items=self.job_items(panel.selected())
            options=panel.settings()
            if not self._check_export_luts(items):
                return
            path,_=QFileDialog.getSaveFileName(self,"另存离线选片册","Silverlay-Proofs.html","HTML 网页 (*.html)")
            if not path:
                return
            if not path.lower().endswith(".html"):
                path+=".html"
            home=self.work_folder
            def work(cancel,progress):
                return proofbook.publish(path,home,items,options,cancel=cancel,progress=progress)
            result=ProofTask(self,"正在制作离线选片册",len(items),work).run()
            if not result:
                return
            text=(f"已制作 {len(items)} 张校样    ·    {result.size/1024**2:.2f} MiB\n\n"
                  f"{result.path}\n\n客户打开网页选片后，请下载选片结果并手动交回。"
                  "在此工作目录读取回传文件，再核对选区和备注。")
            box=QMessageBox(self)
            box.setWindowTitle("选片册已保存")
            box.setIcon(QMessageBox.Icon.Information)
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(text)
            box.exec()
            box.deleteLater()
        except (OSError,ValueError) as exc:
            self.error(str(exc))
        finally:
            panel.deleteLater()

    def read_picks(self):
        if self.locked() or not self.paths:
            return
        if self.pairs.job is not None:
            self.statusBar().showMessage("请等待同拍核对完成，或先关闭配对。",4500)
            return
        path,_=QFileDialog.getOpenFileName(self,"选择客户回传文件","","客户选择 (*.slpick.json);;JSON (*.json)")
        if not path:
            return
        self._stash()
        records=dict(self.records)
        snaps={p:data["snapshot"] for p,data in self.states.items()}
        home=self.work_folder
        def work(cancel,progress):
            return proofbook.reconcile(path,home,records,snaps,cancel=cancel,progress=progress)
        result=ProofTask(self,"核对原片与客户选择",0,work).run()
        if not result:
            return
        dialog=ReplyPanel(self,result)
        try:
            if dialog.exec():
                self.apply_client_picks(dialog.items)
        finally:
            dialog.deleteLater()

    def apply_client_picks(self,updates):
        # Only the two client-editable fields enter this undo operation.
        fields=("flag","note")
        kept={p:{k:self.records[p][k] for k in fields}
              for p,data in updates.items() if any(data[k]!=self.records[p][k] for k in fields)}
        if kept:
            self._order_actions=(self._order_actions+[(fields,kept)])[-50:]
            self._redo_order_actions=[]
            for path in kept:
                self.records[path]={**self.records[path],**{k:updates[path][k] for k in fields}}
            self._state_changed()
            self.sort_photos()
        selected=set(updates)
        if not selected.issubset(self.shown):
            self.clear_filters()
        if not selected.issubset(self.shown) and self.pairs.index:
            self.pairs.show_mode("both")
        self.selected=selected
        self.set_workspace(0)
        # A popup -> file picker -> modal review can leave no active window
        # on some desktop backends. Return keyboard shortcuts to the gallery.
        if self.isVisible():
            self.activateWindow()
            self.gallery.setFocus(Qt.FocusReason.OtherFocusReason)
        paths=self.selected_paths()
        if paths:
            self.gallery.scrollToItem(self.gallery.item(self.view_index[paths[0]]))
        msg=f"已选中客户照片 {len(paths)} 张"
        if kept:
            msg+="    ·    在图库按 Ctrl+Z 撤销本次标记与备注"
        self.statusBar().showMessage(msg,9000)
