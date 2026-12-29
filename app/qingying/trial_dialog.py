"""Contact sheet for trying one style on several photographs."""
from __future__ import annotations
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt,QTimer,Slot
from PySide6.QtGui import QKeySequence,QShortcut
from PySide6.QtWidgets import (QCheckBox,QDialog,QHBoxLayout,QPushButton,QSizePolicy,
                              QSpinBox,QVBoxLayout,QWidget)
from . import analysis,beauty,commercial,treatments,trial
from .dialogs import choice,dialog_height
from .mix_ui import rationale
from .shell import label,button,hline,SourceCaption
from .split_preview import SplitPreview
from .trial_shape import Proportions


def detail(report,warning):
    m=report["measurements"]
    chosen=report.get("direction",{}).get("look")
    name=beauty.LOOKS[chosen].name if chosen in beauty.LOOKS else m["scene"]
    notes=rationale(report)
    if not report["shape"] and chosen:
        notes.insert(0,"保留应用前的比例")
    if warning and warning not in notes:
        notes.append(warning)
    if not notes:
        notes=[f"曝光 {report['patch'].get('exposure',0):+.2f} EV" if "exposure" in report["patch"] else "按本张实测光色调整"]
    if chosen:
        name+="    ·    "+treatments.get(report["subject"]).name
    return name,notes


class Card(QWidget):
    def __init__(self,dialog):
        super().__init__()
        self.sheet=dialog
        self.item=None
        self.proof=None
        self.previous=None
        self.lane=None
        self.setMinimumWidth(262)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Expanding)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(4 if dialog.compact else 8)
        header=QHBoxLayout()
        self.keep=QCheckBox()
        self.keep.setAccessibleName("纳入本次处理")
        self.keep.setToolTip("取消勾选只跳过本次批量处理，图库标记与选区保持不变。")
        self.keep.clicked.connect(self.set_included)
        self.name=SourceCaption()
        self.name.setMinimumWidth(0)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        header.addWidget(self.keep)
        header.addWidget(self.name,1)
        self.view=choice([(None,"整张")])
        self.view.setAccessibleName("查看人物或整张照片")
        self.view.setFixedWidth(103)
        self.view.currentIndexChanged.connect(self.show_photo)
        self.view.activated.connect(self.choose_view)
        header.addWidget(self.view)
        layout.addLayout(header)
        self.canvas=SplitPreview()
        if dialog.compact:
            self.canvas.setMinimumHeight(110)
        self.canvas.setAccessibleName("批量试修前后对照")
        layout.addWidget(self.canvas,1)
        self.look=label("","cardTitle")
        self.note=label("","count")
        self.note.setFixedHeight(36)
        self.note.setWordWrap(True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop)
        for text in (self.look,self.note):
            text.setMinimumWidth(0)
            text.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
            layout.addWidget(text)
        self.person=choice([("stored","沿用各人设置"),*treatments.CHOICES])
        self.person.setAccessibleName("画面中当前人物的处理方式")
        self.person.setToolTip("仅为当前查看的人物指定修饰方案。合影可在照片上方切换人物。")
        self.person.currentIndexChanged.connect(self.set_options)
        self.person.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.protect=QCheckBox("保留比例")
        self.protect.setToolTip("仅让当前人物沿用试修前的比例。已有的手动塑形保留。")
        self.protect.clicked.connect(self.set_options)
        row=QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(self.person,1)
        row.addWidget(self.protect)
        self.locked=label("已保留比例","accent")
        self.locked.setToolTip("人物定位受限，沿用试修前的比例。可在精修工作区单独检查下颌。")
        self.locked.hide()
        row.addWidget(self.locked)
        self.shape=Proportions(self.sheet.plan.automatic)
        self.shape.edited.connect(self.change_shape)
        self.shape.reset.connect(self.reset_shape)
        layout.addWidget(self.shape)
        dialog.editor.thumbs.changed.connect(self.waiting_frame)

    def present(self,item):
        if self.item is not None:
            value=self.proof or self.previous
            key=self.key() if value else None
            if value:
                self.sheet.views[self.item.path]=(key if self.view.currentData() is not None else "",
                                                  self.canvas.fraction)
        self.item=item
        self.proof=self.previous=None
        self.lane=trial.PreviewLane() if item is not None else None
        if item is None:
            self.hide()
            self.canvas.set_pair(None)
            return
        self.show()
        self.resume_view,self.canvas.fraction=self.sheet.views.get(item.path,(None,.5))
        self.keep.setChecked(item.path not in self.sheet.plan.excluded)
        self.name.setText(f"{item.number:02}    "+Path(item.path).name)
        self.name.setToolTip(item.path)
        self.keep.setAccessibleName(f"处理第 {item.number} 张照片")
        self.person.blockSignals(True)
        self.person.setCurrentIndex(self.person.findData(self.sheet.plan.automatic.get("subject","stored")))
        self.person.blockSignals(False)
        self.protect.setChecked(False)
        self.view.blockSignals(True)
        self.view.clear()
        self.view.addItem("整张",None)
        self.view.blockSignals(False)
        options=self.sheet.plan.automatic
        enabled=options.get("include_face",True) and options["intent"]!="balance"
        self.person.setVisible(enabled and options["intent"] in commercial.INTENTS)
        self.protect.setVisible(self.shape.active)
        self.reset()
        if item.path in self.sheet.plan.errors and self.keep.isChecked():
            self.error(self.sheet.plan.errors[item.path])

    def set_included(self,enabled):
        self.sheet.plan.include(self.item,enabled)
        if enabled and self.item.path in self.sheet.plan.errors:
            self.sheet.plan.errors.pop(self.item.path,None)
            self.reset()
        self.show_photo()
        self.sheet.schedule()

    def set_options(self,*_):
        key=self.key()
        if not key:
            return
        change=self.sheet.plan.choice(self.item).set(key,self.person.currentData(),self.protect.isChecked())
        self.revise(change)

    def change_shape(self):
        key=self.key()
        if not key or not self.shape.active:
            return
        choice=self.sheet.plan.choice(self.item)
        form,amount=self.shape.value()
        auto=self.sheet.plan.automatic
        if (form,amount)==(auto.get("face_preset","follow"),auto["shape"]):
            change=choice.clear_sculpt(key)
        else:
            change=choice.sculpt(key,form,amount)
        self.revise(change)

    def reset_shape(self):
        key=self.key()
        if key:
            self.revise(self.sheet.plan.choice(self.item).clear_sculpt(key))

    def revise(self,change):
        if change==self.sheet.plan.choice(self.item):
            return
        self.sheet.plan.configure(self.item,change)
        # Keep the previous frame visible while dragging or typing. Its digest
        # has already been invalidated; it can never enter the confirmed batch.
        self.previous=self.proof or self.previous
        self.proof=None
        self.look.setText("正在更新试修…")
        self.note.setText("暂时显示上一次结果")
        self.note.setToolTip("")
        self.enabled()
        self.sheet.schedule()

    def reset(self):
        self.proof=self.previous=None
        self.canvas.set_pair(None)
        self.view.setEnabled(False)
        self.look.setText("")
        self.note.setText("")
        self.note.setToolTip("")
        self.pending("等待试修…")
        self.enabled()

    def key(self):
        value=self.proof or self.previous
        if not value or not value.identities:
            return None
        i=self.view.currentData()
        if i is None and len(value.identities)>1:
            return None
        return value.identities[i or 0]

    def enabled(self):
        key=self.key()
        allowed=bool(self.keep.isChecked() and key)
        self.person.setEnabled(allowed)
        value=self.proof or self.previous
        report=value.reports[self.view.currentData() or 0] if key else None
        can_shape=bool(report and report.get("measurements",{}).get("shape_ok"))
        self.protect.setEnabled(allowed and can_shape)
        self.view.setVisible(self.keep.isChecked())
        self.view.setEnabled(bool(self.keep.isChecked() and self.proof and self.proof.regions and self.view.count()>1))
        auto=self.sheet.plan.automatic
        form,amount=auto.get("face_preset","follow"),auto.get("shape",0)
        protect=False
        if key:
            default="stored" if self.view.currentData() else self.sheet.plan.automatic.get("subject","stored")
            subject,protect=self.sheet.plan.choice(self.item).for_face(key,default)
            self.person.blockSignals(True)
            self.person.setCurrentIndex(self.person.findData(subject))
            self.person.blockSignals(False)
            self.protect.setChecked(protect)
            if self.shape.active:
                form,amount=self.sheet.plan.choice(self.item).proportions_for(key,auto)
        elif self.proof:
            self.protect.setChecked(False)
            self.person.blockSignals(True)
            self.person.setCurrentIndex(0)
            self.person.blockSignals(False)
        self.shape.show_value(form,amount,report=report,enabled=allowed,protect=protect)
        locked=self.shape.active and bool(report) and not can_shape
        self.protect.setVisible(self.shape.active and not locked)
        self.locked.setVisible(locked)

    def pending(self,message):
        self.canvas.setToolTip(message if self.keep.isChecked() else "跳过本张")
        if self.item and self.keep.isChecked() and not (self.previous or self.proof):
            self.waiting_frame(self.item.path)
        self.canvas.update()

    def waiting_frame(self,path):
        # Keep a waiting photograph identifiable. Gallery thumbnails never
        # become proof images and cannot make an item eligible for approval.
        if (self.sheet.closed or not self.item or path!=self.item.path or self.previous
                or self.proof or not self.keep.isChecked() or self.sheet.reference_error
                or path in self.sheet.plan.errors):
            return
        pix=self.sheet.editor.thumbs.get(path)
        if pix is not None:
            self.canvas.set_pair(pix.toImage())
            self.look.setText(self.canvas.toolTip())
            self.note.setText("图库缩略图 · 试修完成后可对照")

    def choose_view(self,*_):
        if self.view.currentData() is not None:
            self.sheet.review_all.setChecked(False)

    def error(self,message):
        self.proof=self.previous=None
        self.canvas.set_pair(None)
        self.enabled()
        self.pending("未能试修")
        self.look.setText("取消勾选可跳过此张")
        self.note.setText(message[:38])
        self.note.setToolTip(message)

    def display(self,value):
        self.proof=value
        self.previous=None
        old=self.view.currentData()
        was_full=self.view.count()>1 and old is None
        self.view.blockSignals(True)
        self.view.clear()
        for i,box in enumerate(value.regions):
            if box:
                name="主角" if not i else f"人物 {i+1}"
                if len(value.regions)>1:
                    name+=f" / {len(value.regions)}" if i else f" 1 / {len(value.regions)}"
                self.view.addItem(name,i)
        self.view.addItem("整张",None)
        if self.resume_view is not None:
            was_full=self.resume_view==""
            old=value.identities.index(self.resume_view) if self.resume_view in value.identities else None
            self.resume_view=None
        self.view.setCurrentIndex(max(0,self.view.findData(old)) if old is not None or was_full else 0)
        self.view.blockSignals(False)
        self.show_photo()

    def show_photo(self,*_):
        self.enabled()
        if not self.keep.isChecked():
            self.look.setText("本次跳过")
            self.note.setText("此照片的配方和图库标记保持不变")
            self.canvas.set_pair(self.proof.before if self.proof else None)
            self.pending("跳过本张")
            return
        if not self.proof:
            if self.item.path not in self.sheet.plan.errors:
                self.reset()
            return
        i=self.view.currentData()
        row=self.proof.reports[i or 0]
        title,notes=detail(row,self.proof.warnings if not i else "")
        if i is None and len(self.proof.reports)>1:
            title=f"合影    ·    {len(self.proof.reports)} 人"
            notes=["在照片上方选择人物","可分别调整方案与比例"]
        self.look.setText(title)
        self.look.setToolTip(title)
        self.note.setToolTip("\n".join(notes))
        self.note.setText(notes[0]+"\n"+(notes[1] if len(notes)>1 else ""))
        before,after=self.proof.before,self.proof.after
        if i is not None and not self.sheet.review_all.isChecked():
            from .direction_ui import _cropped
            left,top,right,bottom=self.proof.regions[i]
            region={"bbox":(left,top,right-left,bottom-top)}
            before,after=_cropped(before,region),_cropped(after,region)
        self.canvas.set_pair(before,after)
        self.canvas.show_before(self.sheet.held)
        self.canvas.setToolTip("左侧是打开试修前的调整，右侧是拟应用的效果。可拖动分界线。")


class TrialDialog(QDialog):
    """Resolve three real renders sequentially, with no changes to the project."""
    def __init__(self,panel,items,options,master=None):
        super().__init__(panel)
        self.editor=panel.owner
        self.profile=self.editor.display_profile
        self.options=dict(options)
        self.master=master
        self.plan=trial.Plan(items,options["automatic"])
        self.views={}
        self.held=False
        self.closed=False
        self.job=None
        self.cancel=Event()
        self.reference_error=""
        self.finished.connect(self.stop)
        self.setWindowTitle("Silverlay  ·  批量试修")
        screen=self.editor.screen().availableGeometry()
        available=dialog_height(self.editor)
        self.compact=available<560
        self.columns=min(3 if screen.width()>=914 else 2,len(items))
        self.resize(min(max(self.columns*384+56,850),screen.width()-30),min(742,available))
        self.setMinimumSize(754 if self.columns<3 else 878,396 if self.compact else 496)
        layout=QVBoxLayout(self)
        edge=8 if self.compact else 14
        layout.setContentsMargins(18,edge,18,edge)
        layout.setSpacing(6 if self.compact else 11)
        header=QHBoxLayout()
        header.setSpacing(10)
        layout.addLayout(header)
        header.addWidget(label("批量试修","largeTitle"))
        a=self.plan.automatic
        look=a["look"]
        title=analysis.INTENTS[a["intent"]]
        if a["include_face"] and a["intent"] in commercial.INTENTS:
            title+="    /    "+(beauty.LOOKS[look].name if look in beauty.LOOKS else "逐人推荐")
        header.addWidget(label(title+f"    ·    力度 {a['strength']:g}","count"))
        if master:
            tag=label("跟随主图光色","accent")
            tag.setToolTip(Path(master.path).name)
            header.addWidget(tag)
        header.addStretch()
        self.review_all=QCheckBox("整张联看")
        self.review_all.setToolTip("一起查看整张构图，取消后回到各自选择的人物。人物设置仍按照片上方的选择生效。")
        self.review_all.toggled.connect(self.show_frames)
        header.addWidget(self.review_all)
        self.split=QCheckBox("分屏")
        self.split.setChecked(True)
        self.split.toggled.connect(self.toggle)
        header.addWidget(self.split)
        self.hold=button("按住看应用前",None,"compare","normal")
        self.hold.pressed.connect(lambda:self.original(True))
        self.hold.released.connect(lambda:self.original(False))
        header.addWidget(self.hold)
        layout.addWidget(hline())
        grid=QHBoxLayout()
        layout.addLayout(grid,1)
        grid.setSpacing(16)
        self.cards=[Card(self) for _ in range(self.columns)]
        for c in self.cards:
            grid.addWidget(c,1)
        layout.addWidget(hline())
        pager=QHBoxLayout()
        layout.addLayout(pager)
        self.back=button("上一页",lambda:self.step(-1))
        self.page=QSpinBox()
        self.page.setAccessibleName("试修页码")
        self.page.setKeyboardTracking(False)
        self.page.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.page.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page.setRange(1,(len(items)+self.columns-1)//self.columns)
        self.page.setSuffix(f" / {self.page.maximum()}")
        self.next=button("下一页",lambda:self.step(1))
        for w in (self.back,self.page,self.next):
            w.setVisible(self.page.maximum()>1)
            pager.addWidget(w)
        self.summary=label("","accent")
        self.summary.setMinimumWidth(0)
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        pager.addWidget(self.summary,1)
        self.revisit=button("前往检查",lambda:self.page.setValue(self.issue_page),style="normal")
        pager.addWidget(self.revisit)
        self.reviewed_only=QCheckBox("仅处理已试修")
        self.reviewed_only.setToolTip("只处理试修完成且已勾选的照片。其余照片的编辑和图库选区保持不变。")
        self.reviewed_only.setVisible(self.page.maximum()>1)
        self.reviewed_only.toggled.connect(self.refresh)
        pager.addWidget(self.reviewed_only)
        self.exit=button("返回设置",self.reject,tip="放弃本次试修中的逐张改动，返回整组设置")
        self.apply=button("处理",self.accept,style="primary")
        pager.addWidget(self.exit)
        pager.addWidget(self.apply)
        self.page.valueChanged.connect(self.load_page)
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)
        for key,delta in (("PgUp",-1),("PgDown",1)):
            QShortcut(QKeySequence(key),self,activated=lambda delta=delta:self.step(delta))
        self.load_page()

    def stop(self,*_):
        self.closed=True
        self.cancel.set()
        for c in self.cards:
            c.lane=c.previous=c.proof=None
            c.canvas.set_pair(None)

    def toggle(self,on):
        for c in self.cards:
            c.canvas.set_split(on)
        self.refresh()

    def show_frames(self,*_):
        for card in self.cards:
            if card.item and card.proof:
                card.show_photo()

    def original(self,on):
        self.held=on
        for c in self.cards:
            c.canvas.show_before(on)

    def step(self,delta):
        self.page.setValue(self.page.value()+delta)

    def load_page(self,*_):
        page=self.page.value()
        self.back.setEnabled(page>1)
        self.next.setEnabled(page<self.page.maximum())
        start=(page-1)*self.columns
        for j,card in enumerate(self.cards,start):
            card.present(self.plan.items[j] if j<len(self.plan.items) else None)
        self.schedule()

    def needs(self):
        for c in self.cards:
            if c.item and c.keep.isChecked() and not c.proof and c.item.path not in self.plan.errors:
                yield c

    def schedule(self):
        # A previous page can finish late. Its pictures may never enter this page.
        if self.closed:
            return
        if self.job and self.job.kind is not None:
            path,change=self.job.kind
            if not any(c.item.path==path and self.plan.choice(c.item)==change for c in self.needs()):
                self.cancel.set()
        self.refresh()
        QTimer.singleShot(0,self.render_next)

    def refresh(self,*_):
        total=len(self.plan.items)-len(self.plan.excluded)
        count=len(self.plan.approved())
        selected=count if self.reviewed_only.isChecked() else total
        self.apply.setText(f"处理 {selected} 张")
        self.apply.setAccessibleName(self.apply.text())
        unchecked=self.plan.unready()
        self.apply.setEnabled(selected>0 and not self.reference_error and not unchecked and
                              (not self.master or "reference" in self.options) and not any(self.needs()))
        self.issue_page=0
        if self.reference_error:
            message="主图无法读取，返回检查"
        elif self.master and "reference" not in self.options:
            message="正在测量主图光色…"
        elif not total:
            message="至少保留一张"
        elif unchecked:
            n=next(i for i,row in enumerate(self.plan.items) if row.path in unchecked)
            self.issue_page=n//self.columns+1
            message=f"请检查第 {self.issue_page} 页的试修"
        elif any(self.needs()):
            message=f"正在试修    ·    已完成 {count} / {total} 张"
        else:
            message=f"已试 {count} / {total} 张"
            if count<total:
                message+=(f"    ·    跳过未试修的 {total-count} 张" if self.reviewed_only.isChecked()
                          else "    ·    其余按整组设置处理")
            else:
                message+="    ·    左为应用前，右为试修" if self.split.isChecked() else "    ·    当前为试修效果"
        self.summary.setText(message)
        self.summary.setToolTip(self.reference_error or message)
        self.revisit.setVisible(bool(self.issue_page and self.issue_page!=self.page.value()))

    def render_next(self):
        if self.closed or self.job or self.reference_error:
            return
        from .ui import Job
        self.cancel=Event()
        stop=self.cancel.is_set
        if self.master and "reference" not in self.options:
            from .series_match import reference_for
            master=self.master
            key=None
            def work():
                return reference_for(master,cancel=stop)
        else:
            card=next(self.needs(),None)
            if card is None:
                self.refresh()
                return
            item=self.plan.target(card.item)
            change=self.plan.choice(item)
            options,profile,lane=self.options.copy(),self.profile,card.lane
            key=item.path,change
            card.pending("正在试修…")
            def work():
                return trial.proof(item,change,options,profile,stop,lane=lane)
        job=self.job=Job(key,work)
        job.signals.result.connect(self.ready)
        self.editor.thumbnail_pool.start(job)

    @Slot(object,object,object)
    def ready(self,key,value,error):
        self.job=None
        if self.closed:
            return
        if not self.cancel.is_set():
            if key is None:
                if error:
                    self.reference_error=error[0]
                    for card in self.cards:
                        card.error(error[0])
                else:
                    self.options["reference"]=value
            else:
                path,change=key
                for card in self.needs():
                    if card.item.path!=path or change!=self.plan.choice(card.item):
                        continue
                    if error:
                        self.plan.fail(card.item,error[0])
                        card.error(error[0])
                    elif self.plan.review(card.item,value.approval):
                        card.display(value)
                    else:
                        card.error(self.plan.errors[card.item.path])
                    break
        self.refresh()
        self.render_next()

    def accept(self):
        if not self.apply.isEnabled():
            return
        self.result_items=self.plan.selection()
        approved=self.plan.approved()
        if self.reviewed_only.isChecked():
            self.result_items=[item for item in self.result_items if item.path in approved]
        self.result_options={**self.options,"approved":approved}
        super().accept()
