"""Read-only inspection of a delivery selection, without another full decode."""
from __future__ import annotations
from functools import partial
import os
from pathlib import Path

from PySide6.QtCore import QEvent,Qt,QTimer,Slot
from PySide6.QtWidgets import QSizePolicy,QWidget,QHBoxLayout,QVBoxLayout

from .framing import final_size
from .shell import label,button


def _same_stems(paths):
    from .engine import RAW_EXTENSIONS
    from .pairing import candidates
    if len(paths)>128 and not any(os.path.splitext(p)[1].lower() in RAW_EXTENSIONS for p in paths):
        return False
    return len(paths)>1 and bool(candidates(paths))


def _name_counts(paths,records,settings,ticket):
    """Check the selected templates only. Disk conflicts belong to the exporter."""
    from .batch import Item
    if len(paths)<2 or settings.template=="{num}":
        yield 0
        return
    seen={}
    duplicates=0
    for index,path in enumerate(paths):
        if index and index%128==0:
            yield None  # Let the dialog handle input between groups.
        number=ticket.number_for(path) if ticket else index+1
        item=Item(path,"",{}, {},rating=records[path]["rating"],number=number)
        try:
            name=os.path.normcase(settings.filename(item))
        except ValueError:
            continue  # An invalid individual template is explained on its own frame.
        count=seen.get(name,0)
        seen[name]=count+1
        if count:
            duplicates+=2 if count==1 else 1
    yield duplicates


def output_spec(settings):
    kind={".jpg":"JPEG",".jpeg":"JPEG",".png":"PNG",".tif":"TIFF",".tiff":"TIFF"}[settings.ext]
    depth=settings.depth or (16 if kind=="TIFF" else 8)
    profile={"srgb":"sRGB","displayp3":"Display P3","adobergb":"Adobe RGB (1998)"}
    return f"{kind}   ·   {depth} bit   ·   {profile[settings.profile]}"


def _header_size(path):
    """Read only the upright size of a selected file outside the GUI thread."""
    from . import engine
    source=Path(path)
    suffix=source.suffix.lower()
    if suffix in engine.RAW_EXTENSIONS:
        import rawpy
        with engine._open_raw(source,rawpy) as raw:
            sizes=engine._raw_sizes(raw)
            w,h=sizes.iwidth or sizes.width,sizes.iheight or sizes.height
            return (h,w) if getattr(sizes,"flip",0) in (5,6) else (w,h)
    if suffix in engine.TIFF_EXTENSIONS:
        import tifffile
        with tifffile.TiffFile(source) as tif:
            page=tif.pages[0]
            w,h=page.imagewidth,page.imagelength
            orientation=page.tags.valueof(274,1)
    else:
        from PIL import Image
        with Image.open(source) as image:
            w,h=image.size
            # PNG getexif() can read the full bitmap. Inspect header tags only.
            orientation=1
            if image.format!="PNG" or "exif" in image.info:
                orientation=image.getexif().get(274,1)
    return (h,w) if orientation in (5,6,7,8) else (w,h)


class DeliveryPreview(QWidget):
    """Show the selected frame and settings, not a simulated output profile."""
    def __init__(self,dialog):
        super().__init__()
        self.dialog=dialog
        self.owner=dialog.owner
        self.setFixedWidth(268)
        self.setObjectName("deliveryPreview")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.path=None
        self.index=0
        self.selection=None
        self._sizes={}
        self._reading=None
        self._pair_job=None
        self._pairs={}
        self._name_key=None
        self._names=None
        self._name_timer=QTimer(self)
        self._name_timer.setSingleShot(True)
        self._name_timer.timeout.connect(self._continue_names)
        compact=dialog.settings_scroll is not None
        layout=QVBoxLayout(self)
        layout.setContentsMargins(10,10,10,12)
        layout.setSpacing(6 if compact else 8)
        head=QHBoxLayout()
        self.previous=button("上一张",lambda:self.step(-1))
        self.next=button("下一张",lambda:self.step(1))
        self.position=label("","count")
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        head.addWidget(self.previous)
        head.addWidget(self.position,1)
        head.addWidget(self.next)
        layout.addLayout(head)
        self.photo=label("","deliveryPhoto")
        self.photo.setFixedWidth(248)
        if compact:
            self.photo.setMinimumHeight(60)
            self.photo.setMaximumHeight(228)
            self.photo.setSizePolicy(QSizePolicy.Policy.Fixed,QSizePolicy.Policy.Ignored)
            self.photo.installEventFilter(self)
        else:
            self.photo.setFixedHeight(228)
        self.photo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo.setAccessibleName("当前导出范围的构图预览")
        self.photo.setToolTip("使用图库中的编辑预览。输出的色彩配置和位深以导出设置为准。")
        layout.addWidget(self.photo,1)
        self.name=label("","cardTitle")
        self.name.setFixedWidth(248)
        layout.addWidget(self.name)
        self.size_label=label("","count")
        self.output=label("","count")
        layout.addWidget(self.size_label)
        layout.addWidget(self.output)
        self.status=label("","accent")
        self.status.setWordWrap(True)
        actions=QHBoxLayout()
        actions.addWidget(self.status,1)
        self.number_files=button("加序号",self._prefix_number,style="normal",tip="在文件名前插入序号，避免本批重名")
        self.number_files.setAutoDefault(False)
        self.number_files.hide()
        actions.addWidget(self.number_files)
        layout.addLayout(actions)
        # Neither changing scope nor finishing a background name check
        # should move the confirmation button under the pointer.
        for control in (self.previous,self.next,self.number_files):
            policy=control.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            control.setSizePolicy(policy)
        if not compact:
            layout.addStretch()
        self.owner.thumbs.changed.connect(self.refresh)

    def eventFilter(self,watched,event):
        if watched is self.photo and event.type()==QEvent.Type.Resize:
            self.refresh(self.path)
        return super().eventFilter(watched,event)

    def step(self,amount):
        self.index+=amount
        self.dialog.update_example()

    def select(self,paths,scope):
        if self.selection!=scope:
            self.selection=scope
            self.index=0
        self.index=max(0,min(len(paths)-1,self.index))
        self.previous.setEnabled(self.index>0)
        self.next.setEnabled(self.index+1<len(paths))
        for control in (self.previous,self.next):
            control.setVisible(len(paths)>1)
        self.position.setText(f"{self.index+1} / {len(paths)}" if len(paths)>1 else "构图预览")
        path=paths[self.index] if paths else None
        if path!=self.path:
            self.path=path
            self.refresh(path)
        if not path:
            self.photo.setText("当前范围没有可导出的照片")
            self.clear_details()
        return path

    def refresh(self,path):
        if not path or path!=self.path:
            return
        if (path==self.owner.current_path and not self.owner.canvas.edit_ready
                and (self.owner.active_job or self.owner.needs_render)):
            self.photo.setText("正在更新预览…")
            return
        pix=self.owner.thumbs.get(path)
        if pix is None:
            self.photo.setText("此图无法预览" if path in self.owner.thumbs.errors else "正在读取…")
            if path in self.owner.thumbs.errors and self.size_label.text():
                self.size_label.setText("请核对原片")
            return
        ratio=self.devicePixelRatioF()
        fitted=pix.scaled(round(self.photo.width()*ratio),round(self.photo.height()*ratio),
                          Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
        fitted.setDevicePixelRatio(ratio)
        self.photo.setPixmap(fitted)

    def clear_details(self):
        self._name_timer.stop()
        self._name_key=self._names=None
        self.number_files.hide()
        for widget in (self.name,self.size_label,self.output,self.status):
            widget.clear()
            widget.setToolTip("")

    def describe(self,item,settings):
        name=(f"照片 {item.number:03d}" if self.dialog.anonymous.isChecked()
              else "原片    "+Path(item.path).name)
        self.name.setText(self.name.fontMetrics().elidedText(name,Qt.TextElideMode.ElideMiddle,246))
        self.name.setToolTip(name if self.dialog.anonymous.isChecked() else item.path)
        self._limit=settings.max_edge
        self._show_size()
        self.output.setText(output_spec(settings))
        self.status.setToolTip("")
        self.status.setText("另附可编辑配方" if settings.sidecar else "仅导出照片")

    def check_names(self,paths,settings,ticket):
        key=self.selection,settings.template
        if key!=self._name_key:
            self._name_timer.stop()
            self._name_key=key
            self._names=_name_counts(paths,self.owner.records,settings,ticket)
            self._advance_names()
        self.number_files.setVisible(bool(self._duplicates) and "{num}" not in settings.template
                                     and len(settings.template+"{num}-")<=96)
        role="deliveryWarning" if self._duplicates and settings.collision!="rename" else "accent"
        if self.status.objectName()!=role:
            self.status.setObjectName(role)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)
        if self._duplicates is None:
            self.status.setText("正在核对本批文件名…")
        elif self._duplicates:
            action={"rename":"自动编号","skip":"跳过同名","error":"记录失败"}[settings.collision]
            self.status.setText(f"本批 {self._duplicates} 张重名   ·   {action}")
            self.status.setToolTip("可在文件名前插入序号。目标目录中已有的成片和配方在导出时核对。")
        return self._duplicates

    def same_stems(self,paths):
        key=self.selection
        if key not in self._pairs:
            if len(paths)<=128:
                self._pairs[key]=_same_stems(paths)
            elif self._pair_job is None:
                from .ui import Job
                self._pair_job=Job(key,partial(_same_stems,paths))
                self._pair_job.signals.result.connect(self._pairs_ready)
                self.owner.thumbs.pool.start(self._pair_job)
        return self._pairs.get(key,False)

    @Slot(object,object,object)
    def _pairs_ready(self,key,found,error):
        self._pair_job=None
        self._pairs[key]=bool(found)
        # Re-enter through the current scope. A result from a previous scope
        # must not overwrite its successor or restart an intermediate check.
        if self.path and self.size_label.text() and (key!=self.selection or found):
            self.dialog.update_example()

    def _prefix_number(self):
        self.dialog.template.setCursorPosition(0)
        self.dialog.insert_token("{num}-")  # One native undo restores the previous template.

    def _advance_names(self):
        self._duplicates=next(self._names)
        if self._duplicates is None:
            self._name_timer.start(1)
        else:
            self._names=None

    def _continue_names(self):
        self._advance_names()
        if self._duplicates is not None:
            self.dialog.update_example()

    def _show_size(self):
        path=self.path
        if path in self.owner.thumbs.errors:
            self.size_label.setText("请核对原片")
            return
        limit=self._limit
        if path==self.owner.current_path and self.owner.doc is not None:
            size=self.owner.source_size()
            state=self.owner.portrait
            title="成片"
        else:
            meta=self.owner.info_cache.get(path,{})
            if meta.get("original_width") and meta.get("original_height"):
                size=meta["original_width"],meta["original_height"]
            else:
                if path not in self._sizes and self._reading is None:
                    from .ui import Job
                    self._reading=Job(path,partial(_header_size,path))
                    self._reading.signals.result.connect(self._size_ready)
                    self.owner.thumbs.pool.start(self._reading)
                size=self._sizes.get(path)
            if not size:
                self.size_label.setText(f"长边不超过 {limit} px" if limit else "按编辑后的原尺寸")
                return
            pair=self.owner.states.get(path,{}).get("snapshot")
            state=pair[1] if pair else {}
            title="预计"
        w,h=final_size(*size,state.get("frame"))
        if limit and max(w,h)>limit:
            scale=limit/max(w,h)
            w,h=max(1,round(w*scale)),max(1,round(h*scale))
        self.size_label.setText(f"{title}    {w} × {h} px")

    @Slot(object,object,object)
    def _size_ready(self,path,size,error):
        self._reading=None
        self._sizes[path]=size
        # Paging can overtake an in-flight read. Only the latest selection
        # should start another read, using the latest valid export settings.
        if self.path and self.size_label.text():
            self._show_size()
