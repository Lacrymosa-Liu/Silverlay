"""Read-only inspection of a delivery selection, without another full decode."""
from __future__ import annotations
from functools import partial
from pathlib import Path

from PySide6.QtCore import QEvent,Qt,Slot
from PySide6.QtWidgets import QSizePolicy,QWidget,QHBoxLayout,QVBoxLayout

from .framing import final_size
from .shell import label,button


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
        layout.addWidget(self.status)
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
        for widget in (self.name,self.size_label,self.output,self.status):
            widget.clear()
            widget.setToolTip("")

    def describe(self,item,settings):
        name=(f"照片 {item.number:03d}" if self.dialog.anonymous.isChecked()
              else "原片    "+Path(item.path).name)
        self.name.setText(self.name.fontMetrics().elidedText(name,Qt.TextElideMode.ElideMiddle,246))
        self.name.setToolTip(name)
        self._limit=settings.max_edge
        self._show_size()
        self.output.setText(output_spec(settings))
        self.status.setText("另附可编辑配方" if settings.sidecar else "仅导出照片")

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
