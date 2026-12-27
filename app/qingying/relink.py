"""Explicit identification of a lost source with no trusted content digest."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLineEdit, QVBoxLayout

from . import engine
from .canvas import rgb_image
from .dialogs import Panel
from .shell import button, hline, label


def _candidate(owner, doc):
    image=rgb_image(engine.linear_to_srgb(doc.rgb),doc.alpha)
    profile=getattr(owner,"display_profile",None)
    if profile is not None and profile.active:
        from .display_color import preview_image
        image=preview_image(image,profile)
    return QPixmap.fromImage(image)


def _location(owner, path):
    if owner.project_path:
        try:
            return str(Path(path).relative_to(Path(owner.project_path).parent))
        except ValueError:
            pass
    return path


def _cached_reference(thumbs, path):
    # Never request a new decode at the old address. A file found there
    # now could itself be the unrelated candidate. Restrict the lookup to
    # the current lifetime of this path or its last failed invalidation.
    key=thumbs.key(path)
    image=thumbs.cache.get(key)
    if image is None and path in thumbs.errors:
        image=thumbs.cache.get((path,key[1],key[2]-1,False))
    return image


class RelinkPrompt(Panel):
    """Visible paths and candidate pixels, with Cancel as the safe default."""
    def __init__(self, owner, old, new, doc, pending):
        screen=owner.screen().availableGeometry()
        width=min(808,max(612,round(screen.width()*.54)))
        super().__init__(owner,"核对原片",width=width)
        self.setFixedWidth(width)
        self.frame_width=(width-60)//2
        self.frame_height=min(328,max(108,screen.height()-482))
        if screen.height()<650:
            self.body.setSpacing(7)
        self.body.addWidget(label("项目没有保存这张原片的内容指纹。同名文件也可能来自其他订单。","accent"))
        pair=QHBoxLayout()
        pair.setSpacing(16)
        self.body.addLayout(pair)
        self.source=self._column(pair,"原片记录",old,_cached_reference(owner.thumbs,old),"图库缓存 · 仅供参考")
        size=doc.metadata.get("original_width",doc.width),doc.metadata.get("original_height",doc.height)
        self.candidate=self._column(pair,"所选文件",new,_candidate(owner,doc),
                                    f"{size[0]} × {size[1]}    ·    SHA-256  {doc.source_hash[:12]}…")
        if any(_location(owner,p)!=p for p in (old,new)):
            self.body.addWidget(label("相对路径以项目所在目录为准。悬停可查看完整路径。"))
        self.body.addWidget(hline())
        info=owner.records[old]
        flag={"keep":"留用","reject":"排除","none":"无旗标"}[info["flag"]]
        caption=f"将保留原片的标记、备注和编辑历史    ·    {flag}    {info['rating']} 星"
        self.body.addWidget(label(caption,"count"))
        if info["note"]:
            note=label("")
            text="备注    "+" ".join(info["note"].split())
            note.setText(note.fontMetrics().elidedText(text,Qt.TextElideMode.ElideRight,width-50))
            self.body.addWidget(note)
        if pending:
            numbers="、".join(f"{row.item.number:03d}" for row in pending)
            note=label(f"待处理编号 {numbers} 将改用所选文件。确认关联后，请手动重试。","count")
            note.setWordWrap(True)
            self.body.addWidget(note)
        self.checked=QCheckBox("我已核对订单，确认是同一张原片")
        self.checked.setStyleSheet("QCheckBox {background:transparent;}")
        self.body.addWidget(self.checked)
        actions=QHBoxLayout()
        actions.addStretch()
        self.cancel=button("取消",self.reject)
        self.confirm=button("关联这张照片",self.accept,style="primary")
        self.confirm.setAutoDefault(False)
        self.confirm.setEnabled(False)
        self.checked.toggled.connect(self.confirm.setEnabled)
        actions.addWidget(self.cancel)
        actions.addWidget(self.confirm)
        self.body.addLayout(actions)
        self.cancel.setDefault(True)
        self.cancel.setFocus()

    def _column(self, pair, title, path, pixels, caption):
        column=QVBoxLayout()
        column.setSpacing(7)
        pair.addLayout(column,1)
        column.addWidget(label(title,"count"))
        field=QLineEdit(_location(self.owner,path))
        field.setObjectName("field")
        field.setAccessibleName(title)
        field.setToolTip(path)
        field.setReadOnly(True)
        field.setCursorPosition(len(field.text()))
        column.addWidget(field)
        photo=label("")
        photo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        photo.setFixedSize(self.frame_width,self.frame_height)
        photo.setStyleSheet("background:#151619; border-radius:4px;")
        if pixels is not None and not pixels.isNull():
            photo.setPixmap(pixels.scaled(self.frame_width,self.frame_height,Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
        else:
            photo.setText("没有可用的图库缓存")
            caption="请对照订单或原片备份"
        column.addWidget(photo)
        column.addWidget(label(caption))
        return field


def confirm(owner, old, new, doc, pending):
    panel=RelinkPrompt(owner,old,new,doc,pending)
    try:
        return bool(panel.exec() and panel.checked.isChecked())
    finally:
        panel.deleteLater()
