"""Render our vector mark to multi-scale Windows resources with Qt."""
from pathlib import Path
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from PySide6.QtCore import QByteArray,Qt,QRectF,QBuffer,QIODevice
from PySide6.QtGui import QGuiApplication,QImage,QPainter,QColor
from PySide6.QtSvg import QSvgRenderer
from PIL import Image
from io import BytesIO
from struct import pack
folder=Path(__file__).resolve().parents[1]/"qingying"/"assets"


def tile(px, *,plate=True):
    source=(folder/"silverlay.svg").read_bytes()
    img=QImage(px*4,px*4,QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter=QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(px/16,px/16)
    if plate:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1a1e2c"))
        painter.drawRoundedRect(QRectF(.5,.5,63,63),14,14)
    margin=6 if plate and px>=32 else 4 if plate else 0
    renderer=QSvgRenderer(QByteArray(source))
    if not renderer.isValid():
        raise ValueError("SVG parse error")
    renderer.render(painter,QRectF(margin,margin,64-margin*2,64-margin*2))
    painter.end()
    return img.scaled(px,px,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)


def write_icon(target):
    sizes=[16,20,24,32,40,48,64,96,128,256]
    chunks=[]
    directory=pack("<HHH",0,1,len(sizes))
    offset=6+16*len(sizes)
    for n in sizes:
        buf=QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        if not tile(n).save(buf,"PNG"):
            raise RuntimeError("PNG encoder missing")
        data=bytes(buf.data())
        directory+=pack("<BBBBHHII",n%256,n%256,0,0,1,32,len(data),offset)
        chunks.append(data)
        offset+=len(data)
    target.write_bytes(directory+b"".join(chunks))
    with Image.open(target) as opened:
        assert opened.format=="ICO" and sorted(opened.ico.sizes())==[(n,n) for n in sizes]


if __name__=="__main__":
    app=QGuiApplication([])
    write_icon(folder/"silverlay.ico")
    print(folder/"silverlay.ico")
