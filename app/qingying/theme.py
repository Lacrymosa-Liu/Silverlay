"""Silverlay visual language: neutral dark workspace (photo colours are judged on
neutral grey), one cool periwinkle accent, heavy serif titles. Qt stylesheet, line
icons and font fallbacks live here so ui.py only builds structure."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPixmap, QRawFont

INK = "#141416"          # window
SURFACE = "#18181B"      # bars
PANEL = "#1B1B1E"        # inspector
CARD = "#222226"         # grouped controls
RAISED = "#2A2A30"       # selected / hover
LINE = "#2A2A30"
LINE_SOFT = "#34343B"
CANVAS = "#111113"
TEXT = "#ECEBE8"
TEXT_2 = "#CFCDC8"
TEXT_3 = "#A3A2AA"
TEXT_4 = "#8E8E96"       # still ≥4.5:1 on PANEL
ACCENT = "#99ACFF"       # 雾蓝
ACCENT_SOFT = "#BECAFF"
ON_ACCENT = "#11182B"
PROTECT = "#4DA3FF"

FALLBACK_FAMILY = "Silverlay Sans SC"
FALLBACK_PATH = Path(__file__).parent / "assets" / "fonts" / "SilverlaySansSC-Regular.otf"
_WINDOWS_FAMILIES = ("Microsoft YaHei UI", "Microsoft YaHei", "微软雅黑")
_OTHER_FAMILIES = ("Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "PingFang SC")
NATIVE_FAMILIES = (_WINDOWS_FAMILIES + _OTHER_FAMILIES if os.name == "nt"
                   else _OTHER_FAMILIES + _WINDOWS_FAMILIES)
SANS = ",".join(f'"{name}"' for name in (*NATIVE_FAMILIES, FALLBACK_FAMILY)) + ",sans-serif"
SERIF_FAMILIES = ["Noto Serif SC", "Noto Serif CJK SC", "Source Han Serif SC", "Source Han Serif",
                  "思源宋体", "Songti SC", "STSong", "SimSun"]


def _readable_family(candidates):
    # The Windows offscreen plugin can start with zero font engines. Do not
    # construct QRawFont on a missing family. Some Qt builds crash in that case.
    installed = set(QFontDatabase.families())
    for name in candidates:
        if name in installed:
            face = QRawFont.fromFont(QFont(name, 10))
            if face.isValid() and all(face.glyphIndexesForString("Silverlay 0123456789 图库精修调色")):
                return name
    return None


def configure_fonts(app):
    """Prefer a working system UI face, register missing fonts in this process only."""
    family = _readable_family(NATIVE_FAMILIES)
    if not family and os.name == "nt":
        # The offscreen backend does not enumerate Windows' installed fonts.
        yahei = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc"
        if yahei.is_file():
            QFontDatabase.addApplicationFont(str(yahei))
            family = _readable_family(_WINDOWS_FAMILIES)
    if not family:
        if FALLBACK_FAMILY not in QFontDatabase.families():
            QFontDatabase.addApplicationFont(str(FALLBACK_PATH))
        family = _readable_family((FALLBACK_FAMILY,))
    if family:
        app.setFont(QFont(family, 10))
    return family


def serif_font(px: int) -> QFont:
    """Heavy serif for the brand and page titles, falling back gracefully."""
    available = set(QFontDatabase.families())
    family = next((f for f in SERIF_FAMILIES if f in available), None)
    font = QFont(family) if family else QFont()
    font.setPixelSize(px)
    font.setWeight(QFont.Weight.Black)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, max(1, px // 12))
    return font


STYLE = f"""
QMainWindow, QWidget {{ background:{INK}; color:{TEXT}; font-family:{SANS}; font-size:13px; }}
QLabel {{ background:transparent; }}
QToolTip {{ background:{RAISED}; color:{TEXT}; border:1px solid {LINE_SOFT}; padding:6px 8px; }}

QWidget#topbar {{ background:{SURFACE}; border-bottom:1px solid {LINE}; }}
QWidget#rail {{ background:{SURFACE}; border-right:1px solid {LINE}; }}
QWidget#sidebar {{ background:{PANEL}; border-left:1px solid {LINE}; }}
QWidget#sidebar QWidget {{ background:{PANEL}; }}
QWidget#sidebar QFrame#card {{ background:{CARD}; border-radius:12px; }}
QWidget#sidebar QFrame#card QWidget {{ background:{CARD}; }}
QWidget#sidebar QFrame#card QWidget#segbox {{ background:{INK}; border:1px solid {LINE_SOFT}; border-radius:10px; }}
QWidget#sidebar QFrame#card QPushButton#seg {{ background:transparent; color:{TEXT_3}; }}
QWidget#sidebar QFrame#card QPushButton#seg:checked {{ background:{TEXT}; color:{INK}; font-weight:700; }}
QWidget#sidebar QFrame#card QPushButton#seg:hover:!checked {{ background:{RAISED}; color:{TEXT}; }}
QWidget#sidebar QFrame#card QToolButton {{ background:transparent; }}
QWidget#sidebar QFrame#card QDoubleSpinBox:hover, QWidget#sidebar QFrame#card QDoubleSpinBox:focus {{ background:{INK}; }}
QWidget#canvasbar, QWidget#stripbar {{ background:{SURFACE}; }}
QWidget#stripbar {{ border-top:1px solid {LINE}; }}
QLabel#cardTitle {{ font-weight:700; color:{TEXT}; font-size:13px; }}
QLabel#modeTitle {{ color:#F4F2EE; }}
QLabel#modeHint, QLabel#muted {{ color:{TEXT_4}; font-size:12px; }}
QLabel#fileInfo {{ color:{TEXT_3}; }}

QPushButton {{ background:transparent; border:1px solid {LINE_SOFT}; border-radius:8px; padding:7px 12px; color:{TEXT_2}; }}
QPushButton:hover {{ background:{RAISED}; color:{TEXT}; }}
QPushButton:checked {{ background:{RAISED}; border-color:{ACCENT}; color:{TEXT}; }}
QPushButton:disabled {{ color:#5A5A62; border-color:{LINE}; }}
QPushButton:focus {{ outline:none; }}
QPushButton#primary {{ background:{ACCENT}; color:{ON_ACCENT}; font-weight:700; border:0; padding:8px 22px; letter-spacing:1px; }}
QPushButton#primary:hover {{ background:{ACCENT_SOFT}; }}
QPushButton#primary:disabled {{ background:#4A2A22; color:#8A6A62; }}
QPushButton#quiet {{ border:0; color:{TEXT_3}; padding:6px 8px; }}
QPushButton#quiet:hover {{ color:{TEXT}; background:{RAISED}; }}
QPushButton#iconbtn {{ padding:0; min-width:40px; min-height:34px; }}
QPushButton#seg {{ border:0; border-radius:7px; padding:6px 12px; color:{TEXT_3}; }}
QPushButton#seg:checked {{ background:{TEXT}; color:{INK}; font-weight:700; }}
QWidget#segbox {{ background:#1F1F23; border:1px solid {LINE_SOFT}; border-radius:10px; }}
QToolButton#rail {{ border:0; border-radius:12px; padding:6px 0 4px 0; color:{TEXT_3}; font-size:12px; background:transparent; }}
QToolButton#rail:hover {{ background:#222226; color:{TEXT}; }}
QToolButton#rail:checked {{ background:{RAISED}; color:{ACCENT}; font-weight:700; }}
QPushButton#subtab {{ border:0; border-bottom:2px solid transparent; border-radius:0; padding:9px 4px; color:{TEXT_4}; }}
QPushButton#subtab:hover {{ color:{TEXT}; background:transparent; }}
QPushButton#subtab:checked {{ color:#F4F2EE; font-weight:700; border-bottom:2px solid {ACCENT}; background:transparent; }}
QPushButton#tool {{ border:1px solid #2E2E35; background:{CARD}; border-radius:10px; padding:10px 4px; color:{TEXT_3}; }}
QPushButton#tool:checked {{ border-color:{ACCENT}; background:{RAISED}; color:#F4F2EE; }}
QPushButton#swatch {{ border:0; padding:0; background:transparent; }}

QTabWidget::pane {{ border:0; }}
QScrollArea {{ border:0; background:transparent; }}
QScrollBar:vertical {{ width:8px; background:transparent; margin:2px; }}
QScrollBar::handle:vertical {{ background:#3A3A41; border-radius:3px; min-height:30px; }}
QScrollBar::handle:vertical:hover {{ background:#55555E; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QScrollBar:horizontal {{ height:8px; background:transparent; margin:2px; }}
QScrollBar::handle:horizontal {{ background:#3A3A41; border-radius:3px; min-width:30px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width:0; }}

QSlider {{ min-height:22px; background:transparent; }}
QSlider::groove:horizontal {{ height:4px; background:#3A3A41; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:#8C8B93; border-radius:2px; }}
QSlider::handle:horizontal {{ background:#F4F2EE; width:14px; height:14px; margin:-5px 0; border-radius:7px; border:2px solid {INK}; }}
QSlider::handle:horizontal:hover {{ background:#FFFFFF; }}
QSlider::handle:horizontal:disabled {{ background:#5A5A62; }}
QSlider#warm::groove:horizontal {{ background:qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #8FB2F0, stop:0.5 #3A3A41, stop:1 #F5A466); }}
QSlider#warm::sub-page:horizontal {{ background:transparent; }}
QDoubleSpinBox {{ background:transparent; border:1px solid transparent; border-radius:5px; padding:2px 4px; color:{TEXT}; min-width:44px; }}
QDoubleSpinBox:hover, QDoubleSpinBox:focus {{ border-color:{LINE_SOFT}; background:{INK}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width:0; }}
QLineEdit {{ color:{TEXT}; background:transparent; border:0; padding:0; }}
QComboBox {{ background:{INK}; border:1px solid {LINE_SOFT}; border-radius:8px; padding:6px 10px; color:{TEXT_2}; }}
QComboBox:hover {{ border-color:#55555E; }}
QComboBox QAbstractItemView {{ background:{CARD}; border:1px solid {LINE_SOFT}; selection-background-color:{RAISED}; selection-color:{TEXT}; outline:0; }}
QCheckBox {{ spacing:8px; padding:5px 0; color:{TEXT_2}; }}
QCheckBox::indicator {{ width:16px; height:16px; border-radius:4px; border:1px solid #55555E; background:{INK}; }}
QCheckBox::indicator:checked {{ background:{ACCENT}; border-color:{ACCENT}; }}

QListWidget {{ background:transparent; border:0; outline:0; }}
QListWidget::item {{ border-radius:8px; color:{TEXT_3}; }}
QListWidget::item:hover {{ background:#222226; }}
QListWidget::item:selected {{ background:{RAISED}; color:{TEXT}; }}
QListWidget#filmstrip::item {{ padding:6px 10px; margin:2px 3px; border:1px solid {LINE}; }}
QListWidget#filmstrip::item:selected {{ border:1px solid #F4F2EE; }}
QStatusBar {{ background:{SURFACE}; color:{TEXT_4}; border-top:1px solid {LINE}; }}
QStatusBar QLabel {{ color:{TEXT_4}; }}
"""

# Stroke icons (24×24 viewBox paths), drawn in the current text colour.
ICONS = {
    "oneclick": "M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M18 6l-2.5 2.5M8.5 15.5 6 18",
    "skin": "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8Zm-7 9a7 7 0 0 1 14 0",
    "features": "M3 12s3.5-6 9-6 9 6 9 6-3.5 6-9 6-9-6-9-6ZM12 14.5a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5Z",
    "hair": "M5 20c0-9 3-15 7-15s7 6 7 15M9 20c0-6 1-10 3-12M15 20c0-6-1-10-3-12",
    "light": "M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10ZM12 1v2M12 21v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M1 12h2M21 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4",
    "color": "M12 3a9 9 0 1 0 0 18c1.2 0 2-.8 2-2 0-.6-.2-1-.5-1.4-.3-.4-.5-.8-.5-1.3 0-1.1.9-2 2-2h2.3A4.7 4.7 0 0 0 21 9.7C21 5.9 17 3 12 3ZM7.5 11.5h.01M10 7.5h.01M15 7.5h.01",
    "local": "M14 4l6 6-9 9H5v-6l9-9Z",
    "liquify": "M3 12c3-4 6-4 9 0s6 4 9 0M3 6c3-4 6-4 9 0s6 4 9 0M3 18c3-4 6-4 9 0s6 4 9 0",
    "film": "M4 4h16v16H4zM8 4v16M16 4v16M4 8h4M4 16h4M16 8h4M16 16h4",
    "undo": "M9 14 4 9l5-5M4 9h11a5 5 0 0 1 0 10h-3",
    "redo": "m15 14 5-5-5-5M20 9H9a5 5 0 0 0 0 10h3",
    "open": "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7Z",
    "push": "M5 12h11M12 7l5 5-5 5",
    "restore": "M4 12a8 8 0 1 0 3-6.3M4 4v5h5",
    "protect": "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3Z",
    "unprotect": "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3ZM8.5 12h7",
    "grow": "M12 5v14M5 12h14",
    "shrink": "M5 12h14",
}


def icon(name: str, color: str = TEXT_3, size: int = 22, active: str | None = None,
         *, hover: str = TEXT) -> QIcon:
    """Line icon from ICONS; ``active`` colours the checked/on state."""
    from PySide6.QtSvg import QSvgRenderer

    def pixmap(c: str) -> QPixmap:
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{c}" '
               f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="{ICONS[name]}"/></svg>')
        renderer = QSvgRenderer(QByteArray(svg.encode()))
        pm = QPixmap(QSize(size * 2, size * 2))
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        renderer.render(painter, QRectF(0, 0, size * 2, size * 2))
        painter.end()
        pm.setDevicePixelRatio(2)
        return pm

    result = QIcon()
    result.addPixmap(pixmap(color), QIcon.Mode.Normal, QIcon.State.Off)
    result.addPixmap(pixmap(active or TEXT), QIcon.Mode.Normal, QIcon.State.On)
    result.addPixmap(pixmap(hover), QIcon.Mode.Active, QIcon.State.Off)
    return result


def swatch_icon(hex_color: str | None, selected: bool, size: int = 30) -> QIcon:
    """Round colour chip; ``None`` draws the 'original lips' chip (half-tone)."""
    pm = QPixmap(QSize((size + 8) * 2, (size + 8) * 2))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    r = QRectF(4, 4, size, size)
    if selected:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F4F2EE"))
        p.drawEllipse(r.adjusted(-4, -4, 4, 4))
        p.setBrush(QColor(PANEL))
        p.drawEllipse(r.adjusted(-2, -2, 2, 2))
    p.setPen(QColor(255, 255, 255, 34))
    if hex_color is None:
        p.setBrush(QColor("#C98580"))
        p.drawEllipse(r)
        p.setPen(QColor("#F4F2EE"))
        p.drawLine(r.bottomLeft() + QRectF(0, 0, 0, 0).topLeft(), r.topRight())
    else:
        p.setBrush(QColor(hex_color))
        p.drawEllipse(r)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


# Display colours for the lipstick chips (approximate sRGB of each shade).
LIP_CHIPS = {"milktea": "#C99A86", "nude": "#B9766F", "peach": "#E58F7B", "coral": "#EE6F55",
             "pumpkin": "#D8643A", "tomato": "#E2402E", "classic_red": "#C8202D", "brick": "#A8473A",
             "rose": "#C25A6E", "sakura": "#EE96A8", "berry": "#9A3150", "wine": "#6E1F2E"}


def title_style(px: int, color: str = "#F4F2EE") -> str:
    """Per-widget stylesheet for heavy serif titles (wins over the app-wide font size)."""
    available = set(QFontDatabase.families())
    family = next((f for f in SERIF_FAMILIES if f in available), None)
    fam = f"font-family:'{family}';" if family else ""
    return f"{fam}font-size:{px}px;font-weight:900;color:{color};letter-spacing:{max(1, px // 12)}px;background:transparent;"
