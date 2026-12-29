"""Drawing primitives for the Qingying desktop workspace."""
from __future__ import annotations

from PySide6.QtCore import Qt,QByteArray,QRectF,QSize
from PySide6.QtGui import QPainter,QPixmap,QIcon
from PySide6.QtSvg import QSvgRenderer

from . import theme
from .theme import icon

theme.ICONS.update({
    "expand":"M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5",
    "detailFace":"M7 3H3v4M17 3h4v4M7 21H3v-4m14 4h4v-4M8 11V9a4 4 0 0 1 8 0v2c0 3-2.3 5-4 5s-4-2-4-5ZM6 19q6-4 12 0",
    "up":"M5 15l7-7 7 7",
    "lens":"M22 12a10 10 0 1 0-20 0 10 10 0 1 0 20 0ZM18 12a6 6 0 1 0-12 0 6 6 0 1 0 12 0ZM9 12a3 3 0 0 1 3-3",
    "plus":"M12 4v16M4 12h16",
    "proof":"M21 10V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h6M3 16l5-5 3 3 5-6 3 3M14 18l2.7 2.7L22 15M8 7h.1",
    "stack":"m3 8 9-5 9 5-9 5-9-5ZM3 12l9 5 9-5M3 16l9 5 9-5",
    "metadata":"M4 3h11l5 5v13H4zM14 3v6h6M8 13h8M8 17h4",
    "library":"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    "inspect":"M5 3v8M5 16v5M12 3v3M12 11v10M19 3v10M19 18v3M3 11h4v5H3zM10 6h4v5h-4zM17 13h4v5h-4z",
    "compare":"M12 2v20M9 5H3v14h6M15 5h6v14h-6",
    "grid":"M3 3h18v18H3zM9 3v18M15 3v18M3 9h18M3 15h18",
    "crop":"M6 2v14a2 2 0 0 0 2 2h14M2 6h14a2 2 0 0 1 2 2v14M10 14 20 4",
    "sync":"M4 10a8 8 0 0 1 14-4l2 3M20 4v5h-5M20 14a8 8 0 0 1-14 4l-2-3M4 20v-5h5",
    "export":"M12 16V3M7 8l5-5 5 5M4 14v6h16v-6",
    "search":"M10.5 3a7.5 7.5 0 1 1 0 15 7.5 7.5 0 1 1 0-15M16 16l5 5",
    "history":"M4 6v5h5M4 11a8.5 8.5 0 1 1 2 7M12 7v5l4 2",
    "save":"M4 3h12l5 5v13H3V3zM7 3v7h9V3M7 21v-7h10v7",
    "in":"M12 3v12M7 10l5 5 5-5M4 15v5h16v-5",
    "pan":"M8 12V5a1.5 1.5 0 0 1 3 0V3a1.5 1.5 0 1 1 3 0v3a1.5 1.5 0 1 1 3 0v2a1.5 1.5 0 0 1 3 0v6c0 5-3 7-7 7-2.9 0-4-.6-6-3L3 13a2 2 0 0 1 3-2l2 2M11 5v6M14 5v6M17 7v4",
    "heal":"M9 21a4 4 0 0 1-6-6L15 3a4 4 0 0 1 6 6L9 21ZM8 10l6 6M11 7l6 6M6 16h.1M8 18h.1M16 6h.1M18 8h.1",
    "stamp":"M4 18v-2a4 4 0 0 1 4-4h2V9a4 4 0 1 1 4 0v3h2a4 4 0 0 1 4 4v2H4zM5 21h14",
    "chevron":"m6 9 6 6 6-6",
    "right":"m9 6 6 6-6 6",
    "picker":"m15 7 4-4a2 2 0 0 1 3 3l-4 4M13 5l7 7M14 8 4 18l-1 4 4-1 10-10M8 15h5",
    "mask":"M12 3a9 9 0 1 0 0 18V3zM16 4l1 .5M20 8l.5 1M21 12v1M20 16l-.7 1M17 19l-1 .6",
    "flag":"M5 22V4c5-4 8 3 15 0v10c-7 3-10-4-15 0",
    "reject":"M5 22V4c5-4 8 3 15 0v10c-7 3-10-4-15 0M10 7l5 5m0-5-5 5",
    "close":"M5 5l14 14M5 19 19 5",
    "back":"M15 5l-7 7 7 7",
    "dots":"M5 11v2M12 11v2M19 11v2",
    "flip":"M12 3v18M9 5v14H3zM15 5v14h6z",
    "turn":"M20 4v6h-6M20 10a8 8 0 1 0-2 8M9 9h6v6H9z",
    "wand":"m3 21 2-6 9-9 4 4-9 9-6 2ZM11 9l4 4M6 3v5M3.5 5.5h5M19 14v6M16 17h6M19 2v4M17 4h4",
    "reset":"M4 10a8 8 0 1 1 1 7M4 4v6h6",
    "queue":"M3 6h3m4 0h11M3 12h3m4 0h11M3 18h3m4 0h11",
    "empty":"M3 6a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM3 16l5-5 4 4 3-3 6 6M14 8a1.5 1.5 0 1 0 3 0 1.5 1.5 0 1 0-3 0",
    "frame":"M8 4H4v4M16 4h4v4M20 16v4h-4M8 20H4v-4M8 8h8v8H8z",
    "tune":"M3 6h5m4 0h9M3 12h11m4 0h3M3 18h3m4 0h11M8 4v4h4V4zM14 10v4h4v-4zM6 16v4h4v-4z",
    "pin":"M14 3l7 7-4 1-5 6-5-5 6-5 1-4ZM9.5 14.5 3 21",
    "zoom":"M10 3a7 7 0 1 1 0 14 7 7 0 1 1 0-14M15 15l6 6M10 7v6M7 10h6",
    "sort":"M3 4h13M3 9h10M3 14h7M3 19h4M18 9v12M14 17l4 4 4-4",
    "folderadd":"M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7ZM9 13h6M12 10v6",
    "circle":"M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18Z",
    "auto":"M9.5 3l2.1 6.2L18 12l-6.4 2.6L9.5 21l-2.2-6.4L1 12l6.3-2.8L9.5 3ZM18 2v6M15 5h6M20 16v4M18 18h4",
})

from pathlib import Path
_ASSETS = (Path(__file__).parent / "assets").as_posix()
LOGO=(Path(_ASSETS)/"silverlay.svg").read_bytes()


def logo(px=28):
    image=QPixmap(px*2,px*2)
    image.fill(Qt.GlobalColor.transparent)
    painter=QPainter(image)
    QSvgRenderer(QByteArray(LOGO)).render(painter,QRectF(0,0,px*2,px*2))
    painter.end()
    image.setDevicePixelRatio(2)
    return image


STYLE=theme.STYLE+"""
QMainWindow, QDialog, QWidget { color: #dfdfe3; font-size: 13px; }
QDialog { background:#1d1e21; }
QWidget#topbar {background:#191a1d; border-bottom:1px solid #2c2e32;}
QWidget#sidebar {background:#1c1d20; border-left:1px solid #303135;}
QWidget#sidebar QWidget {background:#1c1d20;}
QWidget#sidebar QFrame#card {background:#202125; border-radius:5px;}
QWidget#sidebar QFrame#card QWidget {background:#202125;}
QFrame#line, QWidget#sidebar QFrame#line {background:#323439; border:none;}
QFrame#sideCard {background:#232529; border:1px solid #323438;border-radius:6px;}
QWidget#rail {background:#17181b; border-left:1px solid #2d2e32; border-right:0;}
QToolButton#rail {font-size:12px; border:0; border-radius:5px; padding:1px; color:#b6b9c2;}
QToolButton#rail:hover {background:#292b30;}
QToolButton#rail:checked {background:#2C334A;color:#B2BFFF; font-weight:600;}
QWidget#canvasbar,QWidget#stripbar {background:#1b1c1f;border-bottom:1px solid #2c2e33;}
QWidget#stripbar {border-top:1px solid #2c2e33;border-bottom:none;}
QWidget#panelbar {background:#1c1d20;}
QWidget#pickerbar {background:#1d1f22;}
QLabel#muted,QLabel#modeHint {color:#999ca6;font-size:12px;}
QWidget#empty, QWidget#welcomeActions, QWidget#stocks, QWidget#empty QWidget#actions {background:#141518;}
QLabel#welcomeTitle {font-size:28px; font-weight:600; color:#f3f4fa;}
QLabel#welcomeIntro {font-size:13px;color:#b7bbc3;}
QWidget#welcomeActions QLabel#count {font-size:13px;color:#bec1ca;}
QWidget#welcomeActions QPushButton#primary, QWidget#welcomeActions QPushButton#normal {font-size:14px;}
QLabel#modeTitle {color:#f4f4f5; font-size:16px;font-weight:600;}
QLabel#brand {color:#F2F4FA;font-family:"Segoe UI","Inter","DejaVu Sans","Silverlay Sans SC",sans-serif;font-size:19px;font-weight:650;letter-spacing:-0.5px;}
QLabel#brandEnglish {font-size:10px;letter-spacing:1.2px;color:#acafb6;font-weight:600;}
QLabel#sectionTitle {font-size:15px;font-weight:600;color:#f1f1f2;}
QLabel#largeTitle {font-size:22px;font-weight:600;color:#f5f5f5;}
QLabel#fileInfo {color:#c6c8cd;font-size:12px;}
QLabel#hint {font-size:11px;color:#9b9ea8;}
QLabel#count {font-size:12px;color:#b8bac3;}
QLabel#accent {color:#B5C1FF;font-size:12px;}
QLabel#cardTitle {font-size:13px; color:#eeeef0;}
QLabel#selectionPhoto {background:#121316; border:1px solid #34363D; border-radius:3px;}
QWidget#deliveryPreview {background:#191A1D; border:1px solid #34363D; border-radius:6px;}
QLabel#deliveryPhoto {background:#101114; border-radius:3px;}
QLabel#deliveryWarning {color:#E6C188;font-size:12px;}
QPlainTextEdit#queueDetail {background:#17181B;border:1px solid #34363D;border-radius:4px;color:#DEDFE7;font-size:12px;padding:4px 6px;}
QDialog QCheckBox {background:transparent;}
QDialog QCheckBox:disabled,QDialog QComboBox:disabled {color:#838793;}
QDialog QDoubleSpinBox {background:#191A1F;border:1px solid #3A3C44;border-radius:4px;padding:1px 5px;color:#DCDFE9;}
QDialog QDoubleSpinBox:focus {border-color:#A0B0FF;}
QDialog QDoubleSpinBox:disabled {color:#838793;}
QPushButton {padding:5px 10px; border-radius:5px; border:1px solid #383a40; color:#d7d9de;}
QPushButton#primary {background:#9BAEFF; border-radius:5px; padding:7px 15px; color:#13192C; font-weight:600;letter-spacing:0;}
QPushButton#primary:hover {background:#B2C0FF;}
QPushButton#primary:pressed {background:#8198FB;}
QPushButton#primary:disabled {background:#282E3E;color:#8F96B5;}
QPushButton#quiet {border-radius:5px; padding:5px 7px; color:#b7bac2;}
QPushButton#quiet:disabled, QPushButton#icon:disabled {color:#80838d;}
QPushButton#normal:disabled {background:transparent; color:#81848e; border-color:#303238;}
QPushButton#quiet:checked, QPushButton#icon:checked {background:#2B3247;color:#C3CEFF;}
QPushButton#icon {border:0; border-radius:4px; padding:2px;color:#c4c7cf;}
QPushButton#icon:hover {background:#2c2e32;}
QPushButton#workspace {border:none; border-bottom:2px solid transparent;border-radius:0; padding:3px 18px;color:#acafb7;font-size:14px;}
QPushButton#workspace:checked {border-bottom:2px solid #9BAEFF;color:#fafafa;font-weight:600;}
QPushButton#workspace:hover {color:white;background:#222327;}
QPushButton#subtab {padding:7px 1px; font-size:12px; color:#a8abb4; border:0;border-bottom:2px solid transparent;}
QPushButton#subtab:checked {color:#fff;border-bottom:2px solid #9BAEFF;}
QPushButton#seg, QWidget#sidebar QFrame#card QPushButton#seg {border-radius:4px; padding:4px; font-size:12px;}
QPushButton#seg:checked,QWidget#sidebar QFrame#card QPushButton#seg:checked {background:#383a40;color:#f2f3f4;}
QWidget#segbox, QWidget#sidebar QFrame#card QWidget#segbox {border:0;background:#16171a;border-radius:5px;}
QPushButton#section, QWidget#sidebar QFrame#card QPushButton#section {background:#25272b;color:#e9eaed;border:0;border-radius:4px;font-size:13px;font-weight:600;text-align:left;padding:7px 9px;}
QWidget#sidebar QFrame#card QPushButton#section:hover {background:#2a2c31;}
QWidget#sidebar QFrame#card QPushButton#section:checked {background:#25272b;}
QPushButton#facet {text-align:left;padding:8px;border:0; border-radius:5px;}
QPushButton#facet:checked {background:#313237;color:#f6f6f7;border:0;}
QPushButton#facet:hover {background:#27292e;}
QPushButton#search, QLineEdit#search, QLineEdit#field, QSpinBox, QDialog QLineEdit {
  border:1px solid #33353a; border-radius:5px;background:#151619;padding:6px 9px; font-size:12px; color:#dee0e4;
}
QPushButton#search {text-align:left; color:#9498a2;}
QPushButton#search:hover, QLineEdit#field:focus, QLineEdit#search:focus,QDialog QLineEdit:focus {border:1px solid #747984;}
QPushButton::menu-indicator {width:0px;}
QCheckBox {spacing:7px; font-size:12px;}
QCheckBox::indicator {width:13px;height:13px;border-radius:3px;}
QCheckBox::indicator:checked {background:#9BAEFF; border:2px solid #1c1d20; width:11px;height:11px;}
QCheckBox#selectVisible {background:transparent;}
QCheckBox#selectVisible::indicator:indeterminate {
    background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0.39 #9BAEFF,stop:0.4 #14192A,stop:0.6 #14192A,stop:0.61 #9BAEFF);
    width:9px;height:9px;border:3px solid #9BAEFF;
}
QComboBox,QWidget#sidebar QComboBox,QWidget#sidebar QFrame#card QComboBox {padding:5px 7px; border:1px solid #37393e;background:#17181b;border-radius:4px; font-size:12px;}
QComboBox::drop-down {border:0; width:19px;}
QComboBox QAbstractItemView,QMenu {background:#26272b; border:1px solid #3b3d43; selection-background-color:#3e4045;selection-color:white;}
QMenu {padding:5px;}
QMenu::item {padding:7px 26px 7px 15px;border-radius:4px;}
QMenu::item:selected {background:#3c3e44;}
QMenu::item:disabled {color:#777b85;}
QMenu::separator {height:1px; background:#3c3d44; margin:4px 7px;}
QWidget#sidebar QFrame#card QDoubleSpinBox, QDoubleSpinBox {background:transparent; border:1px solid transparent; padding:0px 4px; min-width:35px; font-size:12px; color:#dfe0e4;}
QWidget#sidebar QFrame#card QDoubleSpinBox:hover, QWidget#sidebar QFrame#card QDoubleSpinBox:focus {background:#15161a;border:1px solid #454850;}
QWidget#sidebar QFrame#card QDoubleSpinBox[changed="true"] {color:#B4C1FF;}
QSlider {min-height:15px;}
QSlider::groove:horizontal {height:3px;border-radius:1px;background:#42444a;}
QSlider::handle:horizontal {background:#eeeef0;border:1px solid #15161a; width:11px;height:11px;margin:-5px 0;border-radius:6px;}
QWidget#sidebar QScrollBar:vertical,QScrollBar:vertical {width:10px;margin:2px;}
QScrollBar::handle:vertical {background:#656771;}
QScrollBar::handle:vertical:hover {background:#989BA6;}
QWidget#sidebar QScrollArea {border:0;}
QListWidget#filmstrip,QListWidget#contactSheet {border:0;padding:0;background:#18191c;}
QListWidget#filmstrip::item,QListWidget#contactSheet::item {padding:0;margin:0;border:0;}
QListWidget#history::item,QListWidget#palette::item,QListWidget#list::item {margin:1px;padding:8px;border-radius:4px;}
QWidget#trialShape QDoubleSpinBox {border:1px solid #393b43;background:#18191e;border-radius:4px;padding:0px 2px;}
QWidget#trialShape QDoubleSpinBox:focus,QWidget#trialShape QComboBox:focus {border-color:#9BAEFF;}
QWidget#trialShape[adjusted="true"] QDoubleSpinBox,QWidget#trialShape[adjusted="true"] QComboBox {background:#252e46;color:#cadaff;border-color:#49567d;}
QWidget#trialShape QDoubleSpinBox:disabled,QWidget#trialShape QComboBox:disabled {background:#1e1f23;color:#888c99;border-color:#303138;}
QWidget#trialShape QPushButton#icon:disabled {background:transparent;}
QTableWidget,QTableView#xmpRows {background:#17191c; border:1px solid #303238;alternate-background-color:#202226;gridline-color:#303238;selection-background-color:#35415f;selection-color:#f7f9ff;}
QTableWidget::item:selected, QTableWidget::item:selected:!active, QTableView#xmpRows::item:selected {background:#35415f;color:#f7f9ff;}
QListWidget#history::item:selected,QListWidget#palette::item:selected,QListWidget#list::item:selected {background:#35415f;color:#f7f9ff;}
QDialog#xmpPanel QCheckBox {background:transparent;padding:3px 6px 3px 0px;}
QTableView#xmpRows::item {padding-left:5px;}
QHeaderView::section {border:0;border-bottom:1px solid #35373d;padding:5px;background:#24262b;color:#a1a4ad;}
QStatusBar {background:#16171a;border-top:1px solid #2b2d31;color:#9699a3;font-size:11px;}
QStatusBar QLabel#previewState {color:#C1CCFF;padding:0 8px;}
QStatusBar QLabel,QStatusBar QCheckBox {font-size:11px;color:#a0a3ad;background:transparent;}
QProgressBar {height:6px;border:0;border-radius:3px;background:#33353a;text-align:center;}
QProgressBar::chunk {border-radius:3px;background:#9BAEFF;}
"""

STYLE += """
QWidget#sidebar QFrame#card QPushButton#primary {
 background:#9BAEFF; color:#111934; border:none; border-radius:5px; font-weight:600;
}
QWidget#sidebar QFrame#card QPushButton#primary:hover {background:#B6C3FF;}
QWidget#sidebar QFrame#card QPushButton#primary:disabled {background:#282F42; color:#818BAC;}
QComboBox::down-arrow {image:url('@assets/drop.svg');width:12px;height:12px;}
QCheckBox::indicator:checked {image:url('@assets/check.svg');background:#9BAEFF;width:13px;height:13px;border:1px solid #9BAEFF;}
QWidget#sidebar QFrame#card QPushButton#quiet:hover {background:#313238;}
QWidget#sidebar QFrame#card QPushButton#quiet:checked {background:#30364B;color:#BFCBFF;}
QWidget#sidebar QFrame#card QPushButton#icon:hover {background:#3a3c40;}
QWidget#sidebar QFrame#card QLabel:disabled {color:#81848b;}
QWidget#sidebar QFrame#card QPushButton:disabled {color:#6a6d74;}
""".replace("@assets",_ASSETS)

STYLE+="""
QWidget#sidebar QWidget#directionBar {background:#141519;border-radius:5px;}
QWidget#sidebar QPushButton#directionTab {
 background:transparent;border:1px solid transparent;padding:3px 0;color:#ADB0BD;font-size:12px;
}
QWidget#sidebar QPushButton#directionTab:hover {background:#27292E;color:#DFE0E9;}
QWidget#sidebar QPushButton#directionTab:checked {background:#343742;color:#F6F6FF;font-weight:600;}
QWidget#sidebar QPushButton#directionTab:focus {border-color:#9BABF8;}
QWidget#sidebar QWidget#directionOptions,QWidget#sidebar QWidget#directionOptions QWidget {background:#23252B;border-radius:5px;}
QWidget#sidebar QLabel#dirDescription {color:#B6B9C4;font-size:12px;}
QWidget#sidebar QLabel#hint {color:#a5a8b3;font-size:12px;}
QWidget#sidebar QCheckBox:disabled, QWidget#sidebar QComboBox:disabled {color:#858993;}
QWidget#sidebar QWidget#contourNotice {background:#25272E;border:1px solid #33363F;border-radius:6px;}
QWidget#sidebar QWidget#contourNotice QWidget#noticeInfo,
QWidget#sidebar QWidget#contourNotice QLabel {background:transparent;border:0;}
QWidget#sidebar QWidget#contourNotice QLabel#noticeTitle {color:#E1E6F7;font-size:13px;font-weight:600;}
QWidget#sidebar QWidget#contourNotice QLabel#noticeBody {color:#B8BDCF;font-size:12px;}
QWidget#sidebar QWidget#contourNotice QPushButton#normal {color:#D7DEFF;background:#343C56;border:1px solid #4A5372;}
QWidget#sidebar QWidget#contourNotice QPushButton#normal:hover {background:#414D76;}
QWidget#sidebar QDoubleSpinBox,QWidget#sidebar QFrame#card QDoubleSpinBox {
 border:1px solid transparent;background:#17181b; padding:1px 5px; border-radius:4px;
 font-size:12px;color:#DCDFE9;
}
QWidget#sidebar QDoubleSpinBox[changed="true"],QWidget#sidebar QFrame#card QDoubleSpinBox[changed="true"] {color:#bdcbff;background:#252b3d;}
QWidget#sidebar QDoubleSpinBox:hover:enabled,QWidget#sidebar QFrame#card QDoubleSpinBox:hover:enabled {border-color:#747c96;}
QWidget#sidebar QDoubleSpinBox:focus,QWidget#sidebar QFrame#card QDoubleSpinBox:focus {border-color:#A0B0FF;}
QWidget#sidebar QComboBox:focus,QWidget#sidebar QFrame#card QComboBox:focus {border-color:#9EAEFC;}
QWidget#sidebar QFrame#card QDoubleSpinBox:disabled,QWidget#sidebar QDoubleSpinBox:disabled {color:#828693;background:#202126;border-color:#2C2D32;}
QPushButton#quiet:focus,QPushButton#normal:focus {border:1px solid #7D8CBE;}
QPushButton#seg:checked {background:#333C5D;color:#DCE2FF;}
QWidget#sidebar QPushButton#primary {background:#A3B3FF;color:#111932;border:none;font-size:13px;}
QWidget#sidebar QPushButton#primary:hover {background:#B3C1FF;}
QWidget#sidebar QPushButton#primary:disabled {background:#2E3240;color:#8B93AD;}
QWidget#sidebar QPushButton#primary:pressed {background:#879FFF;}
"""
