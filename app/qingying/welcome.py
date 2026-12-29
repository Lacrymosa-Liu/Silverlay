"""Offline landing page. Only the bundled, credited examples are shown here."""
from __future__ import annotations

import hashlib
from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QButtonGroup, QSizePolicy, QToolButton, QWidget

from .film_presets import catalog
from .shell import box, button, hline, label

MEDIA = Path(__file__).resolve().parents[2] / "docs" / "media"
# Layout and credit belong to these two specific published comparison plates.
# Changing a plate must never silently relabel a different photograph or stock.
PLATES = (
    ("portrait-window.jpg", "d2b923d25841d809e6e35fda59e81b7c4a896ac38e2b6cabc2a9beb31e4712a9"),
    ("film-six-looks.jpg", "8c204972ebe37a2d42abf3c6b133b4a4435e7a2554904685360c7b7112bdc9c1"),
)
STOCKS = ("portrait_portra", "air_400h", "gold_200", "day_250d", "night_500t", "chrome_100")


def read_examples():
    """Extract views in memory only. A minimal install can use the text picker."""
    images = []
    for name, expected in PLATES:
        try:
            data = (MEDIA / name).read_bytes()
        except OSError:
            return {}
        if hashlib.sha256(data).hexdigest() != expected:
            return {}
        image = QImage.fromData(data, "JPEG")
        if image.isNull():
            return {}
        images.append(image)
    portrait, sheet = images
    views = {"original": portrait.copy(20, 12, 560, 840), "portrait": portrait.copy(596, 12, 560, 840)}
    for i, key in enumerate(STOCKS):
        views[key] = sheet.copy(37 + 310 * (i % 3), 10 + 425 * (i // 3), 255, 383)
    return views


class Sample(QWidget):
    def __init__(self, views):
        super().__init__()
        self.views = views
        self.active = "portrait"
        self.show_original = False
        self.setMinimumHeight(220)
        self.setMaximumHeight(750)
        self.setAccessibleName("窗边人像示例")

    def compare(self, pressed):
        self.show_original = pressed
        self.update()

    def paintEvent(self, event):
        image = self.views["original" if self.show_original else self.active]
        fit = image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        target = QRect(self.rect())
        target.setSize(fit)
        target.moveCenter(self.rect().center())
        painter.drawImage(target, image)
        painter.end()


def welcome(owner):
    views = read_examples()
    root, layout = box("empty", margins=(32, 28, 32, 28), gap=0)
    layout.addStretch()
    if views:
        left, column = box("examples", True, gap=11)
        left.setMaximumWidth(500)
        preview = Sample(views)
        column.addWidget(preview, 1)
        credit = label("摄影   Hongwei FAN   /   Unsplash", "hint")
        credit.setToolTip("https://unsplash.com/photos/q09L6bHRdYo")
        column.addWidget(credit, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(left, 8)
        layout.addSpacing(54)

    panel, content = box("welcomeActions", True, gap=10)
    panel.setFixedWidth(536)
    layout.addWidget(panel)
    layout.addStretch()
    content.addStretch()
    content.addWidget(label("开始修片", "welcomeTitle"))
    content.addWidget(label("将照片或文件夹拖到这里。所有调整都在本机完成，原片保持不变。"))
    content.addSpacing(10)
    actions, row = box("actions", gap=10)
    owner.start_import = button("导入照片", owner.open_dialog, "in", "primary", "导入照片  Ctrl+O")
    owner.start_import.setMinimumHeight(40)
    row.addWidget(owner.start_import, 1)
    folders = button("导入文件夹", owner.open_folder, "folderadd", "normal", "导入文件夹  Ctrl+Shift+O")
    folders.setMinimumHeight(40)
    row.addWidget(folders, 1)
    content.addWidget(actions)

    projects, row = box("actions", gap=12)
    row.addWidget(button("打开项目", owner.open_studio_dialog, "open", tip="打开项目  Ctrl+Alt+O"))
    owner.recent_button = button("最近项目与恢复", owner.recent_menu, "history")
    row.addWidget(owner.recent_button)
    row.addStretch()
    row.addWidget(label("JPEG    PNG    TIFF    RAW", "hint"))
    content.addWidget(projects)
    content.addSpacing(16)
    content.addWidget(hline())
    content.addSpacing(10)

    title, row = box("actions", gap=8)
    row.addWidget(label("胶片预设", "sectionTitle"))
    row.addStretch()
    group = QButtonGroup(root)
    if views:
        portrait = button("精修示例", style="seg", check=True)
        portrait.setChecked(True)
        group.addButton(portrait)
        row.addWidget(portrait)
        original = button("按住看原图", glyph="compare")
        row.addWidget(original)
        owner.start_original = original
    content.addWidget(title)
    tray, row = box("stocks", gap=6)
    content.addWidget(tray)
    description = label("", "count")
    content.addWidget(description)
    content.addSpacing(4)
    apply = button("", style="normal")
    apply.setMinimumHeight(36)
    apply.setToolTip("选择一张照片，在精修页应用胶片预设。可调强度或撤销。")
    content.addWidget(apply)
    content.addStretch()
    owner.start_films = {}
    owner.start_apply = apply
    selected = None

    def choose(item=None):
        nonlocal selected
        selected = item["id"] if item else None
        if views:
            preview.active = selected or "portrait"
            preview.setAccessibleName(item["name"] if item else "窗边人像精修示例")
            preview.update()
        if item:
            description.setText(item["name"].split(" · ")[0] + "    " + item["description"])
            apply.setText("导入一张并应用   " + item["name"].split(" · ")[-1])
        else:
            description.setText("点击胶片查看同一张照片的冲印效果。")
            apply.setText("导入照片并预览六款胶片")
        apply.setAccessibleName(apply.text())

    if views:
        original.pressed.connect(lambda: preview.compare(True))
        original.released.connect(lambda: preview.compare(False))
        portrait.clicked.connect(lambda: choose())

    items = catalog()
    for item in items:
        key = item["id"]
        stock = QToolButton()
        stock.setObjectName("stock")
        stock.setCheckable(True)
        stock.setText(item["name"].split(" · ")[-1])
        stock.setAccessibleName(item["name"])
        stock.setToolTip(item["description"])
        stock.setCursor(Qt.CursorShape.PointingHandCursor)
        stock.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        stock.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        if key in views:
            stock.setIcon(QIcon(QPixmap.fromImage(views[key])))
            stock.setIconSize(QSize(75, 113))
        else:
            stock.setMinimumHeight(42)
        group.addButton(stock)
        owner.start_films[key] = stock
        stock.clicked.connect(lambda checked=False, item=item: choose(item))
        row.addWidget(stock, 1)
    choose()
    if not views:
        description.setText("选择一款胶片，或导入照片查看全部冲印效果。")
    apply.clicked.connect(lambda: owner.open_with_film(selected))
    return root
