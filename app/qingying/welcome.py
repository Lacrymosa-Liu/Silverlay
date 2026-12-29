"""Local import and film selection. Never load a photograph at startup."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QKeySequence, QLinearGradient, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QSizePolicy, QWidget

from .film_presets import catalog
from .shell import box, button, hline, label
from .studio_theme import icon


# These are our own canister markings, not previews or manufacturer artwork.
# Actual colour proofs are rendered only after the photographer selects a file.
_STOCKS = {
    "portrait_portra": ("400", "#edc4aa", "#bb624c"),
    "air_400h": ("400H", "#bbd9cc", "#468b81"),
    "gold_200": ("200", "#edc473", "#bc6243"),
    "day_250d": ("250D", "#b3cdda", "#547c98"),
    "night_500t": ("500T", "#c2bbdb", "#746793"),
    "chrome_100": ("100F", "#b6c4a9", "#5d775e"),
}


def _canister(p, stock):
    marking, paper, ink = _STOCKS.get(stock, ("S", "#c2c6ce", "#646b82"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#090a0c"))
    p.drawEllipse(QRectF(-36, 39, 81, 6))
    # Exposed leader and sprocket holes.
    p.setBrush(QColor("#744d36"))
    p.drawRoundedRect(QRectF(12, -28, 34, 59), 2, 2)
    p.setBrush(QColor("#30241d"))
    p.drawRect(QRectF(20, -20, 26, 43))
    for x in (31, 38):
        for y in (-26, 25):
            p.drawRoundedRect(QRectF(x, y, 4, 4), .7, .7)
    body = QLinearGradient(-35, 0, 28, 0)
    for t, tone in ((0, "#17191c"), (.22, "#55585d"), (.42, "#303236"),
                    (.88, "#0d0e11"), (1, "#2a2b2e")):
        body.setColorAt(t, QColor(tone))
    p.setBrush(body)
    p.drawRoundedRect(QRectF(-16, -46, 25, 10), 2, 2)
    p.drawRoundedRect(QRectF(-35, -39, 63, 81), 3, 3)
    p.drawRoundedRect(QRectF(-37, -38, 67, 5), 2, 2)
    p.drawRoundedRect(QRectF(-37, 36, 67, 5), 2, 2)
    p.setBrush(QColor(paper))
    p.drawRect(QRectF(-34, -30, 60, 63))
    p.setBrush(QColor(ink))
    p.drawRect(QRectF(-34, -30, 60, 7))
    p.drawRect(QRectF(-34, 19, 60, 3))
    for i, width in enumerate((1, 2, 1, 3, 1, 2, 1, 1, 2)):
        p.drawRect(QRectF(-21+i*4, 25, width, 5))
    font = QFont(p.font())
    font.setPixelSize(9)
    font.setWeight(QFont.Weight.DemiBold)
    p.setFont(font)
    p.setPen(QColor("#2d2c2b"))
    p.drawText(QRectF(-34, -20, 60, 12), Qt.AlignmentFlag.AlignCenter, "SILVERLAY")
    font.setPixelSize(17)
    font.setWeight(QFont.Weight.Bold)
    p.setFont(font)
    p.drawText(QRectF(-34, -9, 60, 24), Qt.AlignmentFlag.AlignCenter, marking)
    shade = QLinearGradient(-34, 0, 26, 0)
    for t, tone in ((0, "#64000000"), (.22, "#38ffffff"), (.50, "#00ffffff"),
                    (.90, "#47000000"), (1, "#20000000")):
        shade.setColorAt(t, QColor(tone))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(shade)
    p.drawRect(QRectF(-34, -30, 60, 63))


class FilmChoice(QAbstractButton):
    """An illustrated stock selector. A second click returns to preview only."""

    def __init__(self, item):
        super().__init__()
        self.key = item["id"]
        self.receiving = None
        self.caption, _, name = item["name"].partition(" · ")
        self.setText(name or self.caption)
        self.setToolTip(item["description"])
        self.setAccessibleName(item["name"])
        self.setAccessibleDescription(item["description"])
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(122)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self):
        return QSize(128, 176)

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def focusInEvent(self, event):
        # One Tab stop for the row. Left/right still browse without applying.
        for stock in self.parentWidget().findChildren(FilmChoice):
            stock.setFocusPolicy(Qt.FocusPolicy.StrongFocus if self is stock else Qt.FocusPolicy.ClickFocus)
        super().focusInEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if event.modifiers() == Qt.KeyboardModifier.NoModifier and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            row = self.parentWidget().layout()
            step = -1 if key == Qt.Key.Key_Left else 1
            row.itemAt((row.indexOf(self) + step) % row.count()).widget().setFocus()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.isChecked() if self.receiving is None else self.receiving
        hot = self.receiving is None and (self.underMouse() or self.hasFocus())
        if not self.isEnabled():
            p.setOpacity(.42)
        if hot or on:
            p.setPen(QPen(QColor("#aabaff" if on or self.hasFocus() else "#383b44"), 1.4))
            p.setBrush(QColor("#35446b" if self.receiving else "#252b3d" if on else "#202226"))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6, 6)
        p.save()
        space = self.height() - 62
        scale = min(1., space / 100)
        p.translate(self.width()/2-3, 6+space/2+(2 if self.isDown() else 0))
        p.scale(scale, scale)
        _canister(p, self.key)
        p.restore()
        font = QFont(self.font())
        font.setPixelSize(14)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        p.setPen(QColor("#c7d3ff" if on else "#f0f1f4"))
        p.drawText(QRectF(0, space, self.width(), 23), Qt.AlignmentFlag.AlignCenter, self.text())
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        p.setFont(font)
        p.setPen(QColor("#bac8fc" if on else "#abaeb6"))
        p.drawText(QRectF(0, space+23, self.width(), 22), Qt.AlignmentFlag.AlignCenter,
                   "松开试用" if self.receiving else self.caption)
        if on:
            p.setPen(QPen(QColor("#bac8ff"), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            if self.receiving:
                p.drawLine(QPointF(17, 10), QPointF(17, 21))
                p.drawLine(QPointF(12, 16), QPointF(17, 21))
                p.drawLine(QPointF(17, 21), QPointF(22, 16))
            else:
                p.drawLine(QPointF(12, 16), QPointF(16, 20))
                p.drawLine(QPointF(16, 20), QPointF(23, 12))
        p.end()


class WelcomePage(QWidget):
    """Advertise the action under the pointer without changing the selection."""
    def __init__(self):
        super().__init__()
        self.setObjectName("empty")
        self._message = None

    def guide_drop(self, pos, single_photo):
        if not self.isVisible() or not self.isEnabled():
            return None
        owner = self.window()
        if self._message is None:
            self._message = owner.start_film_status.text(), owner.start_apply.text()
        target = self.childAt(self.mapFrom(owner, pos)) if single_photo and owner.film_available else None
        preview = target is owner.start_apply
        if preview:
            target = next((b for b in owner.start_films.values() if b.isChecked()), None)
        if not isinstance(target, FilmChoice):
            target = None
        for button in owner.start_films.values():
            if button.receiving != (button is target):
                button.receiving = button is target
                button.update()
        if target:
            owner.start_apply.setText("松开试用   " + target.text())
            owner.start_film_status.setText("将应用到拖入的这张照片，可以调整强度或撤销。")
            return target.key
        if preview:
            owner.start_apply.setText("松开预览六款胶片")
            owner.start_film_status.setText("使用同一张原片比较六种效果。")
            return "preview"
        owner.start_apply.setText(self._message[1] if single_photo else "仅导入照片")
        hint = "   ·   拖到胶卷上可直接试用" if single_photo and owner.film_available else ""
        owner.start_film_status.setText("松开以导入，不应用胶片" + hint)
        return None

    def clear_drop(self):
        if self._message is not None:
            owner = self.window()
            owner.start_film_status.setText(self._message[0])
            owner.start_apply.setText(self._message[1])
            for button in owner.start_films.values():
                button.receiving = None
                button.update()
            self._message = None


def welcome(owner):
    root = WelcomePage()
    layout = QHBoxLayout(root)
    layout.setContentsMargins(32, 24, 32, 24)
    layout.setSpacing(0)
    layout.addStretch()
    panel, content = box("welcomeActions", True, gap=10)
    owner.start_layout = content
    owner.start_gaps = []
    def gap(distance):
        content.addSpacing(distance)
        owner.start_gaps.append((content.itemAt(content.count()-1), distance))
    panel.setFixedWidth(824)
    layout.addWidget(panel)
    layout.addStretch()
    content.addStretch()

    actions, row = box("actions", gap=10)
    row.addWidget(label("开始修片", "welcomeTitle"))
    row.addStretch()
    owner.start_import = button("导入照片", owner.open_dialog, "in", "primary", "导入照片  Ctrl+O")
    folders = button("导入文件夹", owner.open_folder, "folderadd", "normal", "导入文件夹  Ctrl+Shift+O")
    for action in (folders, owner.start_import):
        action.setFixedSize(146, 40)
        row.addWidget(action)
    content.addWidget(actions)
    projects, row = box("actions", gap=12)
    row.addWidget(label("拖入照片或文件夹即可开始。所有调整都在本机完成，原片保持不变。", "welcomeIntro"))
    row.addStretch()
    row.addWidget(button("打开项目", owner.open_studio_dialog, "open", tip="打开项目  Ctrl+Alt+O"))
    owner.recent_button = button("最近项目与恢复", owner.recent_menu, "history")
    row.addWidget(owner.recent_button)
    content.addWidget(projects)
    gap(25)
    content.addWidget(hline())
    gap(19)

    title, row = box("actions", gap=10)
    title.setFixedHeight(34)
    row.addWidget(label("胶片预设", "sectionTitle"))
    row.addStretch()
    clear = button("清除选择")
    row.addWidget(clear)
    content.addWidget(title)
    tray, row = box("stocks", gap=8)
    content.addWidget(tray)
    gap(8)
    footer, actions = box("actions", gap=16)
    description = label("", "count")
    description.setWordWrap(True)
    actions.addWidget(description, 1)
    apply = button("", style="normal")
    apply.setFixedSize(234, 38)
    actions.addWidget(apply)
    content.addWidget(footer)
    content.addStretch()
    owner.start_films = {}
    owner.start_film_bar = tray
    owner.start_film_status = description
    owner.start_apply = apply
    selected = None
    import_icon = owner.start_import.icon()
    plain_icon = icon("in", "#C3C6CF", 18)

    def role(action, primary):
        name = "primary" if primary else "normal"
        if action.objectName() != name:
            action.setObjectName(name)
            action.style().unpolish(action)
            action.style().polish(action)
            action.update()

    def choose(item=None):
        nonlocal selected
        selected = item["id"] if item else None
        for key, stock in owner.start_films.items():
            stock.setChecked(selected == key)
        clear.setVisible(item is not None)
        # Ordinary import can add a whole folder. The selected stock is
        # intentionally scoped to the single-photo action below the row.
        role(owner.start_import, item is None)
        role(apply, item is not None)
        owner.start_import.setIcon(plain_icon if item else import_icon)
        owner.start_import.setText("仅导入照片" if item else "导入照片")
        owner.start_import.setToolTip(owner.start_import.text() + "  Ctrl+O")
        owner.start_import.setAccessibleName(owner.start_import.toolTip())
        if item:
            description.setText(item["description"])
            apply.setText("导入并应用   " + owner.start_films[selected].text())
            apply.setToolTip("仅应用在新导入的这一张。可以调节强度或撤销。")
        else:
            description.setText("先选一款随照片导入，或用自己的照片比较六款效果。")
            apply.setText("选择照片预览六款胶片")
            apply.setToolTip("导入一张照片，用相同的原片预览六种冲印效果。")
        apply.setAccessibleName(apply.text())

    for item in catalog():
        stock = FilmChoice(item)
        if owner.start_films:
            stock.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        owner.start_films[item["id"]] = stock
        stock.clicked.connect(lambda checked, item=item: choose(item if checked else None))
        row.addWidget(stock, 1)
    if owner.start_films:
        root.setTabOrder(next(reversed(owner.start_films.values())), apply)
    clear.clicked.connect(lambda: choose())
    owner.canvas_stack.currentChanged.connect(
        lambda _: choose() if owner.canvas_stack.currentWidget() is not root else None)
    choose()
    apply.clicked.connect(lambda: owner.open_with_film(selected))

    def activate():
        target = root.focusWidget()
        if isinstance(target, QAbstractButton):
            target.click()

    for key, action in ((Qt.Key.Key_Return, activate), (Qt.Key.Key_Enter, activate),
                        (Qt.Key.Key_Escape, lambda: clear.click() if clear.isVisible() else None)):
        shortcut = QShortcut(QKeySequence(key), root)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(action)
    return root
