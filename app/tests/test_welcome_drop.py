"""A drop may reference the original file, never move it."""
from pathlib import Path

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qingying import film_presets
from tests.test_editor_workflow import app, click, photo, settle, studio

COPY = Qt.DropAction.CopyAction
MOVE = Qt.DropAction.MoveAction


def drag(window, target, files, *, cancel=False, reject=False, actions=COPY | MOVE):
    pos = target.mapTo(window, target.rect().center())
    data = QMimeData()
    data.setUrls([p if isinstance(p, QUrl) else QUrl.fromLocalFile(str(p)) for p in files])
    args = actions, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
    enter = QDragEnterEvent(QPoint(20, 90), *args)
    QApplication.sendEvent(window, enter)
    if reject:
        assert not enter.isAccepted()
        return
    assert enter.isAccepted() and enter.dropAction() == COPY
    over = QDragMoveEvent(pos, *args)
    QApplication.sendEvent(window, over)
    assert over.isAccepted() and over.dropAction() == COPY
    hovered = [b.text() for b in window.start_films.values() if b.receiving]
    cue = window.start_apply.text()
    if cancel:
        QApplication.sendEvent(window, QDragLeaveEvent())
    else:
        done = QDropEvent(QPointF(pos), *args)
        QApplication.sendEvent(window, done)
        assert done.isAccepted() and done.dropAction() == COPY
    assert all(b.receiving is None for b in window.start_films.values())
    return hovered, cue


def test_drop_hover_is_temporary_and_one_photo_uses_the_target_stock(studio, tmp_path):
    w = studio
    w.film_available = True
    w._workspace_chrome()
    w.resize(900, 420)
    QTest.qWait(40)
    path = photo(tmp_path)
    initial = Path(path).read_bytes()
    first, target = w.start_films["chrome_100"], w.start_films["gold_200"]
    click(first)
    before = w.start_apply.text(), w.start_film_status.text()
    shown, action = drag(w, target, [path], cancel=True)
    assert shown == [target.text()] and target.text() in action and first.text() not in action
    assert first.isChecked() and not w.paths
    assert (w.start_apply.text(), w.start_film_status.text()) == before
    drag(w, target, [path])
    settle(w)
    assert w.current_path == path and w.direction_tab == "film"
    assert w.history_index == 1 and film_presets.selected(w.params) == "gold_200"
    click(w.undo_button)
    settle(w)
    assert not w.params["film_enabled"] and w.history_index == 0
    click(w.redo_button)
    settle(w)
    assert film_presets.selected(w.params) == "gold_200" and Path(path).read_bytes() == initial


@pytest.mark.parametrize("selected", [None, "air_400h"])
def test_dropping_on_trial_action_matches_its_preview_or_apply_choice(studio, tmp_path, selected):
    w = studio
    w.film_available = True
    w._workspace_chrome()
    if selected:
        click(w.start_films[selected])
    path = photo(tmp_path)
    drag(w, w.start_apply, [path])
    settle(w)
    assert w.current_path == path and w.direction_tab == "film"
    assert film_presets.selected(w.params) == selected
    assert w.history_index == int(bool(selected))


def test_only_a_deliberate_single_local_photo_drop_can_start_a_trial(studio, tmp_path, monkeypatch):
    w = studio
    w.film_available = True
    w._workspace_chrome()
    a, b = photo(tmp_path), photo(tmp_path, "second.png")
    folder = tmp_path/"roll.JPG"
    folder.mkdir()
    url = QUrl("https://example.invalid/remote.jpg")
    stock = w.start_films["night_500t"]
    click(stock)
    opened = []
    monkeypatch.setattr(w, "open_paths", opened.append)
    drag(w, stock, [url], reject=True)
    drag(w, stock, [a], actions=MOVE, reject=True)
    assert not opened
    for paths in ([a, b], [folder], [a, url]):
        assert drag(w, stock, paths)[0] == []
    drag(w, w.start_import, [a])
    w.film_available = False
    w._workspace_chrome()
    drag(w, stock, [a])
    assert opened == [[a, b], [str(folder)], [a], [a], [a]]
    assert not w.paths and "不可用" in w.start_film_status.text()
