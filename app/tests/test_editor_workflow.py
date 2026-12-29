"""Workflow checks at the supported laptop size, including actual Qt events."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from qingying import film_presets, welcome
from qingying.ui import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(window, timeout=25):
    deadline = time.monotonic() + timeout
    while True:
        QApplication.processEvents()
        if not (window.active_job or window.jobs or window.needs_render or window.timer.isActive()
                or window.refine_timer.isActive() or window._auto_timer.isActive()):
            return
        assert time.monotonic() < deadline, (window.active_job, window.jobs)
        time.sleep(.005)


@pytest.fixture
def studio(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SILVERLAY_HOME", str(tmp_path / "studio"))
    errors = []
    window = MainWindow()
    window.error = errors.append
    window.resize(1060, 690)
    window.show()
    app.processEvents()
    try:
        yield window
    finally:
        settle(window)
        window._reset_workspace()
        window.close()
        app.processEvents()
        assert not errors


def click(button):
    assert button.isVisible() and button.isEnabled(), button.accessibleName()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def photo(tmp_path, name="a.png"):
    path = tmp_path / name
    Image.new("RGB", (210, 300), (65, 108, 142)).save(path)
    return str(path)


def test_empty_workspace_switches_examples_without_edits(studio):
    w = studio
    assert w.welcome.isVisible() and w.start_import.isVisible()
    assert all(b.isHidden() for b in (w.export_button, w.sidebar, w.tool_rail, w.strip, w.canvas_toolbar))
    assert tuple(w.start_films) == tuple(film_presets.PRESETS)
    sample = w.welcome.findChild(welcome.Sample)
    assert sample and not sample.views["portrait"].isNull()
    original = w.signature()
    for key, stock in w.start_films.items():
        click(stock)
        assert sample.active == key
        assert sample.views[key].size().toTuple() == (255, 383)
        assert stock.isChecked() and stock.text() in w.start_apply.text()
        assert stock.width() >= stock.fontMetrics().horizontalAdvance(stock.text())
    QTest.mousePress(w.start_original, Qt.MouseButton.LeftButton)
    assert sample.show_original
    QTest.mouseRelease(w.start_original, Qt.MouseButton.LeftButton)
    assert not sample.show_original and sample.active == key
    assert w.doc is None and not w.paths and w.signature() == original


def test_missing_examples_leave_all_six_offline_actions(app, tmp_path, monkeypatch):
    monkeypatch.setattr(welcome, "MEDIA", tmp_path)
    w = MainWindow()
    w.show()
    try:
        assert not w.welcome.findChild(welcome.Sample)
        assert w.start_import.isVisible()
        for stock in w.start_films.values():
            click(stock)
            assert stock.text() in w.start_apply.text()
    finally:
        w.close()


def test_welcome_film_is_scoped_to_one_verified_photo_and_is_undoable(studio, tmp_path, monkeypatch):
    w = studio
    w.film_available = True
    w._workspace_chrome()
    path = photo(tmp_path)
    click(w.start_films["gold_200"])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: ("", ""))
    click(w.start_apply)
    assert not w.paths
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: ([path], ""))
    click(w.start_import)
    settle(w)
    assert not w.params["film_enabled"]
    assert not w.welcome.isVisible() and w.sidebar.isVisible()
    w._reset_workspace()
    w.set_workspace(1)
    click(w.start_films["gold_200"])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (path, ""))
    click(w.start_apply)
    settle(w)
    assert w.direction_tab == "film" and film_presets.selected(w.params) == "gold_200"
    assert w.history_index == 1
    click(w.undo_button)
    assert not w.params["film_enabled"]
    click(w.redo_button)
    assert film_presets.selected(w.params) == "gold_200"
    w.open_paths([photo(tmp_path, "b.png")])
    settle(w)
    assert not w.params["film_enabled"]


def test_preview_only_import_opens_all_films_without_applying_one(studio, tmp_path, monkeypatch):
    w = studio
    path = photo(tmp_path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (path, ""))
    click(w.start_apply)
    settle(w)
    assert w.direction_tab == "film" and w.film_presets_box.isVisible()
    assert not w.params["film_enabled"] and w.history_index == 0


def test_failed_import_cannot_apply_a_stock_to_the_next_photo(studio, tmp_path, monkeypatch):
    w = studio
    bad = tmp_path / "failed.jpg"
    bad.write_bytes(b"invalid image")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(bad), ""))
    click(w.start_films["night_500t"])
    click(w.start_apply)
    settle(w)
    assert w.doc is None and str(bad) in w.thumbs.errors
    good = photo(tmp_path)
    w.open_paths([good])
    w.focus_path(good)
    settle(w)
    assert w.current_path == good and not w.params["film_enabled"]
