"""Workflow checks at the supported laptop size, including actual Qt events."""
import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from qingying import film_presets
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
        for pool in (window.pool, window.thumbnail_pool, window.thumbs.pool, window.recovery_pool):
            assert pool.waitForDone(30_000)
        app.processEvents()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        assert not errors


def click(button):
    assert button.isVisible() and button.isEnabled(), button.accessibleName()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def photo(tmp_path, name="a.png"):
    path = tmp_path / name
    Image.new("RGB", (210, 300), (65, 108, 142)).save(path)
    return str(path)


def portrait_fixture(path):
    """Existing licensed test plate, never a dependency of the startup UI."""
    from PySide6.QtGui import QImage

    asset = Path(__file__).resolve().parents[2] / "docs/media/portrait-window.jpg"
    if not asset.is_file():
        pytest.skip("Optional real portrait test fixture unavailable")
    assert QImage(str(asset)).copy(20, 12, 560, 840).save(str(path))


def test_empty_workspace_has_no_photos_and_choosing_a_stock_is_reversible(studio):
    from PySide6.QtWidgets import QLabel

    w = studio
    assert w.welcome.isVisible() and w.start_import.isVisible()
    assert all(b.isHidden() for b in (w.export_button, w.sidebar, w.tool_rail, w.strip, w.canvas_toolbar))
    assert tuple(w.start_films) == tuple(film_presets.PRESETS)
    assert all(label.pixmap().isNull() for label in w.welcome.findChildren(QLabel))
    original, preview = w.signature(), w.start_apply.text()
    for key, stock in w.start_films.items():
        click(stock)
        assert stock.isChecked() and stock.text() in w.start_apply.text()
        assert stock.width() >= stock.fontMetrics().horizontalAdvance(stock.text())
        assert sum(b.isChecked() for b in w.start_films.values()) == 1
    QTest.keyClick(stock, Qt.Key.Key_Return)
    assert not stock.isChecked() and w.start_apply.text() == preview
    assert w.doc is None and not w.paths and w.signature() == original


def test_welcome_film_controls_do_not_move_on_selection_or_need_external_images(studio):
    from PySide6.QtCore import QPoint

    w = studio
    stock = w.start_films["night_500t"]
    for size in ((1060, 690), (1366, 768), (1920, 1080), (2560, 1440), (1060, 1100)):
        w.resize(*size)
        QTest.qWait(35)
        origin = stock.mapTo(w, QPoint())
        for state in (True, False):
            click(stock)
            QTest.qWait(10)
            assert stock.isChecked() == state and stock.mapTo(w, QPoint()) == origin
            for widget in (stock, w.start_import, w.start_apply):
                assert widget.visibleRegion().boundingRect().height() == widget.height()
            assert w.doc is None


def test_home_keyboard_browses_one_row_and_distinguishes_trial_from_regular_import(studio, monkeypatch):
    w = studio
    w.film_available = True
    w._workspace_chrome()
    w.resize(960, 452)
    QTest.qWait(40)
    opened = []
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: (opened.append("normal") or [], ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (opened.append("trial") or "", ""))
    w.start_import.setFocus()
    QTest.keyClick(w.start_import, Qt.Key.Key_Return)
    assert opened == ["normal"]
    first, *_, last = w.start_films.values()
    first.setFocus()
    QTest.keyClick(first, Qt.Key.Key_Left)
    assert last.hasFocus() and not any(b.isChecked() for b in w.start_films.values())
    QTest.keyClick(last, Qt.Key.Key_Right)
    assert first.hasFocus()
    QTest.keyClick(first, Qt.Key.Key_Enter)
    assert first.isChecked() and w.start_apply.objectName() == "primary"
    assert w.start_import.text() == "仅导入照片" and w.start_import.objectName() == "normal"
    QTest.keyClick(first, Qt.Key.Key_Tab)
    assert w.start_apply.hasFocus()
    QTest.keyClick(w.start_apply, Qt.Key.Key_Return)
    assert opened == ["normal", "trial"] and first.isChecked() and w.doc is None
    QTest.keyClick(w.start_apply, Qt.Key.Key_Escape)
    assert not first.isChecked() and w.start_import.objectName() == "primary"
    assert w.start_apply.objectName() == "normal" and w.welcome.isVisible()


def test_missing_film_backend_explains_why_without_blocking_normal_import(studio):
    w = studio
    w.film_available = False
    w.film_backend_text = "component offline"
    w._workspace_chrome()
    assert not w.start_apply.isEnabled() and w.start_apply.toolTip() == w.film_backend_text
    assert not any(button.isEnabled() for button in w.start_films.values())
    assert "不可用" in w.start_film_status.text() and w.start_import.isEnabled()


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
    assert not any(b.isChecked() for b in w.start_films.values())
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


def test_single_and_group_strip_preferences_survive_workspace_switches(studio, tmp_path):
    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    assert w.filmstrip.isHidden() and w.show_strip.isVisible()
    before = w.canvas.image_rect().height()
    click(w.show_strip)
    assert w.filmstrip.isVisible() and w.canvas.image_rect().height() < before
    click(w.show_strip)
    w.open_paths([photo(tmp_path, "b.png")])
    settle(w)
    assert w.filmstrip.isVisible()
    click(w.show_strip)
    click(w.mode_buttons[0])
    assert not w.show_strip.isVisible()
    click(w.mode_buttons[1])
    assert w.filmstrip.isHidden()
    click(w.mode_buttons[2])
    assert w.filmstrip.isVisible()
    click(w.mode_buttons[1])
    assert w.filmstrip.isHidden()


def test_focus_view_is_reversible_without_changing_the_recipe_or_split(studio, tmp_path):
    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    original = w.signature()
    height = w.canvas.image_rect().height()
    click(w.focus_button)
    assert w.focus_view and w.exit_focus.isVisible() and not w.thumbnails_active
    assert all(b.isHidden() for b in (w.sidebar, w.strip, w.topbar))
    assert w.canvas.image_rect().height() > height
    QTest.keyClick(w.canvas, Qt.Key.Key_Y)
    assert w.canvas.compare
    QTest.keyClick(w.canvas, Qt.Key.Key_BracketRight)
    assert w.canvas.split == pytest.approx(.55)
    QTest.keyClick(w.canvas, Qt.Key.Key_Escape)
    assert not w.focus_view and w.canvas.compare
    assert w.sidebar.isVisible() and w.strip.isVisible() and w.filmstrip.isHidden()
    QTest.keyClick(w.canvas, Qt.Key.Key_F11)
    assert w.focus_view
    click(w.exit_focus)
    assert not w.focus_view and w.signature() == original
    QTest.keyClick(w.canvas, Qt.Key.Key_F11)
    w.activate_tool(3)
    assert not w.focus_view and w.sidebar.isVisible() and w.canvas.tool == "heal"


def test_zoomed_split_stays_reachable_and_masks_only_appear_on_the_edit(app):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage
    from qingying.canvas import PhotoCanvas

    canvas = PhotoCanvas()
    canvas.resize(800, 500)
    canvas.show()
    app.processEvents()
    frames = []
    for colour in ("red", "green", "blue"):
        frame = QImage(1200, 800, QImage.Format.Format_RGB888)
        frame.fill(QColor(colour))
        frames.append(frame)
    try:
        canvas.set_images(frames[0], frames[1], (1200, 800), overlay=frames[2])
        canvas.show_mask = canvas.compare = True
        canvas.set_zoom(2.)
        QTest.mousePress(canvas, Qt.MouseButton.MiddleButton, pos=QPoint(380, 100))
        QTest.mouseMove(canvas, QPoint(-300, 100))
        QTest.mouseRelease(canvas, Qt.MouseButton.MiddleButton, pos=QPoint(-300, 100))
        rect = canvas.image_rect()
        divider = round(rect.x()+rect.width()*canvas.split)
        assert 12 <= divider <= canvas.width()-12
        QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(divider, 100))
        assert rect.x()+rect.width()*canvas.split == pytest.approx(400.)
        assert canvas.zoom_scale == 2.
        view = canvas.grab().toImage()
        assert view.pixelColor(200, 150) == QColor("red")
        assert view.pixelColor(600, 150) == QColor("blue")
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(400, 250))
        QTest.mouseMove(canvas, QPoint(320, 250))
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(320, 250))
        assert rect.x()+rect.width()*canvas.split == pytest.approx(320.)
    finally:
        canvas.close()


def test_temporarily_showing_the_original_cannot_paint_over_hidden_edits(app):
    from PySide6.QtGui import QImage
    from qingying.canvas import PhotoCanvas

    canvas = PhotoCanvas()
    frame = QImage(500, 500, QImage.Format.Format_RGB888)
    frame.fill(Qt.GlobalColor.gray)
    canvas.set_images(frame, frame, (500, 500))
    canvas.tool = "add"
    edits = []
    canvas.stroke_finished.connect(edits.append)
    canvas.original = True
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton)
    assert not edits
    canvas.original = False
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton)
    assert len(edits) == 1
    canvas.close()


def test_small_screen_can_adjust_a_portrait_and_see_the_scope_without_scrolling(studio, tmp_path):
    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    w.open_paths([str(source)])
    settle(w)
    if w.analysis_error:
        pytest.skip("Local face model unavailable: " + w.analysis_error)
    assert w.portrait.get("face") and w.film_gallery.isVisible()
    panel = w.tabs.currentWidget()
    for width, height in ((1097, 523), (960, 452), (900, 420), (930, 440), (960, 452)):
        w.resize(width, height)
        QTest.qWait(60)
        assert not panel.horizontalScrollBar().maximum()
        for widget in (*w.collections.values(), w.enlarge, w.balanced_strength, w.auto_shape, w.balanced_button):
            fully_visible(widget)
        for tile in w.tiles:
            assert tile.height() >= 40
            fully_visible(tile)
        panel.ensureWidgetVisible(w.film_gallery, 0, 1)
        fully_visible(w.film_gallery)
        panel.verticalScrollBar().setValue(0)
    for width, height in ((1060, 690), (1366, 720), (1600, 900)):
        w.resize(width, height)
        QTest.qWait(50)
        assert not panel.horizontalScrollBar().maximum()
        assert not panel.verticalScrollBar().maximum()
        for widget in (*w.tiles, w.balanced_strength, w.auto_shape, w.balanced_button):
            assert widget.visibleRegion().boundingRect().height() == widget.height()
    w.resize(1060, 690)
    click(w.more_options)
    QTest.qWait(40)
    assert w.auto_group.isVisible() and w.tiles_area.isHidden()
    assert not panel.verticalScrollBar().maximum()
    click(w.histogram_button)
    panel.verticalScrollBar().setValue(panel.verticalScrollBar().maximum())
    for widget in (w.auto_shape, w.balanced_strength, w.balanced_button):
        assert widget.visibleRegion().boundingRect().height() == widget.height()
    click(w.histogram_button)
    click(w.more_options)
    click(w.film_gallery)
    QTest.qWait(60)
    assert w.person_bar.isHidden() and w.smart_film_strength.isVisible()
    assert not panel.verticalScrollBar().maximum()
    assert not w.card_lists["film"].verticalScrollBar().maximum()
    assert not w.film_off.isEnabled()
    click(w.dir_actions["full"])
    assert w.person_bar.isVisible() and w.tiles_area.isVisible()


def test_analysis_does_not_advertise_a_fallback_look_before_the_first_result(studio, tmp_path, monkeypatch):
    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    with monkeypatch.context() as paused:
        paused.setattr(w, "_queue_directions", w._dir_timer.stop)
        w.open_paths([str(source)])
        settle(w)
        if w.analysis_error:
            pytest.skip("Local face model unavailable: " + w.analysis_error)
        assert not w._suggestion and w._style_available
        assert "正在分析" in w.dir_description.text() and "待应用" not in w.dir_status.text()
        assert not any(t.preview_only or t.isChecked() for t in w.tiles)
    w._queue_directions()
    deadline = time.monotonic()+20
    while not w._suggestion:
        QApplication.processEvents()
        time.sleep(.005)
        assert time.monotonic() < deadline, (w._directions_visible(), w._dir_job, w._dir_errors)
    assert [t.identity for t in w.tiles if t.preview_only] == [w._suggestion["id"]]
    assert w._suggestion["name"] in w.dir_description.text()
    assert not any(t.isChecked() for t in w.tiles) and w.history_index == 0


def test_portrait_preview_finishing_during_export_preserves_the_applied_selection(studio, tmp_path):
    from threading import Event

    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    w.open_paths([str(source)])
    settle(w)
    if w.analysis_error:
        pytest.skip("Local face model unavailable: " + w.analysis_error)
    click(w.collections["women"])
    tile = w.tiles[2]
    click(tile)
    settle(w)
    assert tile.isChecked() and w._auto_current()
    applied = w._choices()
    assert applied == w._last_auto[4] and applied["shape"] > 0 and applied["include_face"]
    edited = w.signature()
    release = Event()
    w.queue_job("export", lambda: release.wait(5), lambda _: None, "正在导出")
    try:
        assert w.locked() and not w.sidebar.isEnabled()
        # A thumbnail job and the delivery worker can finish in either order.
        w._apply_direction_cache()
        assert tile.isChecked() and w._choices() == applied
        assert "已应用" in w.dir_status.text()
    finally:
        release.set()
        settle(w)
    assert tile.isChecked() and w.signature() == edited and w.history_index == 1
    assert w.balanced_button.text() == "分项微调"


def test_browsing_another_style_collection_and_inspecting_a_guarded_setting_never_edits(studio, tmp_path):
    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    w.open_paths([str(source)])
    settle(w)
    if w.analysis_error:
        pytest.skip("Local face model unavailable: " + w.analysis_error)
    choices, original = w._choices(), w.signature()
    recommended = [t.identity for t in w.tiles]
    assert all(b.accessibleName() == b.text() for b in w.collections.values())
    assert len({b.accessibleName() for b in w.collections.values()}) == 3
    other = "women" if w._style_route.family == "men" else "men"
    click(w.collections[other])
    assert [t.identity for t in w.tiles] != recommended
    assert w.balanced_button.text() == "返回推荐"
    click(w.more_options)
    assert w.tiles_area.isHidden()
    click(w.balanced_button)
    assert w.tiles_area.isVisible() and w.collections["default"].isChecked()
    assert w.balanced_button.text() == "应用推荐"
    assert [t.identity for t in w.tiles] == recommended
    assert w.signature() == original and w.history_index == 0 and w._choices() == choices

    click(w.balanced_button)
    settle(w)
    # Exercise the presentation independently of changes to pose thresholds.
    report = w.last_report[w.current_path]
    report["measurements"].update(portrait_available=True, shape_ok=False, width_proxy=178, cut_face=True)
    w.update_report()
    assert w.auto_shape.isHidden() and w.shape_notice.isVisible()
    assert "保留原比例" in w.shape_reason.text() and "保留原比例" not in w.auto_report.text()
    edited, applied = w.signature(), w._choices()
    assert edited != original and applied["shape"] == choices["shape"] > 0
    click(w.shape_setting)
    assert w.auto_shape.isVisible() and w.shape_notice.isHidden()
    assert "保留原比例" in w.auto_report.text()
    assert w.signature() == edited and w.history_index == 1 and w._choices() == applied
    click(w.undo_button)
    settle(w)
    assert w.signature() == original and w.auto_shape.isVisible() and w.shape_notice.isHidden()
    click(w.redo_button)
    settle(w)
    assert w.shape_notice.isVisible() and w.signature() == edited


def test_tall_contact_sheet_keeps_the_same_edit_and_promotes_the_existing_previews(studio, tmp_path):
    from PySide6.QtCore import QPoint

    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    w.open_paths([str(source)])
    settle(w)
    if w.analysis_error:
        pytest.skip("Local face model unavailable: " + w.analysis_error)
    assert not w.recommend_button.isVisible() and w.balanced_button.isVisible()
    click(w.balanced_button)
    settle(w)
    panel = w.tabs.currentWidget()
    snapshot = w.signature(), w.history_index
    tiles = list(w.tiles)
    selected = [b.identity for b in tiles if b.isChecked()]
    initial_y = w.balanced_button.mapTo(w, QPoint()).y()
    for size in ((1920, 1080), (2560, 1440), (1060, 690)):
        w.resize(*size)
        QTest.qWait(65)
        tall = size[1] >= 1000
        assert tiles == w.tiles and selected == [b.identity for b in tiles if b.isChecked()]
        assert (tiles[2].y() > tiles[0].y()) == tall
        assert not panel.verticalScrollBar().maximum() and not panel.horizontalScrollBar().maximum()
        gap = w.balanced_strength.mapTo(w, QPoint()).y()-w.auto_report.mapTo(w, QPoint()).y()-w.auto_report.height()
        assert 0 <= gap <= 44
        if not tall:
            assert abs(w.balanced_button.mapTo(w, QPoint()).y()-initial_y) < 4
    click(w.more_options)
    assert w.tiles_area.isHidden()
    w.resize(1920, 1080)
    QTest.qWait(70)
    assert w.auto_group.isVisible() and w.tiles_area.isVisible()
    assert w._dir_timer.isActive() or w._dir_job is not None or w._dir_requests
    click(w.more_options)
    click(w.film_gallery)
    cards = w.card_lists["film"]
    for size in ((1920, 1080), (2560, 1440), (1060, 690)):
        w.resize(*size)
        QTest.qWait(60)
        assert all(cards.viewport().rect().contains(cards.visualItemRect(cards.item(i))) for i in range(6))
        assert (cards.gridSize().width() > 128) == (size[1] >= 1000)
        assert w.smart_film_strength.visibleRegion().boundingRect().height() == w.smart_film_strength.height()
    assert (w.signature(), w.history_index) == snapshot


@pytest.mark.parametrize("missing", [False, True])
def test_scene_and_model_fallbacks_can_reach_the_real_exposure_control(studio, tmp_path, monkeypatch, missing):
    from qingying import batch
    from PySide6.QtWidgets import QPushButton

    def detect(_):
        if missing:
            raise RuntimeError("model unavailable")
        return []

    w = studio
    monkeypatch.setattr(batch, "_detect", detect)
    w.open_paths([photo(tmp_path)])
    settle(w)
    assert w.photo_actions.isVisible() and w.just_person.isHidden()
    assert ("不可用" in w.dir_empty.text()) == missing
    assert not w.auto_shape.isVisible() and w.film_gallery.isVisible()
    shortcut = next(b for b in w.photo_actions.findChildren(QPushButton) if "曝光" in b.text())
    click(shortcut)
    QTest.qWait(50)
    assert w.tabs.currentIndex() == 3 and w.controls["exposure"].number.hasFocus()
    assert w.history_index == 0


def test_releasing_strength_before_switch_applies_once_and_blocks_stale_export(studio, tmp_path, monkeypatch):
    from threading import Event

    from qingying import batch

    release = Event()
    applied = []

    def adjust(doc, params, state, faces, **options):
        amount = options["strength"]
        applied.append(amount)
        if amount != 92:
            assert release.wait(5)
        patch = {"exposure": amount / 100}
        return {**params, **patch}, state, {"patch": patch}

    monkeypatch.setattr(batch, "auto_pair", adjust)
    monkeypatch.setattr(batch, "_detect", lambda _: [])
    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    click(w.balanced_button)
    settle(w)
    assert w.params["exposure"] == .92
    track = w.balanced_strength.slider
    track.setSliderDown(True)
    track.setValue(80)
    track.setValue(55)
    assert applied == [92]
    track.setSliderDown(False)
    try:
        assert w.locked() and not w.export_button.isEnabled() and not w.save_button.isEnabled()
        assert not w.balanced_strength.isEnabled()
        click(w.dir_actions["filter"])
        click(w.dir_actions["film"])
    finally:
        release.set()
    settle(w)
    assert applied == [92, 55]
    assert w.params["exposure"] == .55 and w.history_index == 2
    assert w.direction_tab == "film" and w.export_button.isEnabled()
    assert w._last_auto[4]["strength"] == 55
    click(w.dir_actions["full"])
    assert w.balanced_strength.number.value() == 55 and w._auto_current()
    # Return commits the precise typed value before a subsequent switch.
    box = w.balanced_strength.number
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, "43")
    QTest.keyClick(box, Qt.Key.Key_Return)
    click(w.dir_actions["film"])
    settle(w)
    assert applied == [92, 55, 43] and w.params["exposure"] == .43
    assert w.direction_tab == "film" and w.history_index == 3


def test_history_restores_portrait_strength_scope_and_report_across_photos(studio, tmp_path):
    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    w.open_paths([str(source)])
    settle(w)
    if w.analysis_error:
        pytest.skip("Local face model unavailable: " + w.analysis_error)
    assert w.portrait["face"]
    click(w.balanced_button)
    settle(w)
    first = w.snapshot()
    track = w.balanced_strength.slider
    track.setSliderDown(True)
    track.setValue(55)
    track.setSliderDown(False)
    settle(w)
    second = w.snapshot()
    report = w.last_report[str(source)]
    assert first != second
    click(w.just_person)
    settle(w)
    third = w.snapshot()
    assert second != third and not w._last_auto[4]["include_light"]
    click(w.undo_button)
    settle(w)
    assert w.snapshot() == second and w._auto_current()
    assert not w.just_person.isChecked() and w.last_report[str(source)] == report
    assert w._last_auto[4] == w._choices()
    assert "整体力度 55" in w.undo_button.toolTip()
    assert "仅人像" in w.redo_button.accessibleName()
    click(w.undo_button)
    settle(w)
    assert w.snapshot() == first and track.value() == 92
    assert w._last_auto[4] == w._choices()
    assert "整体力度 55" in w.redo_button.toolTip()
    click(w.redo_button)
    settle(w)
    assert w.snapshot() == second and track.value() == 55 and w._auto_current()
    click(w.redo_button)
    settle(w)
    assert w.snapshot() == third and w.just_person.isChecked()
    assert w._last_auto[4] == w._choices()
    click(w.undo_button)
    settle(w)
    w._apply_film_preset("portrait_portra")
    settle(w)
    assert w._auto_current() and not w.redo_button.isEnabled()
    with_film = w.snapshot()
    other = photo(tmp_path, "other.png")
    w.open_paths([other])
    settle(w)
    w.focus_path(other)
    settle(w)
    assert not w._auto_current()
    w.balanced_strength.set_value(29)
    w.focus_path(str(source))
    settle(w)
    assert w.snapshot() == with_film and track.value() == 55
    assert w._auto_current() and w._last_auto[4] == w._choices()
    assert w.balanced_button.text() == "分项微调"
    click(w.dir_reset)
    settle(w)
    assert not w._auto_current() and w.params["film_enabled"]
    assert w.params["skin_smooth"] == 0
    click(w.undo_button)
    settle(w)
    assert w.snapshot() == with_film and w._auto_current()
    assert w.last_report[str(source)] == report
    w._reset_workspace()
    assert not w._direction_history


def test_failed_analysis_keeps_the_last_confirmed_edit_and_finishes_navigation(studio, tmp_path, monkeypatch):
    from qingying import batch

    def attempt(doc, params, state, faces, **options):
        if options["strength"] == 28:
            raise ValueError("analysis unavailable")
        patch = {"exposure": .92}
        return {**params, **patch}, state, {"patch": patch}

    monkeypatch.setattr(batch, "_detect", lambda _: [])
    monkeypatch.setattr(batch, "auto_pair", attempt)
    w = studio
    errors = []
    w.error = errors.append
    w.open_paths([photo(tmp_path)])
    settle(w)
    click(w.balanced_button)
    settle(w)
    first = w.snapshot()
    slider = w.balanced_strength.slider
    slider.setSliderDown(True)
    slider.setValue(28)
    slider.setSliderDown(False)
    click(w.dir_actions["film"])
    settle(w)
    assert errors == ["analysis unavailable"]
    assert w.direction_tab == "film" and w.export_button.isEnabled()
    click(w.dir_actions["full"])
    assert slider.value() == 92 and w._auto_current()
    assert w.snapshot() == first and w.history_index == 1


def test_automatic_drag_is_only_a_paint_overlay_until_release(studio, tmp_path, monkeypatch):
    from qingying import batch
    from tests.test_library_review import wait_for

    def adjust(doc, params, state, faces, **options):
        patch = {"exposure": options["strength"] / 100}
        return {**params, **patch}, state, {"patch": patch}

    monkeypatch.setattr(batch, "auto_pair", adjust)
    monkeypatch.setattr(batch, "_detect", lambda _: [])
    app = QApplication.instance()
    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    slider = w.balanced_strength.slider
    # Before first application, the control configures the preset cards.
    slider.setSliderDown(True)
    slider.setValue(81)
    slider.setSliderDown(False)
    settle(w)
    assert w.canvas.interaction is None and w.history_index == 0
    click(w.balanced_button)
    settle(w)
    precise, snapshot, revision = w.canvas.source_after, w.snapshot(), w.revision
    slider.setSliderDown(True)
    try:
        slider.setValue(48)
        wait_for(app, lambda: w.canvas.interaction is not None)
        first = w.canvas.interaction
        assert first.image != w.canvas.after and "松开" in w.preview_marker.text()
        assert not w.canvas.edit_ready and w.canvas.source_after is precise
        slider.setValue(25)
        wait_for(app, lambda: w.canvas.interaction is not first)
        assert w.canvas.interaction.image != first.image
        assert w.snapshot() == snapshot and w.history_index == 1
        assert w._last_auto[4]["strength"] == 81 and w.display_revision == w.revision == revision
    finally:
        slider.setSliderDown(False)
    settle(w)
    assert w.canvas.interaction is None and w.canvas.edit_ready
    assert not w.preview_marker.text() and w.history_index == 2
    assert w.params["exposure"] == .25 and w._last_auto[4]["strength"] == 25
    click(w.undo_button)
    settle(w)
    assert w.snapshot() == snapshot and w.canvas.source_after == precise and slider.value() == 81


def test_a_late_portrait_preview_is_discarded_while_the_last_value_commits(studio, tmp_path, monkeypatch):
    from threading import Event
    from qingying import batch
    from qingying.live_preview import DragFeedback
    from tests.test_library_review import wait_for

    gate = Event()
    entered = Event()
    w = studio
    app = QApplication.instance()
    published = []
    render = DragFeedback.portrait
    show = w.canvas.set_feedback

    def adjust(doc, params, state, faces, **options):
        patch = {"exposure": options["strength"] / 100}
        return {**params, **patch}, state, {"patch": patch}

    def delayed(self, params, state, profile, clipping, cancel, precise):
        result = render(self, params, state, profile, clipping, lambda: False, precise)
        assert result is not None
        entered.set()
        assert gate.wait(8)
        return result

    def record(patch):
        if patch is not None:
            published.append(patch)
        show(patch)

    monkeypatch.setattr(batch, "auto_pair", adjust)
    monkeypatch.setattr(batch, "_detect", lambda _: [])
    monkeypatch.setattr(DragFeedback, "portrait", delayed)
    monkeypatch.setattr(w.canvas, "set_feedback", record)
    w.open_paths([photo(tmp_path)])
    settle(w)
    click(w.balanced_button)
    settle(w)
    slider = w.balanced_strength.slider
    slider.setSliderDown(True)
    try:
        slider.setValue(44)
        wait_for(app, entered.is_set)
        slider.setValue(63)
        slider.setSliderDown(False)
        assert w.locked() and not w.export_button.isEnabled()
        click(w.dir_actions["film"])
    finally:
        gate.set()
        slider.setSliderDown(False)
    settle(w)
    assert not published and not w.preview_marker.text() and w.canvas.interaction is None
    assert w.direction_tab == "film" and w.params["exposure"] == .63
    assert w.history_index == 2 and w.canvas.edit_ready and w.export_button.isEnabled()


@pytest.mark.parametrize("failure", [False, True])
def test_analysis_preempts_a_render_and_still_finishes_the_confirmed_edit(studio, tmp_path, monkeypatch, failure):
    from threading import Event
    from qingying import batch, ui
    from tests.test_library_review import wait_for

    w = studio
    monkeypatch.setattr(batch, "_detect", lambda _: [])
    w.open_paths([photo(tmp_path)])
    settle(w)
    errors, steps = [], []
    w.error = errors.append
    release, entered = Event(), Event()
    render = ui.render_with_alpha

    def delayed(doc, params, *args, **kwargs):
        if doc is w.preview or doc is w.doc:
            steps.append(params["exposure"])
            if not entered.is_set():
                entered.set()
                assert release.wait(8)
                if kwargs["cancel_check"]():
                    steps.append("cancelled")
                    raise ui.RenderCancelled()
        return render(doc, params, *args, **kwargs)

    def analyze(doc, params, state, faces, **options):
        steps.append("analysis")
        if failure:
            raise ValueError("analysis unavailable")
        patch = {"exposure": .92}
        return {**params, **patch}, state, {"patch": patch}

    monkeypatch.setattr(ui, "render_with_alpha", delayed)
    monkeypatch.setattr(batch, "auto_pair", analyze)
    w.params["exposure"] = .25
    w.request_render()
    try:
        wait_for(QApplication.instance(), entered.is_set)
        w.apply_auto()
        assert w.locked() and w.jobs[0][0] == "analysis"
    finally:
        release.set()
    settle(w)
    expected = .25 if failure else .92
    assert steps == [.25, "cancelled", "analysis", expected]
    assert errors == (["analysis unavailable"] if failure else [])
    assert w.display_revision == w.revision and w.canvas.edit_ready
    assert w.params["exposure"] == w.canvas.precise_origin[1]["exposure"] == expected


@pytest.mark.parametrize("fail_proof", [False, True])
def test_automatic_proof_is_display_only_and_always_refines(studio, tmp_path, monkeypatch, fail_proof):
    import numpy as np
    from qingying import batch, ui

    w = studio
    monkeypatch.setattr(batch, "_detect", lambda _: [])
    path = tmp_path / "large.png"
    Image.new("RGB", (1920, 1080), (72, 107, 120)).save(path)
    w.open_paths([str(path)])
    settle(w)
    original = w.canvas.source_after
    steps, displayed = [], []

    def analyze(doc, params, state, faces, **options):
        return {**params, "exposure": .8}, state, {"patch": {"hair_silk": 65.}}

    def render(doc, params, **kwargs):
        assert getattr(doc, "_hair_proof", False) == (doc.width == 704)
        steps.append(doc.width)
        if doc.width == 704 and fail_proof:
            raise MemoryError("optional proof unavailable")
        return np.full((doc.height, doc.width, 3), .42, np.float32), None

    def show(patch):
        if patch is not None:
            displayed.append((patch.image.width(), w.canvas.source_after is original,
                              w.canvas.edit_ready))
        feedback(patch)

    feedback = w.canvas.set_feedback
    monkeypatch.setattr(w.canvas, "set_feedback", show)
    monkeypatch.setattr(batch, "auto_pair", analyze)
    monkeypatch.setattr(ui, "render_with_alpha", render)
    w.apply_auto()
    settle(w)
    assert steps == [704, 1800]
    assert displayed == ([] if fail_proof else [(704, True, False)])
    assert w.canvas.interaction is None and w.canvas.edit_ready
    assert w.display_revision == w.revision and w.canvas.source_after.width() == 1800
    assert w.canvas.precise_origin[3] is w.preview


def test_direction_tiles_yield_to_main_preview_and_resume_afterwards(studio, tmp_path, monkeypatch):
    from threading import Event
    from qingying import batch, direction_ui, engine
    from tests.test_library_review import wait_for

    w = studio
    app = QApplication.instance()
    monkeypatch.setattr(batch, "_detect", lambda _: [])
    w.open_paths([photo(tmp_path)])
    settle(w)
    # Isolate the direction worker from face detection and card layout.
    monkeypatch.setattr(w, "_directions_visible", lambda: True)
    monkeypatch.setattr(w, "_apply_direction_cache", lambda: None)
    w._dir_context = "probe"
    w._dir_dirty = False
    w._dir_baseline = ({}, {"face": {"bbox": [.25, .25, .5, .5]}})
    key = (w._dir_context, 0)
    w._dir_requests = [(key, {})]
    w.thumbnails_active = True
    started, release = Event(), Event()
    steps = []

    def example(doc, source, cache, baseline, faces, options, profile, cancel, **kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(8)
            if cancel():
                steps.append("cancelled")
                raise engine.RenderCancelled()
        steps.append("finished")
        return ("tile", None)

    monkeypatch.setattr(direction_ui, "_example", example)
    w._start_directions()
    try:
        wait_for(app, started.is_set)
        # Keep the same tile generation. Only main work should preempt it.
        w.needs_render = True
        release.set()
        wait_for(app, lambda: w._dir_job is None)
        assert steps == ["cancelled"] and key not in w._dir_errors
        w._start_directions()
        assert w._dir_job is None and w._dir_timer.isActive()
    finally:
        release.set()
        w.needs_render = False
    wait_for(app, lambda: key in w._dir_cache)
    assert steps == ["cancelled", "finished"] and w._dir_cache[key] == ("tile", None)


def test_compact_controls_preserve_scroll_focus_precision_and_history(studio, tmp_path):
    from PySide6.QtCore import QPoint
    from qingying.ui import Adjustment

    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    assert w.density_button.isHidden()
    click(w.nav_buttons[3])
    panel = w.tabs.currentWidget()
    QTest.qWait(60)
    track = w.controls["exposure"]
    assert w.density_button.isChecked() and track.compact and track.slider.width() >= 100
    assert track.label.width() >= track.label.fontMetrics().horizontalAdvance(track.label.text())
    assert panel.horizontalScrollBar().maximum() == 0
    initial = w.signature()
    track.number.setFocus()
    track.number.selectAll()
    QTest.keyClicks(track.number, "-0.25")
    QTest.keyClick(track.number, Qt.Key.Key_Return)
    settle(w)
    assert w.params["exposure"] == -.25 and w.history_index == 1
    vertical = panel.verticalScrollBar()
    short, width = vertical.maximum(), track.slider.width()
    vertical.setValue(short//2)
    QTest.qWait(30)
    visible = [a for a in panel.findChildren(Adjustment) if a.isVisible() and not a.visibleRegion().isEmpty()]
    y = lambda a: a.mapTo(panel.viewport(), QPoint()).y()
    first = min(visible, key=y)
    offset = y(first)
    click(w.density_button)
    QTest.qWait(60)
    assert not track.compact and track.slider.width() > width+80
    assert vertical.maximum() > short and abs(y(first)-offset) < 5
    assert track.number.value() == -.25 and w.history_index == 1
    click(w.nav_buttons[0])
    assert not w.controls["skin_smooth"].compact
    click(w.density_button)
    assert w.controls["skin_smooth"].compact
    click(w.nav_buttons[3])
    assert track.compact
    click(w.undo_button)
    settle(w)
    assert w.signature() == initial and w.history_index == 0
    click(w.nav_buttons[2])
    assert w.density_button.isHidden() and not w.smart_film_strength.compact


def test_paired_trims_and_long_names_remain_accessible_at_both_densities(studio, tmp_path):
    from qingying.ui import Adjustment

    w = studio
    source = tmp_path / "portrait.png"
    portrait_fixture(source)
    w.open_paths([str(source)])
    settle(w)
    if w.analysis_error:
        pytest.skip("Local face model unavailable: " + w.analysis_error)
    click(w.nav_buttons[5])
    key, button = next((k, b) for k, b in w.trim_buttons.items() if b.isVisible())
    click(button)
    panel = w.tabs.currentWidget()
    for _ in range(3):
        QTest.qWait(50)
        trim = w.controls[key]
        assert trim.isVisible() and not trim.compact
        assert panel.horizontalScrollBar().maximum() == 0
        for control in panel.findChildren(Adjustment):
            if control.isVisible():
                assert control.slider.width() > 75
                assert control.label.width()+1 >= control.label.fontMetrics().horizontalAdvance(control.label.text())
        click(w.density_button)
    assert w.history_index == 0


def fully_visible(widget):
    assert widget.isVisible() and not widget.size().isEmpty(), widget.accessibleName()
    region = widget.visibleRegion().boundingRect()
    assert region.size() == widget.size(), (widget.accessibleName(), region, widget.size())


def test_short_work_area_keeps_photos_controls_and_scroll_targets_accessible(studio, tmp_path):
    from PySide6.QtWidgets import QToolButton

    w = studio
    for width, height in ((1097, 523), (960, 452), (900, 420)):
        w.resize(width, height)
        QTest.qWait(30)
        assert w.size().toTuple() == (width, height)
        for widget in (w.start_import, w.start_apply, *w.start_films.values()):
            fully_visible(widget)
    w.open_paths([photo(tmp_path)])
    settle(w)
    w.open_paths([photo(tmp_path, "b.png")])
    settle(w)
    click(w.select_button)
    assert w.sync_button.isEnabled() and "1" in w.sync_button.text()
    history = next(b for b in w.tool_rail.findChildren(QToolButton) if b.text() == "历史")
    for size in ((1097, 523), (960, 452), (900, 420), (1060, 690), (960, 452)):
        w.resize(*size)
        QTest.qWait(45)
        short = size[1] < 650
        assert w.size().toTuple() == size
        assert w.filmstrip.isVisible() != short
        assert w.tools_more.isVisible() == (size[0] < 1050)
        assert w.toolbar_tools["grid"].isVisible() != w.tools_more.isVisible()
        host = w.inspector_heading if short else w.sidebar.layout()
        assert host.indexOf(w.inspector_foot) >= 0
        assert "1" in w.sync_button.text() and w.sync_button.isEnabled()
        assert w.more_options.parent() == (w.action_row if short else w.controls_row)
        assert w.film_quick.parent() == (w.direction_area if short else w.direction_footer)
        for widget in (w.nav_buttons[7], w.dir_actions["film"], w.undo_button, w.redo_button,
                       w.before_button, w.compare_button, w.preset_button, w.sync_button,
                       w.balanced_strength, w.balanced_button, w.more_options, w.batch_auto_button,
                       w.export_button, w.show_strip):
            fully_visible(widget)
        click(w.more_options)
        QTest.qWait(25)
        assert w.auto_group.isVisible()
        panel = w.tabs.currentWidget()
        assert panel.horizontalScrollBar().maximum() == 0
        panel.ensureWidgetVisible(w.auto_checks["include_detail"], 0, 2)
        fully_visible(w.auto_checks["include_detail"])
        fully_visible(w.more_options)
        click(w.more_options)
        click(w.dir_actions["film"])
        QTest.qWait(40)
        assert w.smart_film_strength.compact == short
        assert panel.verticalScrollBar().maximum() == 0
        for control in (w.smart_film_strength, w.film_review, w.film_details, w.film_off, w.thumbnail_status):
            fully_visible(control)
        assert panel.horizontalScrollBar().maximum() == 0
        click(w.dir_actions["full"])
        # Returning from History used to leave the film and portrait tools offscreen.
        w.tool_rail.ensureWidgetVisible(history, 0, 2)
        assert not w.tool_rail.verticalScrollBar().maximum()
        assert len(w.tool_rail.buttons) == 11
        for tool in w.tool_rail.buttons:
            fully_visible(tool)
            assert tool.height() >= 28 and tool.text()
            if short:
                assert tool.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
                assert tool.width() >= tool.iconSize().width()+tool.fontMetrics().horizontalAdvance(tool.text())+5
            else:
                assert tool.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextUnderIcon
        w.tabs.setCurrentIndex(3)
        w.tabs.setCurrentIndex(2)
        QTest.qWait(30)
        fully_visible(w.nav_buttons[2])
    # Explicit filmstrip choices survive moving between small and large displays.
    click(w.show_strip)
    assert w.filmstrip.isVisible()
    w.resize(1920, 1080)
    w.resize(960, 452)
    QTest.qWait(50)
    assert w.filmstrip.isVisible()
    click(w.mode_buttons[0])
    w.gallery_tools.ensureWidgetVisible(w.xmp_button, 0, 2)
    QTest.qWait(30)
    fully_visible(w.xmp_button)
    assert w.gallery_tools.horizontalScrollBar().maximum() == 0


def test_narrow_toolbar_menu_forwards_actions_and_checked_state(studio, tmp_path):
    w = studio
    w.resize(960, 452)
    w.open_paths([photo(tmp_path)])
    settle(w)
    fully_visible(w.tools_more)
    for expected in (False, True):
        w.hidden_tools.aboutToShow.emit()
        actions = {a.text(): a for a in w.hidden_tools.actions()}
        assert set(actions) == {b.toolTip() for b in w.toolbar_tools.values() if b.isHidden()}
        grid = actions[w.toolbar_tools["grid"].toolTip()]
        assert grid.isEnabled() and grid.isChecked() == w.canvas.show_grid == expected
        grid.trigger()
        assert w.canvas.show_grid != expected
    assert w.history_index == 0


@pytest.mark.parametrize("height", [571, 500, 468])
def test_small_screen_dialog_actions_stay_visible_while_paging_settings(studio, tmp_path, monkeypatch, height):
    from types import SimpleNamespace

    from PySide6.QtCore import QRect
    from qingying.dialogs import AutoPanel, ExportPanel, Groups

    w = studio
    w.resize(960, height-48)
    w.open_paths([photo(tmp_path), photo(tmp_path, "b.png")])
    settle(w)
    monkeypatch.setattr(w, "screen", lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 960, height)))
    for dialog in (Groups(w, "sync", 1), AutoPanel(w, 2), ExportPanel(w)):
        try:
            dialog.show()
            QTest.qWait(50)
            assert dialog.height() <= height-48 and dialog.width() <= 960
            view = dialog.settings_scroll
            assert view is not None and not view.horizontalScrollBar().maximum()
            fully_visible(dialog.ok)
            if isinstance(dialog, ExportPanel):
                dialog.scope.setCurrentIndex(dialog.scope.count()-1)
                preview = dialog.preview
                QTest.qWait(30)
                pinned = (preview.previous, preview.position, preview.next, preview.photo,
                          preview.name, preview.size_label, preview.output, preview.status)
                for widget in pinned:
                    fully_visible(widget)
                assert preview.photo.pixmap().deviceIndependentSize().height() <= preview.photo.height()+1
                primary = dialog.ok.geometry()
            view.setFocus()
            for _ in range(3):
                QTest.keyClick(view, Qt.Key.Key_PageDown)
            assert view.verticalScrollBar().value() == view.verticalScrollBar().maximum()
            fully_visible(dialog.ok)
            if isinstance(dialog, AutoPanel):
                fully_visible(dialog.proof)
            if isinstance(dialog, ExportPanel):
                fully_visible(dialog.sidecar)
                click(dialog.sidecar)
                assert dialog.sidecar.isChecked() and "配方" in preview.status.text()
                fully_visible(dialog.private_note)
                for widget in pinned:
                    fully_visible(widget)
                click(preview.next)
                assert preview.path == w.paths[1] and "2 / 2" in preview.position.text()
                assert dialog.ok.geometry() == primary
                view.setFocus()
            for _ in range(3):
                QTest.keyClick(view, Qt.Key.Key_PageUp)
            assert not view.verticalScrollBar().value()
            fully_visible(dialog.ok)
            if isinstance(dialog, ExportPanel):
                fully_visible(dialog.private_note)
                assert not view.horizontalScrollBar().maximum()
                dialog.directory.setText("relative")
                assert not dialog.ok.isEnabled() and "绝对路径" in preview.status.text()
                fully_visible(preview.status)
        finally:
            dialog.reject()


def test_export_wheel_moves_the_form_without_changing_delivery_settings(studio, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QPoint, QPointF, QRect
    from PySide6.QtGui import QWheelEvent
    from qingying.dialogs import ExportPanel

    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    monkeypatch.setattr(w, "screen", lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 960, 500)))
    d = ExportPanel(w)
    try:
        d.show()
        d.resize_check.setChecked(True)
        QTest.qWait(40)
        view = d.settings_scroll
        bar = view.verticalScrollBar()
        before = d.settings()
        for control in (d.quality, d.resize_px, d.quality_slider, d.format, d.profile):
            bar.setValue(0)
            control.setFocus()
            view.ensureWidgetVisible(control, 0, 2)
            QApplication.processEvents()
            start = bar.value()
            pos = control.rect().center()
            assert control.visibleRegion().contains(pos)
            event = QWheelEvent(QPointF(pos), QPointF(control.mapToGlobal(pos)), QPoint(), QPoint(0, -120),
                                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                Qt.ScrollPhase.ScrollUpdate, False)
            QApplication.sendEvent(control, event)
            assert event.isAccepted() and bar.value() > start
            assert d.settings() == before
        QTest.keyClick(d.quality, Qt.Key.Key_Down)
        assert d.settings().quality == before.quality-1 == d.quality_slider.value()
    finally:
        d.reject()


def test_closing_culling_during_source_decode_does_not_join_the_worker(studio, tmp_path, monkeypatch):
    from threading import Event

    from shiboken6 import isValid

    from qingying import engine
    from qingying.culling_panel import CullingPanel
    from tests.test_library_review import wait_for

    w = studio
    path = photo(tmp_path)
    w.open_paths([path])
    settle(w)
    app = QApplication.instance()
    wait_for(app, lambda: w.thumbs.active is None and not w.thumbs.pending)
    panel = CullingPanel(w)
    assert panel.thumbs.pool is w.thumbs.pool and panel.thumbs.cache is not w.thumbs.cache
    decode = engine.load_thumbnail
    entered, resume, finished = Event(), Event(), Event()

    def slow_decode(*args, **kwargs):
        entered.set()
        assert resume.wait(8)
        try:
            return decode(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(engine, "load_thumbnail", slow_decode)
    try:
        panel.show()
        wait_for(app, entered.is_set)
        panel.reject()
        panel.shutdown()
        QCoreApplication.sendPostedEvents(panel, QEvent.Type.DeferredDelete)
        assert not isValid(panel) and not finished.is_set()
    finally:
        resume.set()
    wait_for(app, finished.is_set)
    assert not w.thumbs.stopped
    w.thumbs.invalidate(path)
    w.thumbs.get(path)
    wait_for(app, lambda: w.thumbs.get(path) is not None)
    assert not w.thumbs.errors and w.current_path == path


def test_secondary_windows_fit_a_doubled_1080p_display(studio, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QRect
    from qingying.culling_panel import CullingPanel
    from qingying.dialogs import QueueWindow, ToolSearch
    from qingying.frame_dialog import FrameDialog
    from qingying.history_panel import History
    from qingying.preset_library import PresetLibrary
    from qingying.proof_dialog import BookPanel, ReplyPanel
    from qingying.xmp_panel import TransferPanel

    w = studio
    w.resize(960, 452)
    w.open_paths([photo(tmp_path)])
    settle(w)
    monkeypatch.setattr(w, "screen", lambda: SimpleNamespace(availableGeometry=lambda: QRect(0, 0, 960, 500)))
    signature = w.signature()
    empty_reply = SimpleNamespace(title="客户选片", id="12345678", count=1, rows=[])
    for make in (lambda: FrameDialog(w, w.preview.rgb, w.preview.alpha),
                 lambda: ToolSearch(w, []), lambda: History(w), lambda: CullingPanel(w),
                 lambda: PresetLibrary(w), lambda: TransferPanel(w), lambda: BookPanel(w),
                 lambda: ReplyPanel(w, empty_reply), lambda: QueueWindow(w, "交付")):
        dialog = make()
        try:
            if isinstance(dialog, TransferPanel):
                dialog.scan()
            dialog.show()
            QTest.qWait(70)
            assert dialog.height() <= 452 and dialog.width() <= 960, (dialog.windowTitle(), dialog.size())
            for name in ("ok", "close_button", "dismiss", "current", "ratio", "query"):
                widget = getattr(dialog, name, None)
                if hasattr(widget, "isVisible") and widget.isVisible():
                    fully_visible(widget)
        finally:
            dialog.reject()
            if hasattr(dialog, "shutdown"):
                dialog.shutdown()
    assert w.signature() == signature and w.history_index == 0


@pytest.mark.parametrize("width,height,dpr", [(1097, 523, 1.75), (960, 452, 2.), (900, 420, 2.)])
def test_detail_review_dialogs_fit_and_map_back_to_source_pixels(studio, monkeypatch, width, height, dpr):
    from types import SimpleNamespace

    import numpy as np
    from PySide6.QtCore import QPoint, QRect
    from qingying.hair_candidate_dialog import HairCandidateDialog
    from qingying.hair_guided_dialog import GuidedHairDialog

    w = studio
    w.resize(width, height)
    area = QRect(0, 0, width, height+48)
    monkeypatch.setattr(w, "screen", lambda: SimpleNamespace(availableGeometry=lambda: area))
    rgb = np.zeros((1501, 1003, 3), np.float32)
    dialog = HairCandidateDialog(rgb, parent=w)
    try:
        dialog.show()
        QTest.qWait(40)
        assert dialog.width() <= width and dialog.height() <= height
        for widget in (dialog.apply_button, dialog.items, dialog.view, dialog.detail, dialog.strength):
            fully_visible(widget)
        monkeypatch.setattr(dialog, "devicePixelRatioF", lambda: dpr)
        # QLabel.pixmap() asks the real monitor for its own DPR on readback.
        painted = []
        monkeypatch.setattr(dialog.view, "setPixmap", painted.append)
        dialog.show_image(rgb)
        pix = painted[-1]
        assert pix.width() == round(dialog.view.width()*dpr) and pix.devicePixelRatio() == dpr
        boxes = []
        monkeypatch.setattr(dialog, "_detect_pixels", boxes.append)
        dialog.detect((0, 0, dialog.view.width(), dialog.view.height()))
        assert boxes == [(0, 0, 1003, 1501)]
    finally:
        dialog.reject()

    session = SimpleNamespace(before=rgb, guard=None, alpha=None, clear=lambda: None)
    guide = GuidedHairDialog(session, w)
    try:
        monkeypatch.setattr(guide.view, "devicePixelRatioF", lambda: dpr)
        guide.show()
        QTest.qWait(40)
        assert guide.width() <= width and guide.height() <= height
        for widget in (guide.zoom, guide.radius, guide.cancel_button, guide.confirm_button, guide.preview_button):
            fully_visible(widget)
        a = QPoint(guide.view.width()//2, guide.view.height()//3)
        b = a + QPoint(8, 8)
        QTest.mousePress(guide.view, Qt.MouseButton.LeftButton, pos=a)
        QTest.mouseRelease(guide.view, Qt.MouseButton.LeftButton, pos=b)
        assert guide.preview_button.isEnabled() and not guide.confirm_button.isEnabled()
        _, y = guide.view.guide[-1]
        for index in (1, 2):
            guide.zoom.setCurrentIndex(index)
            QTest.qWait(30)
            assert guide.view.height() == round(1501*(index/dpr))
            viewport = guide.scroll.viewport()
            point = guide.view.mapFrom(viewport, viewport.rect().center())
            assert abs(guide.view.source_point(point)[1]-y) <= 1.1
        guide.zoom.setCurrentIndex(0)
        QTest.qWait(30)
        assert not guide.scroll.verticalScrollBar().maximum()
        assert not guide.confirm_button.isEnabled() and not guide.confirmed
    finally:
        guide.reject()


def drag_event(target, kind, x, *, fine=False):
    """Qt mouse events with modifier transitions motionless at the same pixel."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent

    left = Qt.MouseButton.LeftButton
    none = Qt.MouseButton.NoButton
    event_type = {"down": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove,
                  "up": QEvent.Type.MouseButtonRelease}[kind]
    pos = QPointF(x, target.height()/2)
    event = QMouseEvent(event_type, pos, QPointF(target.mapToGlobal(pos.toPoint())),
                        none if kind == "move" else left, none if kind == "up" else left,
                        Qt.KeyboardModifier.ShiftModifier if fine else Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, event)


def test_shift_changes_drag_speed_without_jumps_and_one_commit_per_gesture(app):
    from qingying.ui import Adjustment

    control = Adjustment("曝光 · EV", -3, 3, .05)
    control.resize(300, 75)
    control.show()
    app.processEvents()
    track = control.slider
    changes, commits = [], []
    control.changing.connect(changes.append)
    control.committed.connect(lambda: commits.append(control.number.value()))
    try:
        mid = track.width()/2
        drag_event(track, "down", mid)
        drag_event(track, "move", mid+60)
        initial = control.number.value()
        drag_event(track, "move", mid+60, fine=True)
        assert control.number.value() == initial
        drag_event(track, "move", mid+85, fine=True)
        precise = control.number.value()
        assert precise-initial == pytest.approx(.10)
        drag_event(track, "move", mid+85)
        assert control.number.value() == precise
        drag_event(track, "up", mid+85)
        QTest.qWait(5)
        assert commits == [precise] and not track.isSliderDown()
        # Deliver a whole series before the next event-loop turn.
        changes.clear()
        commits.clear()
        drag_event(track, "down", 20)
        for x in range(21, 270, 2):
            drag_event(track, "move", x)
        drag_event(track, "up", 272)
        QTest.qWait(5)
        assert len(changes) > 40 and commits == [control.number.value()]
        QTest.keyClick(track, Qt.Key.Key_Left)
        QTest.qWait(5)
        assert len(commits) == 2 and commits[-1] == pytest.approx(commits[0] - .05)
    finally:
        control.close()


def test_label_drag_shares_live_preview_history_and_reset(studio, tmp_path):
    w = studio
    w.open_paths([photo(tmp_path)])
    settle(w)
    click(w.nav_buttons[3])
    control = w.controls["exposure"]
    target = control.label
    commits = []
    control.committed.connect(lambda: commits.append(control.number.value()))
    click(target)
    assert not commits and not w.history_index
    drag_event(target, "down", 12)
    drag_event(target, "move", 13)
    assert not control.slider.isSliderDown()
    drag_event(target, "move", 17)
    assert control.slider.isSliderDown() and w._drag_session.slider == control.slider
    assert w.params["exposure"] == .25 and w.history_index == 0
    drag_event(target, "move", 27, fine=True)
    drag_event(target, "up", 27)
    settle(w)
    assert commits == [.35] and w.history_index == 1 and w.params["exposure"] == .35
    assert w._drag_session is None and w.display_revision == w.revision
    QTest.mouseDClick(target, Qt.MouseButton.LeftButton)
    settle(w)
    assert w.params["exposure"] == 0 and w.history_index == 2
    click(w.undo_button)
    settle(w)
    assert w.params["exposure"] == .35 and w.history_index == 1
    drag_event(target, "down", 20)
    drag_event(target, "move", -500)
    assert w.params["exposure"] == -3
    QApplication.sendEvent(target, QEvent(QEvent.Type.WindowDeactivate))
    settle(w)
    assert not control.slider.isSliderDown() and w._drag_session is None
    assert w.history_index == 2 and commits == [.35, 0, -3]
    drag_event(target, "up", 80)
    assert w.params["exposure"] == -3
    control.setEnabled(False)
    click(w.undo_button)
    settle(w)
    assert w.params["exposure"] == .35


def test_keyboard_navigates_then_applies_the_focused_film(studio, tmp_path):
    w = studio
    w.film_available = True
    w.open_paths([photo(tmp_path)])
    settle(w)
    click(w.dir_actions["film"])
    cards = w.card_lists["film"]
    cards.setFocus()
    cards.setCurrentRow(0)
    QTest.qWait(40)
    QTest.keyClick(cards, Qt.Key.Key_Right)
    assert cards.currentRow() == 1 and not w.params["film_enabled"]
    assert w.history_index == 0
    QTest.keyClick(cards, Qt.Key.Key_Return)
    settle(w)
    assert film_presets.selected(w.params) == cards.item(1).data(Qt.ItemDataRole.UserRole)
    assert w.history_index == 1
    QTest.keyClick(cards, Qt.Key.Key_Down)
    assert cards.currentRow() == 4 and w.history_index == 1
    QTest.keyClick(cards, Qt.Key.Key_Space)
    settle(w)
    assert film_presets.selected(w.params) == cards.item(4).data(Qt.ItemDataRole.UserRole)
    assert w.history_index == 2
    click(w.undo_button)
    settle(w)
    assert film_presets.selected(w.params) == cards.item(1).data(Qt.ItemDataRole.UserRole)


def test_manual_film_and_six_way_preview_round_trip_on_short_screen(studio, tmp_path):
    w = studio
    w.resize(960, 452)
    w.film_available = True
    w.open_paths([photo(tmp_path)])
    settle(w)
    click(w.nav_buttons[7])
    QTest.qWait(35)
    for widget in (w.film_contact, w.film_presets_combo, w.film_stock, w.film_check, w.controls["film_amount"]):
        fully_visible(widget)
    click(w.film_contact)
    assert w.tabs.currentIndex() == 2 and w.direction_tab == "film" and w.history_index == 0
    cards = w.card_lists["film"]
    assert cards.hasFocus() and cards.count() == 6
    cards.setCurrentRow(2)
    QTest.keyClick(cards, Qt.Key.Key_Return)
    settle(w)
    initial = w.params["film_amount"]
    assert w.film_presets_combo.currentData() == cards.item(2).data(Qt.ItemDataRole.UserRole)
    click(w.film_details)
    QTest.qWait(35)
    assert w.tabs.currentIndex() == 7 and w.history_index == 1
    control = w.controls["film_amount"]
    drag_event(control.label, "down", 62)
    drag_event(control.label, "up", 32)
    settle(w)
    assert control.number.value() == initial-30 and w.history_index == 2
    assert w.film_presets_combo.currentText() == "自定义胶片"
    assert w.film_presets_combo.itemData(0, Qt.ItemDataRole.ToolTipRole)
    click(w.film_contact)
    assert w.smart_film_strength.number.value() == initial-30 and w.history_index == 2
    click(w.undo_button)
    settle(w)
    assert w.params["film_amount"] == initial
    assert not w.film_presets_combo.itemData(0, Qt.ItemDataRole.ToolTipRole)
    click(w.film_details)
    QTest.qWait(35)
    assert w.tabs.currentWidget().horizontalScrollBar().maximum() == 0


def test_applied_film_gets_first_proof_after_main_preview_but_not_during_drag(studio, tmp_path, monkeypatch):
    w = studio
    w.film_available = True
    # Drive the actual single worker manually to check scheduling, without a
    # wall-clock assertion tied to the speed of a particular computer.
    monkeypatch.setattr(w, "_schedule_thumbnails", lambda *args: None)
    path = photo(tmp_path)
    w.open_paths([path])
    settle(w)
    click(w.dir_actions["film"])
    w._apply_film_preset("night_500t")
    settle(w)
    w.thumbnail_timer.stop()
    w.thumbnail_eligible = time.monotonic()+60
    w.last_edit_time = time.monotonic()
    slider = w.smart_film_strength.slider
    slider.setSliderDown(True)
    w._start_thumbnail()
    assert w.thumbnail_job is None
    slider.setSliderDown(False)
    w._start_thumbnail()
    request = next(r for r in w.thumbnail_requests if r[1] == "night_500t")
    assert w.thumbnail_job and w.thumbnail_job[2] == request[2]
    deadline = time.monotonic()+15
    while w.thumbnail_job:
        QTest.qWait(10)
        assert time.monotonic() < deadline
    assert request[2] in w.thumbnail_cache and not w.thumbnail_errors


def test_film_drag_keeps_canonical_cards_and_finishes_on_exact_revision(studio, tmp_path, monkeypatch):
    import numpy as np
    from qingying import ui

    w = studio
    calls = []

    def render(doc, params, **kwargs):
        if max(doc.width, doc.height) <= 320:
            calls.append(params["exposure"])
        return np.full((doc.height, doc.width, 3), .3+params["exposure"]*.1, np.float32), doc.alpha

    monkeypatch.setattr(ui, "render_with_alpha", render)
    path = tmp_path / "studio.png"
    Image.new("RGB", (350, 700), (76, 101, 145)).save(path)
    w.film_available = True
    w.open_paths([str(path)])
    settle(w)
    click(w.dir_actions["film"])
    w._apply_film_preset("portrait_portra")
    cards = w.card_lists["film"]

    def finished():
        settle(w)
        deadline = time.monotonic() + 10
        while not (w.canvas.edit_ready and w.display_revision == w.revision
                   and all(cards.item(i).data(Qt.ItemDataRole.UserRole+1) for i in range(6))):
            QTest.qWait(10)
            assert time.monotonic() < deadline

    finished()
    generation, count, index = w.thumbnail_generation, len(calls), w.history_index
    assert count >= 6
    full_syncs = []
    original = w._sync_controls

    def sync():
        full_syncs.append(True)
        original()

    monkeypatch.setattr(w, "_sync_controls", sync)
    slider = w.smart_film_strength.slider
    slider.setSliderDown(True)
    for amount in (65, 32, 21, 44):
        slider.setValue(amount)
        assert w.preview_marker.isVisible() and not w.canvas.edit_ready
        assert w.controls["film_amount"].number.value() == amount
        assert w.history_index == index
    slider.setSliderDown(False)
    finished()
    assert not full_syncs and not w.preview_marker.isVisible()
    assert w.history_index == index+1 and not cards.selectedItems()
    assert w.thumbnail_generation == generation and len(calls) == count
    click(w.undo_button)
    finished()
    assert slider.value() == 85 and cards.item(0).isSelected()
    assert w.thumbnail_generation == generation
    # A change to the source grade must still invalidate all six previews.
    w._param("exposure", .6)
    w.commit()
    finished()
    assert w.thumbnail_generation > generation
    assert all(request[3]["exposure"] == .6 for request in w.thumbnail_requests)
    assert calls[count:].count(.6) >= 6
