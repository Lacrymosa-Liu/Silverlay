"""Project isolation, selection semantics and non-destructive delivery.

All photos and project files are created in pytest's temporary directory.
Exercise real Qt events and workers, replacing only the native file pickers
and face detection (the test images are flat colour chips).
"""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from qingying import batch, catalog, engine, portrait, recipe, sync
from qingying.canvas import rgb_image
from qingying.dialogs import ExportPanel
from qingying.gallery import ROLE
from qingying.ui import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for(app, ready, seconds=30):
    deadline = time.monotonic() + seconds
    while True:
        app.processEvents()
        if ready():
            return
        assert time.monotonic() < deadline, "Qt worker timeout"
        time.sleep(.005)


def settle(app, w):
    wait_for(app, lambda: not (w.active_job or w.jobs or w.needs_render
                               or w.timer.isActive() or w.refine_timer.isActive()))
    app.processEvents()


@pytest.fixture
def paths(tmp_path):
    folder = tmp_path / "客户样片"
    folder.mkdir()
    items = []
    for i in range(4):
        path = folder / f"sample-{i}.png"
        Image.new("RGB", (96, 64), (20 + i*12, 58 + i*9, 143)).save(path)
        items.append(str(path.resolve()))
    return items


@pytest.fixture
def studio(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SILVERLAY_HOME", str(tmp_path / "settings"))
    monkeypatch.setenv("QINGYING_HOME", str(tmp_path / "settings"))
    monkeypatch.setenv("QINGYING_GPU", "0")
    monkeypatch.setattr(portrait, "detect_faces", lambda pixels: [])
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    w = MainWindow()
    errors = []
    w.error = errors.append
    w.resize(1320, 860)
    w.show()
    w.activateWindow()
    app.processEvents()
    try:
        yield w, errors
    finally:
        w._disposed = True
        w.revision += 1
        w.thumbnail_closing = True
        w.thumbnails_active = False
        w.needs_render = False
        for timer in (w.timer, w.refine_timer, w.thumbnail_timer, w.recovery_timer, w.problem_timer):
            timer.stop()
        for name in ("_dir_timer", "_auto_timer"):
            timer = getattr(w,name,None)
            if timer is not None:
                timer.stop()
        if w.batch_dialog is not None:
            w.batch_dialog.stop_event.set()
            w.batch_dialog.hide()
        w.thumbs.stop()
        for pool in (w.pool, w.thumbnail_pool, w.thumbs.pool, w.recovery_pool):
            assert pool.waitForDone(30_000)
        app.processEvents()
        w.hide()
        w.deleteLater()
        # processEvents alone does not run deferred deletes on every Qt
        # platform. Never keep dozens of full photo workspaces until exit.
        QCoreApplication.sendPostedEvents(w,QEvent.Type.DeferredDelete)
        app.processEvents()


def click_item(app, view, row, modifier=Qt.KeyboardModifier.NoModifier):
    item = view.item(row)
    view.scrollToItem(item)
    app.processEvents()
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, modifier, view.visualItemRect(item).center())
    app.processEvents()


def check_selection(w, expected):
    assert set(w.selected_paths()) == set(expected)
    for view in (w.gallery, w.filmstrip):
        assert {i.data(ROLE) for i in view.selectedItems()} == set(expected)


def test_gallery_keyboard_and_culling_undo_are_isolated_from_editor(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w._param("exposure", .45)
    w.commit()
    w.set_workspace(0)
    click_item(app, w.gallery, 2)
    check_selection(w, [paths[2]])
    QTest.keyClick(w.gallery, Qt.Key.Key_5)
    QTest.keyClick(w.gallery, Qt.Key.Key_P)
    assert w.records[paths[2]]["rating"] == 5 and w.records[paths[2]]["flag"] == "keep"
    assert w.records[paths[0]]["rating"] == 0
    w.user_undo()
    assert w.records[paths[2]]["flag"] == "none"
    w.user_undo()
    w.user_undo()  # No culling steps left. Never undo the hidden portrait.
    assert w.records[paths[2]]["rating"] == 0
    assert w.current_path == paths[0] and w.params["exposure"] == .45
    w.user_redo()
    assert w.records[paths[2]]["rating"] == 5
    click_item(app, w.gallery, 2)
    QTest.keyClick(w.gallery, Qt.Key.Key_E)
    settle(app, w)
    assert w.workspace_stack.currentIndex() == 1 and w.current_path == paths[2]
    assert not errors


@pytest.mark.parametrize("indices", [[], [1, 2]])
def test_reopen_does_not_add_master_to_the_delivery_selection(app, studio, paths, tmp_path, indices):
    w, errors = studio
    target = tmp_path / "project.qystudio"
    selected = [paths[i] for i in indices]
    catalog.save_project(target, paths, {}, {}, paths[0], selected)
    w.open_studio(str(target))
    settle(app, w)
    assert w.current_path == paths[0]
    check_selection(w, selected)
    if selected:
        panel = ExportPanel(w)
        assert panel.scope.currentData() == selected
        panel.deleteLater()
    assert not errors


def test_edited_filter_tracks_undo_and_redo(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w._param("exposure", .3)
    w.commit()
    w.apply_filter("edited")
    assert w.shown == paths[:1]
    w.undo()
    assert w.shown == []
    w.redo()
    assert w.shown == paths[:1]
    assert not errors


def test_moving_current_photo_preserves_unstashed_edit_and_history(app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w._param("exposure", .30)
    w.commit()
    w._stash()
    w._param("exposure", .55)
    w.commit()
    w.recovery_timer.stop()
    new_path = tmp_path / "移动后.png"
    Path(paths[0]).rename(new_path)
    new = str(new_path.resolve())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (new, ""))
    w.relink(paths[0])
    settle(app, w)
    assert w.current_path == new and w.doc.path == new
    assert paths[0] not in w.records and paths[0] not in w.states
    assert w.params["exposure"] == .55 and new in w.edited
    w.undo()
    assert w.params["exposure"] == .30
    w.redo()
    target = tmp_path / "moved.qystudio"
    catalog.save_project(target, *w._save_args())
    restored = catalog.open_project(target)
    assert restored.states[new]["snapshot"][0]["exposure"] == .55
    assert not errors


def test_wrong_recipe_relocation_does_not_import_an_unrelated_photo(app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    w.open_paths(paths[:2])
    settle(app, w)
    record = tmp_path / "photo.qingying.json"
    recipe.save_recipe(record, engine.load_document(paths[2]), {"exposure": .6})
    Path(paths[2]).rename(tmp_path / "moved.png")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (paths[3], ""))
    w.set_workspace(0)
    click_item(app, w.gallery, 1)
    before = w.project_version
    w.open_recipe(record)
    settle(app, w)
    assert w.paths == paths[:2] and set(w.records) == set(paths[:2])
    assert w.current_path == paths[0] and w.params["exposure"] == 0.
    assert w.project_version == before
    check_selection(w, [paths[1]])
    assert not w.thumbs.errors and len(errors) == 1


def test_new_project_never_reuses_previous_delivery_targets(app, studio, paths, tmp_path):
    w, errors = studio
    w.open_paths(paths[:2])
    settle(app, w)
    # The source moves after import, so that its queue row is retryable.
    old = Path(paths[1])
    moved = tmp_path / "temporarily-moved.png"
    old.rename(moved)
    out = tmp_path / "客户一交付"
    settings = batch.Output(str(out), ".png", sidecar=True)
    w._last_export = settings
    w.start_batch("export", w.job_items(paths[:2]), output=settings)
    settle(app, w)
    assert [r.status for r in w.batch_dialog.rows] == ["done", "failed"]
    before = set(out.iterdir())
    assert len(before) == 2
    w.batch_dialog.hide()
    w.new_project()
    moved.rename(old)
    w.open_paths(paths[1:3])
    settle(app, w)
    panel = ExportPanel(w)
    assert panel.directory.text() != str(out) and not panel.sidecar.isChecked()
    panel.deleteLater()
    w.show_queue()
    assert not w.batch_dialog.rows and not w.batch_log
    w.retry_batch()
    settle(app, w)
    assert set(out.iterdir()) == before
    assert not errors


def test_recovery_retains_edits_when_save_fails_and_new_project_is_cancelled(
        app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w._param("exposure", -.35)
    w.commit()
    w.mark_photos("flag", "keep", [paths[1]])
    settle(app, w)
    w.backup_changes()
    wait_for(app, lambda: w.backup_job is None and w.project_backup.exists())
    old = w.project_backup.read_bytes()
    restored = catalog.open_project(w.project_backup)
    assert restored.states[paths[0]]["snapshot"][0]["exposure"] == -.35
    assert restored.records[paths[1]]["flag"] == "keep"

    def fail(*args, **kwargs):
        raise OSError("simulated read-only volume")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "new.qystudio"), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(catalog, "save_project", fail)
    w.new_project()
    settle(app, w)
    assert errors == ["simulated read-only volume"]
    assert w.project_backup.read_bytes() == old
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Cancel)
    w.new_project()
    assert w.paths == paths and w.params["exposure"] == -.35 and w.project_backup.exists()


def test_batch_preflight_releases_full_precision_thumbnail_arrays(paths):
    preset = sync.make_preset("仅光线", {"exposure": .3}, ["light"])
    items = [batch.Item.from_pair(path, number=n) for n, path in enumerate(paths, 1)]
    done = batch.run(items, lambda item, cancel: batch.adjusted(item, preset=preset, cancel=cancel))
    assert all(row.status == "done" for row in done)
    assert all(row.updated.params["exposure"] == .3 for row in done)
    assert all(getattr(row, "thumbnail", None) is None for row in done)


def test_failed_switch_restores_pending_pixels_and_brush_mapping(app, studio, paths):
    w, errors = studio
    Path(paths[1]).write_bytes(b"broken photo")
    w.open_paths(paths)
    settle(app, w)
    before = w.canvas.after.copy()
    w._param("exposure", -.35)
    w.commit()
    w.focus_path(paths[1])
    settle(app, w)
    actual = engine.render(w.preview, w.params, portrait_state=w.portrait)
    assert w.current_path == paths[0] and paths[1] in w.thumbs.errors
    assert w.display_revision == w.revision and w.canvas.edit_ready
    assert w.canvas.after != before and w.canvas.after == rgb_image(actual, w.preview.alpha)
    w._stroke({"mode": "add", "points": [[.2, .2], [.3, .2]], "radius": .02})
    settle(app, w)
    assert len(w.portrait["strokes"]) == 1
    assert not errors


def test_switch_before_refinement_refreshes_both_edited_and_undone_thumbnails(app, studio, paths):
    w, errors = studio
    master, other = paths[:2]

    def color():
        wait_for(app, lambda: w.thumbs.get(master) is not None)
        return w.thumbs.get(master).toImage().pixelColor(5, 5)

    w.open_paths(paths)
    settle(app, w)
    initial = color()
    w._param("exposure", 1.1)
    w.commit()
    w.focus_path(other)
    settle(app, w)
    params, state = w.states[master]["snapshot"]
    pixels = engine.render(engine.load_document(master), params, portrait_state=state)
    assert color() == rgb_image(pixels).pixelColor(5, 5) != initial
    w.focus_path(master)
    settle(app, w)
    w.undo()
    w.focus_path(other)
    settle(app, w)
    assert color() == initial
    assert not errors


def test_missing_lut_does_not_replace_working_canvas_or_admit_source(app, studio, paths, tmp_path, monkeypatch):
    from qingying import lut_recovery
    w, errors = studio
    w.open_paths(paths[:2])
    settle(app, w)
    w._param("exposure", .6)
    w.commit()
    settle(app, w)
    before = w.canvas.after.copy()
    target = tmp_path / "missing.qingying.json"
    recipe.save_recipe(target, engine.load_document(paths[-1]),
                       {"lut_path": str(tmp_path / "absent.cube"), "lut_amount": 90})
    asked = []
    monkeypatch.setattr(lut_recovery, "ask", lambda owner, issue: asked.append(issue))
    w.open_recipe(target)
    settle(app, w)
    assert w.canvas.after == before and w.params["exposure"] == .6
    assert w.current_path == paths[0] and w.paths == paths[:2]
    assert w.canvas.edit_ready and w.display_revision == w.revision
    assert len(asked) == 1 and asked[0].path == str(tmp_path / "absent.cube")
    assert not errors
    assert not w.thumbs.errors


def test_filtered_gallery_does_not_export_the_hidden_editor_master(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w.set_workspace(0)
    w.mark_photos("flag", "keep", paths[1:3])
    w.apply_filter("keep")
    assert not w.selected and w.current_path == paths[0]
    panel = ExportPanel(w)
    assert panel.scope.currentData() == paths[1:3] and panel.ok.isEnabled()
    panel.deleteLater()
    w.apply_filter("reject")
    panel = ExportPanel(w)
    assert panel.scope.currentData() == [] and not panel.ok.isEnabled()
    panel.scope.setCurrentIndex(panel.scope.count() - 1)
    assert panel.scope.currentData() == paths and panel.ok.isEnabled()
    panel.deleteLater()
    assert not errors


def test_retry_rechecks_the_original_and_refreshes_problem_filter(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    bad = paths[1]
    original = Path(bad).read_bytes()
    w.records[bad]["sha256"] = engine.hash_file(bad)
    Path(bad).write_bytes(Path(paths[2]).read_bytes())
    w.focus_path(bad)
    settle(app, w)
    w.set_workspace(0)
    w.apply_filter("problem")
    assert w.shown == [bad]
    w.retry_photo(bad)
    wait_for(app, lambda: bad in w.thumbs.errors)
    assert w.shown == [bad]
    Path(bad).write_bytes(original)
    w.retry_photo(bad)
    wait_for(app, lambda: not w.shown and w.thumbs.get(bad, large=True) is not None)
    assert not w.thumbs.errors and not errors


def test_survey_culling_undo_never_edits_a_hidden_master(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w._param("exposure", .6)
    w.commit()
    w.set_workspace(0)
    click_item(app, w.gallery, 1)
    click_item(app, w.gallery, 2, Qt.KeyboardModifier.ControlModifier)
    w.set_workspace(2)
    w.mark_photos("rating", 4)
    w.user_undo()
    w.user_undo()
    assert w.current_path == paths[0] and w.params["exposure"] == .6
    assert all(w.records[p]["rating"] == 0 for p in paths)
    w.user_redo()
    assert [w.records[p]["rating"] for p in paths] == [0, 4, 4, 0]
    assert not errors


def test_filtered_ranges_and_transient_sort_preserve_import_order(app, studio, paths, tmp_path):
    w, errors = studio
    directory = tmp_path / "large"
    directory.mkdir()
    source = Path(paths[0]).read_bytes()
    series = [str(directory / f"{n:04d}.png") for n in range(180)]
    for path in series:
        Path(path).write_bytes(source)
    w.set_workspace(0)
    w.open_paths(series)
    settle(app, w)
    w.mark_photos("flag", "keep", series[1::3])
    QTest.keyClick(w.gallery, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    check_selection(w, series)
    w.apply_filter("keep")
    check_selection(w, series[1::3])
    w.mark_photos("rating", 4)
    w.clear_filters()
    w.sort_combo.setCurrentIndex(w.sort_combo.findData("rating"))
    assert w.paths[0] == series[1] and w.import_order == series
    check_selection(w, series[1::3])
    target = tmp_path / "original-order.qystudio"
    catalog.save_project(target, *w._save_args())
    reopened = catalog.open_project(target)
    assert reopened.paths == series and set(reopened.selection) == set(series[1::3])
    w.select_button.click()
    check_selection(w, series)
    w.select_button.click()
    check_selection(w, [])
    assert not errors


def test_single_recipe_default_paths_distinguish_matching_stems(
        app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    raster = Path(paths[0])
    pair = raster.with_suffix(".jpg")
    with Image.open(raster) as pixels:
        pixels.save(pair)
    chosen = []

    def accept_default(parent, title, path, *args):
        chosen.append(path)
        return path, ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", accept_default)
    for source in (raster, pair):
        w.open_paths([str(source)])
        settle(app, w)
        assert w.save_current()
    assert len(set(chosen)) == 2
    assert [recipe.load_recipe(p)["source"]["path"] for p in chosen] == [str(raster), str(pair)]
    assert not errors


def test_relinked_batch_item_keeps_its_number_and_current_edit(app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    source = paths[2]
    moved = tmp_path / "搬移后.png"
    w.records[source]["sha256"] = engine.hash_file(source)
    Path(source).rename(moved)
    output = tmp_path / "成片"
    settings = batch.Output(str(output), ".png", template="{num}_{rating}", sidecar=True)
    w.start_batch("export", w.job_items(paths), output=settings)
    settle(app, w)
    assert [r.status for r in w.batch_dialog.rows] == ["done", "done", "failed", "done"]
    assert source in w.thumbs.errors
    w.batch_dialog.hide()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(moved), ""))
    w.relink(source)
    settle(app, w)
    assert w.batch_dialog.table.item(2, 0).text() == moved.name
    w._param("exposure", .65)
    w.commit()
    w.mark_photos("rating", 4, [str(moved)])
    w.retry_batch()
    settle(app, w)
    assert [(r.item.number, r.status) for r in w.batch_dialog.rows] == [(3, "done")]
    assert sorted(p.name for p in output.glob("*.png")) == [
        "001_0.png", "002_0.png", "003_4.png", "004_0.png"]
    sidecar = recipe.load_recipe(output / "003_4.png.qingying.json")
    assert sidecar["source"]["path"] == str(moved) and sidecar["params"]["exposure"] == .65
    assert not w.thumbs.errors and not errors


def test_cancel_resume_only_unfinished_rows_with_current_ratings(
        app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    entered = threading.Event()
    released = threading.Event()
    export = batch.export_item

    def pause_second(item, **kwargs):
        if item.number == 2:
            entered.set()
            assert released.wait(10)
        return export(item, **kwargs)

    output = tmp_path / "partial"
    settings = batch.Output(str(output), ".png", template="{num}_{rating}", sidecar=True)
    with monkeypatch.context() as gate:
        gate.setattr(batch, "export_item", pause_second)
        w.start_batch("export", w.job_items(paths), output=settings)
        try:
            wait_for(app, entered.is_set)
            w.batch_dialog.cancel.click()
        finally:
            released.set()
        settle(app, w)
    assert [r.status for r in w.batch_dialog.rows] == ["done"] + ["cancelled"] * 3
    assert sorted(f.name for f in output.iterdir()) == ["001_0.png", "001_0.png.qingying.json"]
    first = (output / "001_0.png").read_bytes()
    w.batch_dialog.hide()
    w.mark_photos("rating", 5, [paths[1]])
    w.retry_batch()
    settle(app, w)
    assert [(r.item.number, r.status) for r in w.batch_dialog.rows] == [
        (2, "done"), (3, "done"), (4, "done")]
    assert sorted(f.name for f in output.glob("*.png")) == [
        "001_0.png", "002_5.png", "003_0.png", "004_0.png"]
    assert (output / "001_0.png").read_bytes() == first
    assert len(list(output.glob("*.qingying.json"))) == 4 and not errors


def test_detect_changed_original_without_flagging_output_collision(app, studio, paths, tmp_path):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    changed = paths[1]
    original = Path(changed).read_bytes()
    w.records[changed]["sha256"] = engine.hash_file(changed)
    Path(changed).write_bytes(Path(paths[2]).read_bytes())
    settings = batch.Output(str(tmp_path), ".png", template="{num}", collision="error")
    collision = tmp_path / "001.png"
    collision.write_bytes(b"do not replace")
    w.start_batch("export", w.job_items(paths[:3]), output=settings)
    settle(app, w)
    assert [r.status for r in w.batch_dialog.rows] == ["failed", "failed", "done"]
    assert collision.read_bytes() == b"do not replace"
    assert not (tmp_path / "002.png").exists()
    w.apply_filter("problem")
    assert w.shown == [changed]
    Path(changed).write_bytes(original)
    w.retry_batch()
    settle(app, w)
    assert [r.status for r in w.batch_dialog.rows] == ["failed", "done"]
    assert not w.shown and not w.thumbs.errors and not errors


def test_reimport_does_not_reactivate_removed_delivery_target(
        app, studio, paths, tmp_path, monkeypatch):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    source = Path(paths[1])
    moved = tmp_path / "moved.png"
    source.rename(moved)
    output = tmp_path / "first-run"
    w.start_batch("export", w.job_items(paths[:2]), output=batch.Output(str(output), ".png"))
    settle(app, w)
    assert w.batch_dialog.rows[1].status == "failed"
    w.batch_dialog.hide()
    w.set_workspace(0)
    click_item(app, w.gallery, 1)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    w.remove_selected()
    assert str(source) not in w.paths and w.batch_dialog.retry.isHidden()
    moved.rename(source)
    w.open_paths([str(source)])
    settle(app, w)
    assert str(source) in w.paths
    w.retry_batch()
    settle(app, w)
    assert len(list(output.iterdir())) == 1 and not errors


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_E])
def test_filtered_keyboard_entry_never_opens_a_hidden_gallery_cursor(app, studio, paths, key):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w.set_workspace(0)
    click_item(app, w.gallery, 3)
    w.mark_photos("flag", "keep", paths[1:3])
    w.apply_filter("keep")
    assert not w.selected and w.current_path not in w.shown
    QTest.keyClick(w.gallery, key)
    settle(app, w)
    assert w.current_path == paths[1] and w.workspace_stack.currentIndex() == 1
    check_selection(w, [paths[1]])
    assert not errors


def test_modifier_arrows_keep_the_edit_master_and_delivery_selection(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    click_item(app, w.filmstrip, 3, Qt.KeyboardModifier.ControlModifier)
    check_selection(w, [paths[0], paths[3]])
    QTest.keyClick(w.filmstrip, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
    settle(app, w)
    assert w.current_path == paths[0]
    check_selection(w, [paths[0], paths[3]])
    QTest.keyClick(w.filmstrip, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    settle(app, w)
    assert w.current_path == paths[0] and len(w.selected_paths()) > 1
    assert not errors


def test_cached_canvas_cannot_clear_changed_original_alert(app, studio, paths, tmp_path):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    master = paths[0]
    Path(master).write_bytes(Path(paths[1]).read_bytes())
    w.start_batch("export", w.job_items([master]), output=batch.Output(str(tmp_path / "none")))
    settle(app, w)
    assert w.batch_dialog.rows[0].source_error and master in w.thumbs.errors
    w.batch_dialog.hide()
    w._param("exposure", .3)
    w.commit()
    settle(app, w)
    w.apply_filter("problem")
    assert w.shown == [master] and w.thumbs.get(master) is None
    assert not errors


def test_external_recipe_respects_current_sort_and_first_import_order(app, studio, paths, tmp_path):
    w, errors = studio
    w.open_paths(paths[1:])
    settle(app, w)
    w.sort_combo.setCurrentIndex(w.sort_combo.findData("name"))
    target = tmp_path / "new.qingying.json"
    recipe.save_recipe(target, engine.load_document(paths[0]), {"exposure": .5})
    w.open_recipe(target)
    settle(app, w)
    assert w.paths == paths and w.import_order == paths[1:] + paths[:1]
    assert w.current_path == paths[0] and w.params["exposure"] == .5
    check_selection(w, [paths[0]])
    assert not errors


def test_gallery_summary_refreshes_after_edit_and_undo(app, studio, paths):
    w, errors = studio
    w.open_paths(paths)
    settle(app, w)
    w._param("skin_smooth", 25)
    w.commit()
    w.set_workspace(0)
    assert paths[0] in w.edited and "已调整 1 张" in w.library_info.text()
    w.set_workspace(1)
    w.undo()
    w.set_workspace(0)
    assert not w.edited and "已调整 0 张" in w.library_info.text()
    assert not errors


@pytest.fixture
def review(app, studio, paths):
    from PIL import ImageDraw
    from qingying.culling_panel import CullingPanel
    w, errors = studio
    chip = Image.new("RGB", (600, 400), (90, 123, 152))
    painter = ImageDraw.Draw(chip)
    for x in range(30,570,33):
        painter.rectangle((x,48,x+15,347), fill=(206,198,176))
    for path in paths[:2]:
        chip.save(path)
    w.resize(1366,768)
    w.set_workspace(0)
    w.open_paths(paths)
    settle(app,w)
    panel = CullingPanel(w)
    panel.show()
    app.processEvents()
    try:
        yield panel
    finally:
        if panel.busy:
            panel.stop_event.set()
            settle(app,w)
        panel.hide()
        panel.shutdown()
        app.processEvents()


def test_culling_panel_preserves_marks_until_explicit_selection_and_supports_undo(
        app, studio, paths, review):
    w, errors = studio
    before = w.project_version
    review.scan.click()
    wait_for(app, lambda: not review.busy)
    assert w.project_version == before and all(r["flag"] == "none" for r in w.records.values())
    assert review.report["groups"][0]["paths"] == paths[:2]
    assert review.table.horizontalScrollBar().maximum() == 0
    assert review.size().height() <= 680 and review.size().width() <= 1320
    review.filter.setCurrentIndex(review.filter.findData("best"))
    assert len(review.model.rows) == 1 and review.current()["path"] == paths[0]
    review.markers[0].click()
    assert w.records[paths[0]]["flag"] == "keep" and w.records[paths[1]]["flag"] == "none"
    review.undo.click()
    assert all(r["flag"] == "none" for r in w.records.values())
    review.filter.setCurrentIndex(review.filter.findData("similar"))
    review.all_rows.click()
    review.select.click()
    assert set(review.result_paths) == set(paths[:2]) and review.destination == 0
    assert not errors


def test_culling_retry_cancel_keeps_previous_analysis_and_originals(
        app, studio, paths, review, monkeypatch):
    from qingying import culling
    w, errors = studio
    fingerprints = [engine.hash_file(p) for p in paths]
    review.scan.click()
    wait_for(app, lambda: not review.busy)
    previous = review.report
    entered, leave = threading.Event(), threading.Event()
    analyze = culling.analyze
    def gated(*args,**kwargs):
        entered.set()
        assert leave.wait(8)
        return analyze(*args,**kwargs)
    monkeypatch.setattr(culling,"analyze",gated)
    review.scan.click()
    try:
        wait_for(app, entered.is_set)
        review.reject()
    finally:
        leave.set()
    wait_for(app,lambda: not review.busy)
    assert "停止" in review.status.text() and previous is review.report
    assert review.scan.isEnabled() and not w.locked() and not errors
    assert [engine.hash_file(p) for p in paths] == fingerprints


def test_culling_blocks_stale_marks_and_keeps_unrelated_projects_separate(
        app, studio, paths, review):
    w, errors = studio
    review.scan.click()
    wait_for(app, lambda: not review.busy)
    Path(paths[0]).write_bytes(Path(paths[2]).read_bytes())
    review.markers[1].click()
    assert "重新分析" in review.status.text()
    assert w.records[paths[0]]["flag"] == "none"
    review.reject()
    w.new_project()
    assert w._culling_review is None and not errors


def test_review_reopens_for_group_survey_and_keeps_the_chosen_photo_first(
        app, studio, paths, review, monkeypatch):
    from qingying.culling_panel import CullingPanel
    w, errors = studio
    review.scan.click()
    wait_for(app, lambda: not review.busy)
    review.reject()
    def choose_second(panel):
        assert panel.report is review.report
        panel.table.setCurrentIndex(panel.model.index(1,0))
        panel.compare_group()
        return panel.result()
    monkeypatch.setattr(CullingPanel,"exec",choose_second)
    w.culling_dialog()
    assert w.workspace_stack.currentIndex() == 2
    assert w.survey.targets == [paths[1],paths[0]]
    check_selection(w, paths[:2])
    assert all(w.records[p]["flag"] == "none" for p in paths)
    assert not errors
