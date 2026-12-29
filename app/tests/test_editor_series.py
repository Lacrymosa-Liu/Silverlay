"""Actual selection, review, history and delivery actions in a small desktop window."""
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from qingying import sync
from qingying.dialogs import AutoPanel, Groups
from tests.test_library_review import app, paths, settle, studio, wait_for


def click(app, widget):
    assert widget.isEnabled() and widget.isVisible()
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(11, widget.height()//2))
    app.processEvents()


def open_set(app, w, paths):
    w.resize(1060, 690)
    w.open_paths(paths)
    settle(app, w)
    w.select_visible(force=True)
    app.processEvents()
    assert w.current_path == paths[0] and set(w.selected_paths()) == set(paths)


def test_batch_selection_source_and_actual_counts(app, studio, paths):
    w, errors = studio
    open_set(app, w, paths)
    assert "3 张" in w.sync_button.text() and "4" in w.batch_auto_button.text()
    dialog = Groups(w, count=3)
    dialog.show()
    try:
        frames = dialog.selection.visible_paths
        assert tuple(frames) == tuple(paths)
        wait_for(app, lambda: all(not frame.pixmap().isNull() for frame in frames.values()))
        assert "3 张" in dialog.selection.note.text()
        assert dialog.groups() == list(sync.DEFAULT_GROUPS)
        click(app, dialog.film_only)
        assert dialog.groups() == ["film"] and not dialog.everyone.isEnabled()
        assert "关闭" in dialog.tip.text() and "1 组" in dialog.group_count.text()
        click(app, dialog.face_only)
        assert set(dialog.groups()) == sync.FACE_GROUPS
        dialog.mode.setCurrentIndex(dialog.mode.findData("adaptive"))
        app.processEvents()
        assert dialog.film_only.isHidden() and dialog.height() <= 655
        dialog.mode.setCurrentIndex(dialog.mode.findData("fixed"))
        assert set(dialog.groups()) == sync.FACE_GROUPS
    finally:
        dialog.close()
    auto = AutoPanel(w, 4)
    auto.show()
    try:
        app.processEvents()
        assert not auto.selection.reference and "4 张" in auto.ok.text()
        click(app, auto.follow)
        assert auto.selection.reference and "3 张" in auto.ok.text()
        assert auto.follow_targets == paths[1:]
        assert "主图不变" in auto.selection.note.text() and auto.height() <= 655
        click(app, auto.options["include_scene"])
        assert not auto.follow.isChecked() and not auto.selection.reference
        assert "4 张" in auto.ok.text()
    finally:
        auto.close()
    w.selected = {paths[1], paths[2]}
    w._selection_ui()
    assert "2 张" in w.sync_button.text()
    w.selected.clear()
    w._selection_ui()
    assert not w.batch_auto_button.isEnabled() and not w.sync_button.isEnabled()
    assert not errors


def test_review_queue_shows_full_warnings_and_keeps_anonymous_messages_private(app, studio, paths):
    from qingying import batch
    from qingying.dialogs import QueueWindow

    w, errors = studio
    open_set(app, w, paths)
    click(app, w.queue_button)
    assert not w.batch_dialog.review.isVisible() and "暂无" in w.batch_dialog.summary.text()
    w.batch_dialog.hide()
    items = w.job_items(paths)
    w._batch_mode = "auto"
    dialog = QueueWindow(w, "逐张精修")
    first, second, third, fourth = items
    note = "侧脸轮廓不完整，已保留原比例 · 与主图缺少可比的取样区域，已保留本张独立光色"
    dialog.start(items)
    dialog.finish([batch.Result(first, "done", updated=first),
                   batch.Result(second, "warning", message=note, updated=second),
                   batch.Result(third, "done", updated=third),
                   batch.Result(fourth, "failed", message="源文件无法打开")])
    app.processEvents()
    assert dialog.detail.toPlainText() == note and dialog.table.currentRow() == 1
    assert "已应用 3" in dialog.summary.text() and "需复核 1" in dialog.summary.text()
    dialog.table.setCurrentCell(2, 0)
    assert not dialog.detail.isVisible()
    click(app, dialog.attention)
    assert dialog.table.currentRow() == 1 and dialog.table.isRowHidden(2)
    assert dialog.detail.toPlainText() == note
    click(app, dialog.review)
    settle(app, w)
    assert w.current_path == paths[1] and set(w.selected_paths()) == set(paths)
    assert not dialog.isVisible()
    w._batch_mode = "export"
    anonymous = QueueWindow(w, "导出队列")
    anonymous.delivery_mode(True, False)
    anonymous.start([first])
    anonymous.finish([batch.Result(first, "failed", message="Could not read "+paths[0])])
    app.processEvents()
    assert anonymous.detail.isVisible() and paths[0] not in anonymous.detail.toPlainText()
    assert not anonymous.review.isVisible()
    anonymous.review_photo()
    assert w.current_path == paths[1]
    anonymous.hide()
    assert not errors


def test_batch_undo_moves_only_changed_photos_and_refuses_to_overwrite_new_edits(app, studio, paths):
    w, errors = studio
    open_set(app, w, paths)
    source, first, second, last = paths
    w._param("exposure", .45)
    w.commit()
    settle(app, w)
    master = w.snapshot()
    preset = sync.make_preset("光线", w.params, ["light"])
    # The source is in this batch, but already matches the incoming settings.
    w.start_batch("sync", w.job_items(paths), preset=preset)
    settle(app, w)
    queue = w.batch_dialog
    assert set(queue.edits) == {first, second, last}
    assert "3 张" in queue.undo_batch.text()
    click(app, queue.undo_batch)
    assert queue.undone and w.snapshot() == master
    assert all(w.states[p]["snapshot"][0]["exposure"] == 0 and p not in w.edited for p in paths[1:])
    assert "重做" in queue.undo_batch.text()
    click(app, queue.undo_batch)
    assert all(w.states[p]["snapshot"][0]["exposure"] == .45 and p in w.edited for p in paths)
    queue.table.setCurrentCell(1, 0)
    click(app, queue.review)
    settle(app, w)
    assert w.current_path == first
    w._param("contrast", 12)
    w.commit()
    settle(app, w)
    w.show_queue()
    click(app, queue.undo_batch)
    assert not queue.undone and "未变更" in queue.edit_note.text()
    assert w.params["contrast"] == 12 and all(w.states[p]["snapshot"][0]["exposure"] == .45 for p in paths)
    w.undo()
    settle(app, w)
    click(app, queue.undo_batch)
    settle(app, w)
    assert queue.undone and w.history_index == 0 and w.params["exposure"] == 0
    assert w.states[source]["snapshot"] == master
    assert w.redo_button.isEnabled()
    click(app, queue.undo_batch)
    settle(app, w)
    assert not queue.undone and w.history_index == 1 and w.params["exposure"] == .45
    # Same index, even the same parameter values, but on another redo branch.
    w.undo()
    settle(app, w)
    w._param("exposure", .45)
    w.commit()
    settle(app, w)
    click(app, queue.undo_batch)
    assert not queue.undone and w.history_index == 1
    assert w.params["exposure"] == .45 and w.states[second]["snapshot"][0]["exposure"] == .45
    assert not errors


def test_batch_history_does_not_cross_a_removed_photo_or_an_export(app, studio, paths, tmp_path):
    from qingying import batch

    w, errors = studio
    open_set(app, w, paths)
    preset = sync.make_preset("光线", {"exposure": -.25}, ["light"])
    w.start_batch("sync", w.job_items(paths), preset=preset)
    settle(app, w)
    queue = w.batch_dialog
    assert len(queue.edits) == 4
    w.states.pop(paths[-1])
    click(app, queue.undo_batch)
    assert not queue.undone and "未变更" in queue.edit_note.text()
    assert w.params["exposure"] == -.25
    assert all(w.states[p]["snapshot"][0]["exposure"] == -.25 for p in paths[:3])
    w.start_batch("export", w.job_items(paths[:2]), output=batch.Output(str(tmp_path / "out")))
    settle(app, w)
    assert not w.batch_dialog.edits and not w.batch_dialog.undo_batch.isVisible()
    assert not errors
