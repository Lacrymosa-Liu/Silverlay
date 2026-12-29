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
