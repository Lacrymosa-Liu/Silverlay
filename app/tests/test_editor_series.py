"""Actual selection, review, history and delivery actions in a small desktop window."""
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from qingying import sync
from qingying.dialogs import AutoPanel, Groups
from tests.test_library_review import app, paths, settle, studio, wait_for
from tests.test_pairs import capture, switch_on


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


def test_selection_box_distinguishes_partial_all_and_none_without_editing(app, studio, paths):
    w, errors = studio
    open_set(app, w, paths)
    w.resize(960, 452)
    w.selected = {w.current_path}
    w._selection_ui()
    QTest.qWait(40)
    initial = w.signature()
    box = w.select_button
    assert box.checkState() == Qt.CheckState.PartiallyChecked and "1 / 4" in box.text()
    click(app, box)
    assert box.checkState() == Qt.CheckState.Checked and "取消选择" in box.toolTip()
    assert set(w.selected_paths()) == set(paths) and w.sync_button.isEnabled()
    click(app, box)
    assert box.checkState() == Qt.CheckState.Unchecked and not w.selected_paths()
    assert not w.sync_button.isEnabled() and "0 / 4" in box.text()
    QTest.keyClick(w, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert box.isChecked() and set(w.selected_paths()) == set(paths)
    assert w.signature() == initial and not errors


def test_narrow_selection_bar_keeps_both_parts_of_a_capture_identifiable(app, capture):
    w, raw, jpeg = capture
    w.selected = {raw}
    w._selection_ui()
    switch_on(app, w)
    for width in (900, 960, 1080):
        w.resize(width, 452)
        for path, extension in ((jpeg, ".jpg"), (raw, ".dng")):
            click(app, w.pair_switch)
            settle(app, w)
            assert w.current_path == path and w.file_info.text().lower().endswith(extension)
            assert not w.file_info.geometry().intersects(w.pair_switch.geometry())
            for widget in (w.pair_switch, w.file_info, w.rating, w.filter_combo, w.select_button):
                assert widget.visibleRegion().boundingRect().size() == widget.size()
    w.resize(900, 452)
    QTest.qWait(30)
    w.file_info.setText("0712    模特肖像第一场次_20260715_A_0832.CR3")
    assert w.file_info.text().endswith("0832.CR3")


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


def test_export_preview_tracks_scope_numbering_dimensions_and_settings(app, studio, paths, tmp_path):
    from qingying.dialogs import ExportPanel

    w, errors = studio
    open_set(app, w, paths)
    d = ExportPanel(w)
    d.show()
    try:
        preview = d.preview
        wait_for(app, lambda: not preview.photo.pixmap().isNull())
        assert preview.path == paths[0] and not preview.previous.isEnabled()
        assert "96 × 64" in preview.size_label.text() and "4 张" in d.ok.text()
        assert d.quality_slider.isVisible() and d.depth.isHidden()
        d.template.setText("交付-{name}")
        d.template.setCursorPosition(3)
        d.variables.menu().actions()[1].trigger()
        assert d.template.text() == "交付-{num}{name}" and "交付-001sample-0.jpg" in d.sample.text()
        click(app, preview.next)
        assert preview.path == paths[1] and "2 / 4" in preview.position.text()
        assert "002sample-1.jpg" in d.sample.text() and w.current_path == paths[0]
        assert d.delivery_paths() == paths
        d.profile.setCurrentIndex(d.profile.findData("displayp3"))
        click(app, d.shortcuts[2])
        assert d.settings().ext == ".tif" and d.settings().depth == 16
        assert d.settings().profile == "displayp3" and d.depth.isVisible() and d.quality.isHidden()
        assert "16 bit" in preview.output.text() and "Display P3" in preview.output.text()
        click(app, d.shortcuts[1])
        assert d.settings().max_edge == 2048 and d.settings().quality == 90
        assert d.quality_slider.value() == 90 and d.settings().profile == "displayp3"
        assert "002sample-1.jpg" in d.sample.text()
        d.quality_slider.setValue(84)
        assert d.quality.value() == d.settings().quality == 84
        assert not any(b.isChecked() for b in d.shortcuts)
        d.scope.setCurrentIndex(1)
        app.processEvents()
        assert preview.path == paths[0] and preview.next.isHidden()
        assert "96 × 64" in preview.size_label.text()
        d.resize_px.setValue(64)
        assert "64 × 43" in preview.size_label.text()
        click(app, d.shortcuts[0])
        assert d.quality_slider.value() == 95 and d.settings().max_edge is None
        assert "96 × 64" in preview.size_label.text()
        d.template.setText("../outside")
        assert not d.ok.isEnabled() and "文件名" in d.sample.text()
        assert not preview.name.text() and not preview.name.toolTip()
        d.template.setText("{num}")
        d.directory.setText("relative")
        assert not d.ok.isEnabled() and "绝对路径" in d.sample.text()
        d.directory.setText(str(tmp_path / "out"))
        assert d.ok.isEnabled() and "001.jpg" in d.sample.text()
        assert not (tmp_path / "out").exists()
    finally:
        d.close()
    assert not errors


def test_export_names_do_not_expand_the_dialog_or_survive_anonymous_mode(app, studio, paths):
    from pathlib import Path
    from qingying.dialogs import ExportPanel

    w, errors = studio
    original = Path(paths[0])
    paths[0] = str(original.rename(original.with_name("按客户姓名排序"*10 + "-0042.png")))
    open_set(app, w, paths)
    d = ExportPanel(w)
    d.show()
    try:
        wait_for(app, lambda: not d.preview.photo.pixmap().isNull())
        assert d.width() <= 1000 and d.height() <= 650
        assert "客户姓名" in d.preview.name.toolTip() and "客户姓名" in d.sample.toolTip()
        click(app, d.sidecar)
        assert d.private_note.isVisible() and "原片路径" in d.private_note.text()
        before = d.template.text()
        click(app, d.anonymous)
        assert not d.private_note.isVisible() and not d.variables.isEnabled()
        assert not d.settings().sidecar and not d.sidecar.isEnabled()
        assert d.settings().template == "{num}" and "001.jpg" in d.sample.text()
        assert all("客户姓名" not in d.scope.itemText(i) for i in range(d.scope.count()))
        assert all("客户姓名" not in text for widget in (d.preview.name, d.sample)
                   for text in (widget.text(), widget.toolTip()))
        click(app, d.preview.next)
        assert d.preview.name.text() == "照片 002" and "002.jpg" in d.sample.text()
        assert "sample" not in d.preview.name.toolTip()
        click(app, d.anonymous)
        assert d.private_note.isVisible() and d.settings().sidecar and d.template.text() == before
        d.template.setText("固定名称")
        assert "重名" in d.preview.status.text()
        d.template.setText("CON")
        assert not d.ok.isEnabled()
    finally:
        d.close()
    assert not errors


def test_delivery_warns_about_same_names_and_keeps_the_assigned_suffix(app, studio, paths, tmp_path):
    from pathlib import Path
    from PySide6.QtWidgets import QStyleOptionViewItem
    from qingying.dialogs import ExportPanel

    w, errors = studio
    name = "棚拍精修选片" * 5 + "-0048.png"
    for i, folder in enumerate(("上海", "杭州")):
        parent = tmp_path / folder
        parent.mkdir()
        paths[i] = str(Path(paths[i]).rename(parent / name))
    open_set(app, w, paths)
    d = ExportPanel(w)
    d.show()
    try:
        check = d.preview.status
        assert "2 张重名" in check.text() and "自动编号" in check.text()
        assert "示例" in d.sample.text() and paths[0] == d.preview.name.toolTip()
        click(app, d.preview.number_files)
        assert d.template.text() == "{num}-{name}_Silverlay" and d.preview.number_files.isHidden()
        assert d.template.hasFocus() and "重名" not in check.text()
        QTest.keyClick(d.template, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        assert d.template.text() == "{name}_Silverlay" and d.preview.number_files.isVisible()
        for policy, caption in (("skip", "跳过同名"), ("error", "记录失败"), ("rename", "自动编号")):
            d.policy.setCurrentIndex(d.policy.findData(policy))
            assert caption in check.text()
            assert check.objectName() == ("accent" if policy == "rename" else "deliveryWarning")
        d.scope.setCurrentIndex(1)
        assert "重名" not in check.text()
        d.scope.setCurrentIndex(0)
        assert "2 张重名" in check.text()
        d.template.setText("同名")
        assert "4 张重名" in check.text()
        d.template.setText("a"*91)
        assert "4 张重名" in check.text() and d.preview.number_files.isHidden()
        d.template.setText("{num}-{name}")
        assert "重名" not in check.text()
        d.template.setText("{name}_Silverlay")
        click(app, d.anonymous)
        assert "重名" not in check.text() and not check.toolTip()
        assert d.preview.name.toolTip() == "照片 001" and name not in d.sample.toolTip()
        click(app, d.anonymous)
        assert "2 张重名" in check.text()
        d.directory.setText(str(tmp_path / "成片"))
        assert not (tmp_path / "成片").exists()
        settings = d.settings()
    finally:
        d.close()
    w.start_batch("export", w.job_items(paths), output=settings)
    settle(app, w)
    queue = w.batch_dialog
    assert all(row.status == "done" for row in queue.rows)
    assert not queue.table.wordWrap() and queue.table.textElideMode() == Qt.TextElideMode.ElideMiddle
    option = QStyleOptionViewItem()
    queue.table.itemDelegateForColumn(3).initStyleOption(option, queue.table.model().index(1, 3))
    assert option.textElideMode == Qt.TextElideMode.ElideLeft
    assert queue.table.item(0, 0).text() != queue.table.item(1, 0).text()
    queue.table.setCurrentCell(1, 0)
    app.processEvents()
    output = Path(queue.rows[1].output)
    assert output.name.endswith("_02.jpg") and output.exists()
    assert output.name in queue.detail.toPlainText() and "杭州" in queue.detail.toPlainText()
    assert queue.table.item(1, 0).toolTip() == paths[1]
    queue.table.setCurrentCell(2, 0)
    assert queue.detail.isHidden() and not queue.detail.toPlainText()
    assert not errors


def test_large_delivery_name_check_can_be_superseded_without_exposing_old_results(app, studio, paths,
                                                                               tmp_path, monkeypatch):
    from qingying.dialogs import ExportPanel

    w, errors = studio
    open_set(app, w, paths)
    d = ExportPanel(w)
    d.show()
    try:
        # Use existing thumbnails for the visible frame. Other frames only
        # need an in-memory path and rating, with no file, hash or decode.
        extra = [str(tmp_path / str(i) / "同名.png") for i in range(300)]
        monkeypatch.setattr(w, "records", {**w.records, **{p: {"rating": i%3} for i, p in enumerate(extra)}})
        d.scope.addItem("长选区", [paths[0], *extra])
        d.scope.setCurrentIndex(d.scope.count()-1)
        assert d.preview._name_timer.isActive()
        d.template.setText("{name}-{rating}")
        d.scope.setCurrentIndex(1)
        assert not d.preview._name_timer.isActive()
        QTest.qWait(30)
        assert "重名" not in d.preview.status.text()
        d.scope.setCurrentIndex(d.scope.count()-1)
        wait_for(app, lambda: "300 张重名" in d.preview.status.text())
        d.quality.setValue(88)
        assert not d.preview._name_timer.isActive() and "300 张重名" in d.preview.status.text()
        d.template.setText("{rating}")
        assert d.preview._name_timer.isActive()
        click(app, d.anonymous)
        QTest.qWait(30)
        assert not d.preview._name_timer.isActive() and "重名" not in d.preview.status.text()
        assert "001.jpg" in d.sample.text() and "同名" not in d.sample.toolTip()
    finally:
        d.close()
    assert not errors


def test_large_raw_name_scan_does_not_block_or_relabel_a_new_scope(app, studio, paths, tmp_path, monkeypatch):
    from threading import Event, get_ident
    from qingying import pairing
    from qingying.dialogs import ExportPanel

    w, errors = studio
    open_set(app, w, paths)
    d = ExportPanel(w)
    d.show()
    started, release = Event(), Event()
    threads = []
    candidates = pairing.candidates

    def inspect(files):
        if len(files) > 128:
            threads.append(get_ident())
            started.set()
            release.wait(4)
        return candidates(files)

    try:
        monkeypatch.setattr(pairing, "candidates", inspect)
        extra = [str(tmp_path / str(i) / ("拍摄" + suffix))
                 for i in range(100) for suffix in (".CR3", ".jpg")]
        monkeypatch.setattr(w, "records", {**w.records, **{p: {"rating": 1} for p in extra}})
        d.template.setText("{num}")
        d.scope.addItem("多张同拍文件", [paths[0], *extra])
        index = d.scope.count()-1
        d.scope.setCurrentIndex(index)
        wait_for(app, started.is_set)
        assert threads[0] != get_ident()
        d.scope.setCurrentIndex(1)
        release.set()
        wait_for(app, lambda: d.preview._pair_job is None)
        assert d.delivery_paths() == [paths[0]] and "同名 RAW" not in d.sample.text()
        d.scope.setCurrentIndex(index)
        QTest.qWait(20)
        assert "同名 RAW" in d.sample.text() and len(threads) == 1
        before = d.size(), d.ok.geometry()
        d.template.setText("{name}")
        wait_for(app, lambda: d.preview.number_files.isVisible())
        QTest.qWait(20)
        assert (d.size(), d.ok.geometry()) == before
        assert "200 张重名" in d.preview.status.text()
    finally:
        release.set()
        d.close()
    assert not errors


def test_delivery_receipt_selection_is_rechecked_on_submit_not_on_every_keystroke(app, studio, paths):
    from unittest.mock import patch
    from qingying import export_resume
    from qingying.dialogs import ExportPanel

    w, errors = studio
    open_set(app, w, paths)
    d = ExportPanel(w)
    d.show()
    numbers = {export_resume._identity(p): i for i, p in enumerate(paths, 1)}
    ticket = export_resume.Ticket("recent", d.settings(), False, numbers, 0, 0)
    d.tickets.append(ticket)
    d.recent.addItem("上次交付")
    try:
        with patch.object(ticket, "selected", wraps=ticket.selected) as selected:
            d.recent.setCurrentIndex(1)
            assert "4 张" in d.ok.text()
            calls = selected.call_count
            d.template.setText("{num}-{name}")
            d.quality.setValue(88)
            click(app, d.preview.next)
            assert calls > 0 and selected.call_count == calls
            numbers.pop(export_resume._identity(paths[-1]))
            d.validate()
            assert selected.call_count > calls and "3 张" in d.ok.text()
            assert d.delivery_paths() == paths[:-1]
    finally:
        d.close()
    assert not errors


def test_delivery_dimensions_follow_orientation_crop_and_latest_target(app, studio, paths, monkeypatch):
    from pathlib import Path
    from threading import Event

    from PIL import Image
    from qingying import delivery_ui, framing
    from qingying.dialogs import ExportPanel

    w, errors = studio
    for i, (ending, size, orientation) in enumerate(
            [(".jpg", (480, 320), 6), (".png", (580, 410), 8), (".tif", (200, 800), 1)], 1):
        paths[i] = str(Path(paths[i]).with_suffix(ending))
        exif = Image.Exif()
        exif[274] = orientation
        Image.new("RGB", size).save(paths[i], exif=exif)
    open_set(app, w, paths)
    # Use the dimensions from an already visited photo and its stored crop.
    w.focus_path(paths[2])
    settle(app, w)
    w.portrait["frame"] = {**framing.default_frame(), "turns": 1, "bounds": [0, 0, 1, .5]}
    w.commit()
    w.focus_path(paths[0])
    settle(app, w)
    w.select_visible(force=True)
    wait_for(app, lambda: not w.thumbs.pending and w.thumbs.active is None)
    entered, resume = Event(), Event()
    calls = []
    read = delivery_ui._header_size

    def slow(path):
        calls.append(path)
        if path == paths[1]:
            entered.set()
            assert resume.wait(8)
        return read(path)

    monkeypatch.setattr(delivery_ui, "_header_size", slow)
    d = ExportPanel(w)
    d.show()
    try:
        p = d.preview
        click(app, p.next)
        wait_for(app, entered.is_set)
        click(app, p.next)
        assert "580 × 205" in p.size_label.text()
        click(app, p.next)
        d.resize_check.setChecked(True)
        d.resize_px.setValue(300)
        resume.set()
        wait_for(app, lambda: "75 × 300" in p.size_label.text())
        click(app, p.previous)
        assert "300 × 106" in p.size_label.text()
        click(app, p.previous)
        assert "200 × 300" in p.size_label.text()
        d.resize_px.setValue(800)
        d.template.setText("print-{num}")
        assert "320 × 480" in p.size_label.text()
        assert calls == [paths[1], paths[3]]
        assert d.delivery_paths() == paths and w.current_path == paths[0]
    finally:
        resume.set()
        d.close()
    assert not errors


def test_delivery_size_header_reader_never_loads_the_png_raster(tmp_path, monkeypatch):
    from PIL import Image, PngImagePlugin
    from qingying.delivery_ui import _header_size

    plain, tagged = tmp_path/"plain.png", tmp_path/"portrait.png"
    exif = Image.Exif()
    exif[274] = 8
    image = Image.new("RGB", (450, 300))
    image.save(plain)
    image.save(tagged, exif=exif)

    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected pixel decode")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", unexpected)
    assert _header_size(plain) == (450, 300)
    assert _header_size(tagged) == (300, 450)


def test_delivery_can_check_a_raw_pair_without_changing_the_gallery_master(app, capture):
    from qingying.dialogs import ExportPanel

    w, raw, jpeg = capture
    w.selected = {raw, jpeg}
    w._selection_ui()
    master = w.current_path
    d = ExportPanel(w)
    d.show()
    try:
        p = d.preview
        if p.path != raw:
            click(app, p.next)
        assert p.path == raw
        wait_for(app, lambda: "576 × 384" in p.size_label.text())
        d.resize_check.setChecked(True)
        d.resize_px.setValue(230)
        assert "230 × 153" in p.size_label.text()
        assert w.current_path == master and d.delivery_paths() == w.selected_paths()
    finally:
        d.close()


def test_only_an_explicit_click_opens_the_chosen_delivery_folder(app, studio, paths, tmp_path, monkeypatch):
    from PySide6.QtGui import QDesktopServices
    from qingying import batch

    w, errors = studio
    open_set(app, w, paths)
    urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: urls.append(url) or True)
    out = tmp_path / "成片 2026 #1"
    options = batch.Output(str(out), ".tif", profile="adobergb", max_edge=64, template="{num}")
    w.start_batch("export", w.job_items(paths[:2]), output=options, anonymous=True)
    queue = w.batch_dialog
    assert not queue.folder.isVisible()
    settle(app, w)
    assert queue.folder.isVisible() and not urls
    assert "TIFF" in queue.delivery_note.text() and "16 bit" in queue.delivery_note.text()
    assert "Adobe RGB" in queue.delivery_note.text() and "64 × 43" in queue.table.item(0, 3).text()
    assert str(out) not in queue.folder.toolTip() + queue.delivery_note.text()
    click(app, queue.folder)
    assert len(urls) == 1 and urls[0].isLocalFile() and urls[0].toLocalFile() == str(out)
    out.rename(tmp_path / "moved")
    click(app, queue.folder)
    assert len(urls) == 1 and "无法打开" in queue.edit_note.text()
    assert str(out) not in queue.edit_note.text() and not errors


def test_reviewed_job_copies_update_the_right_queue_rows(app, studio, paths):
    from dataclasses import replace
    from qingying import batch
    from qingying.dialogs import QueueWindow

    w, errors = studio
    open_set(app, w, paths)
    w._batch_mode = "auto"
    queue = QueueWindow(w, "逐张精修")
    first, second = w.job_items(paths[1:3])
    queue.start([first, second])
    queue.update_row(0, 2, batch.Result(first, "working"))
    checked = replace(first, sha256="b"*64)
    complete = batch.Result(checked, "done", updated=checked)
    queue.update_row(1, 2, complete)
    assert queue.table.item(0, 1).text() == "已完成" and queue.bar.value() == 1
    queue.update_row(1, 2, batch.Result(second, "working"))
    queue.update_row(2, 2, batch.Result(replace(second, number=999), "done"))
    assert queue.table.item(1, 1).text() == "处理中"
    result = replace(second, sha256="c"*64)
    warning = batch.Result(result, "warning", updated=result, message="已保留比例")
    queue.finish([complete, warning])
    app.processEvents()
    assert queue.table.item(1, 1).text() == "需复核" and queue.bar.value() == 2
    assert queue.detail.toPlainText() == warning.message
    queue.hide()
    assert not errors


def trial_sheet(w, paths):
    from qingying.trial_dialog import TrialDialog

    panel = AutoPanel(w, len(paths))
    options = panel.options_value()
    everyone = options.pop("all_people")
    sheet = TrialDialog(panel, w.job_items(paths), dict(automatic=options, all_people=everyone))
    sheet.show()
    return sheet


def test_gallery_placeholders_cannot_approve_unseen_photos_and_skips_are_local(
        app, studio, paths, monkeypatch):
    from threading import Event
    from qingying import trial

    w, errors = studio
    open_set(app, w, paths)
    wait_for(app, lambda: all(w.thumbs.get(p) is not None for p in paths))
    gate = Event()
    started = Event()
    original = trial.proof

    def delayed(*args, **kwargs):
        started.set()
        assert gate.wait(8)
        return original(*args, **kwargs)

    monkeypatch.setattr(trial, "proof", delayed)
    sheet = trial_sheet(w, paths)
    try:
        wait_for(app, started.is_set)
        assert "正在试修" in sheet.summary.text()
        assert not sheet.apply.isEnabled() and not sheet.plan.approved()
        for card in sheet.cards:
            assert card.canvas.before is not None and card.canvas.after is None
            assert "缩略图" in card.note.text() and not card.view.isEnabled()
        click(app, sheet.reviewed_only)
        assert not sheet.apply.isEnabled()
        gate.set()
        wait_for(app, sheet.apply.isEnabled)
        assert len(sheet.plan.approved()) == sheet.columns and sheet.page.maximum() > 1
        before = sheet.cards[0].canvas.after
        w.thumbs.changed.emit(paths[0])
        assert sheet.cards[0].canvas.after is before
        click(app, sheet.cards[0].keep)
        assert not sheet.cards[0].view.isVisible() and not sheet.cards[0].canvas.can_drag
        assert f"{sheet.columns-1} 张" in sheet.apply.text()
        assert "跳过未试修" in sheet.summary.text()
        click(app, sheet.apply)
        assert [item.path for item in sheet.result_items] == paths[1:sheet.columns]
        assert set(sheet.result_options["approved"]) == set(paths[1:sheet.columns])
        assert set(w.selected_paths()) == set(paths) and not w.edited
    finally:
        gate.set()
        sheet.close()
        sheet.parent().deleteLater()
    assert not errors


def test_contact_sheet_overview_keeps_the_selected_sitter_and_can_jump_to_an_issue(
        app, studio, paths):
    from dataclasses import replace

    w, errors = studio
    open_set(app, w, paths)
    sheet = trial_sheet(w, paths)
    try:
        wait_for(app, sheet.apply.isEnabled)
        card = sheet.cards[0]
        proof = card.proof
        # Deterministic framing for two review regions on a synthetic photo.
        grouped = replace(proof, regions=((.1, .2, .3, .4), (.7, .1, .9, .3)),
                          identities=("first", "second"), reports=(proof.reports[0],)*2)
        card.display(grouped)
        assert "1 / 2" in card.view.currentText()
        card.view.setCurrentIndex(1)
        assert card.key() == "second" and card.canvas.after.width() < proof.after.width()
        click(app, sheet.review_all)
        assert card.key() == "second" and card.canvas.after.size() == proof.after.size()
        click(app, sheet.review_all)
        assert card.key() == "second" and card.canvas.after.width() < proof.after.width()
        sheet.plan.fail(sheet.plan.items[-1], "测试不可用的原片")
        sheet.refresh()
        assert sheet.revisit.isVisible() and not sheet.apply.isEnabled()
        click(app, sheet.revisit)
        assert sheet.page.value() == sheet.page.maximum()
        failed = next(c for c in sheet.cards if c.item and c.item.path == paths[-1])
        assert "不可用" in failed.note.text() and not failed.canvas.before
        click(app, failed.keep)
        wait_for(app, sheet.apply.isEnabled)
        assert paths[-1] in sheet.plan.excluded and not sheet.revisit.isVisible()
        assert not w.edited
    finally:
        sheet.close()
        sheet.parent().deleteLater()
    assert not errors
