"""Record real desktop interactions using local photos, without publishing any files.

From app/: python tests/review_editor.py --out /tmp/review photo.jpg [others ...]
The output includes identifiable screenshots and finished photos. Keep it private.
Pass one image for an individual export, two or more for the library and sync dialog.
With --apply-series, apply just the film, then match the master light. Exercise
batch undo and redo before export. No edits are written to the input files.
The export check inspects each target in the dialog, then compares the displayed
dimensions with the files written by the queue, including non-current photos.
Use --live to record actual canvas updates while dragging. Event times measure
new images handed to Qt, not hardware refresh or display FPS.
Use --trial-stock gold_200 to time the selected stock from the welcome screen,
verify all six proofs and undo the trial before the standard editing workflow.
Use --proof to compare two film renders at working size, apply and undo one.
Use --work-area 1920x1000 --scale 1.75 for a simulated 1080p desktop with
80 physical pixels reserved for a taskbar. Only this offscreen process changes.
"""
from __future__ import annotations

import argparse
from contextlib import chdir, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import median
from time import monotonic, sleep
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton, QScrollArea, QToolButton


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def review(app, window, files, dest, size, report, benchmark, portrait_history, apply_series, live,
           trial_stock=None, proof=False):
    from qingying import film_presets, style_cards
    from qingying.dialogs import AutoPanel, ExportPanel, Groups

    errors = []
    window.error = errors.append

    def wait_for(predicate, limit=120):
        end = monotonic() + limit
        while monotonic() < end:
            app.processEvents()
            if errors:
                raise RuntimeError(errors)
            if predicate():
                return
            sleep(.005)
        raise TimeoutError((window.active_job, window.jobs, window.revision, window.display_revision))

    def settle():
        wait_for(lambda: not (window.active_job or window.jobs or window.needs_render
                              or window.timer.isActive() or window.refine_timer.isActive()
                              or window._auto_timer.isActive()))

    def capture(name, widget=window):
        app.processEvents()
        image = widget.grab()
        if not image.save(str(dest / f"{name}.png")):
            raise OSError(name)
        step = {"name": name, "size": widget.size().toTuple(), "pixels": image.size().toTuple()}
        report["steps"].append(step)
        if "work_area" in report:
            width, height = report["work_area"]
            assert widget.width() <= width and widget.height() <= height - 48, (name, step, width, height)
        if widget is window and window.doc and window.canvas.isVisible():
            panel = window.tabs.currentWidget()
            step.update(canvas=window.canvas.size().toTuple(), faces=len(window.faces),
                        photo=window.canvas.image_rect().getRect(),
                        scroll=panel.verticalScrollBar().maximum(),
                        horizontal=panel.horizontalScrollBar().maximum(),
                        history=window.history_index, revision=window.revision,
                        rendered=window.display_revision)
            for key in ("balanced_strength", "auto_shape", "smart_film_strength", "action_row"):
                control = getattr(window, key)
                if control.isVisible():
                    step[key] = [control.visibleRegion().boundingRect().height(), control.height()]
            if window.tiles_area.isVisible():
                step["visible_styles"] = sum(
                    tile.visibleRegion().boundingRect() == tile.rect() for tile in window.tiles)
            if cards.isVisible():
                region = cards.viewport().visibleRegion()
                rects = (cards.visualItemRect(cards.item(i)) for i in range(cards.count()))
                step["visible_films"] = sum(
                    not rect.isEmpty() and region.intersected(rect).boundingRect() == rect for rect in rects)

    def reveal(button):
        # Sending an event directly to a widget outside the viewport can
        # falsely pass. Scroll as required and verify the real hit target.
        parent = button.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(button, 0, 3)
                app.processEvents()
            parent = parent.parentWidget()
        assert button.visibleRegion().contains(button.rect().center()), (
            button.accessibleName(), button.visibleRegion().boundingRect(), button.rect())

    def click(button):
        assert button.isVisible() and button.isEnabled(), button.accessibleName()
        reveal(button)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        app.processEvents()

    def inspect_drag(control, name):
        from qingying import engine
        from qingying.canvas import rgb_image

        track = control.slider
        assert track.isEnabled() and track.isVisible()
        reveal(track)
        canvas = window.canvas
        start = window.signature()
        history = window.history_index
        initial = canvas.source_after
        updates = []
        paint = canvas.set_feedback

        def observe(patch):
            if patch is not None:
                updates.append(round((monotonic() - begin) * 1000))
            paint(patch)

        def point(t):
            return QPoint(6 + round((track.width()-12)*t), track.height()//2)

        with patch.object(canvas, "set_feedback", observe):
            begin = monotonic()
            QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=point(.85))
            try:
                for i in range(1, 31):
                    wait_for(lambda: monotonic() - begin >= .04*i)
                    QTest.mouseMove(track, point(.85 - .70*i/30))
                    app.processEvents()
                moving = len(updates)
                wait_for(lambda: monotonic() - begin >= 1.72)
                if canvas.interaction is not None:
                    assert canvas.source_after is initial and not canvas.edit_ready
                assert window.history_index == history
                capture(name+"-held")
            finally:
                release = monotonic()
                QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=point(.15))
        settle()
        ms = round((monotonic()-release)*1000)
        assert canvas.interaction is None and canvas.edit_ready and window.revision == window.display_revision
        basis = window.doc if window.render_tier == "full" else window.preview
        assert canvas.source_after == rgb_image(*engine.render_with_alpha(
            basis, window.params, portrait_state=window.portrait))
        report.setdefault("gestures", {})[name] = dict(
            updates_ms=updates, during_motion=moving, settle_ms=ms, exact=True,
            history_steps=window.history_index-history)
        capture(name+"-released")
        # A guarded or already neutral adjustment can be a no-op.
        if window.signature() != start:
            assert window.history_index == history+1
            click(window.undo_button)
            settle()
        assert window.signature() == start and window.history_index == history

    def measure_film_drag():
        # Time real mouse-event dispatch plus paint, not photo rendering FPS.
        from PySide6.QtTest import QSignalSpy

        track = window.smart_film_strength.slider
        reveal(track)
        assert track.isEnabled()
        changes = QSignalSpy(track.valueChanged)
        durations = []
        history = window.history_index
        y = track.height() // 2
        start = monotonic()
        QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=QPoint(12, y))
        for i in range(1, 41):
            tick = monotonic()
            point = QPoint(12 + round((track.width()-32)*i/40), y)
            QTest.mouseMove(track, point)
            app.processEvents()
            durations.append(1000*(monotonic()-tick))
        QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=point)
        release = monotonic()
        settle()
        report["film_drag_ms"] = dict(changes=changes.count(), last=track.value(),
                                      steps=len(durations), median=round(median(durations), 2),
                                      p95=round(sorted(durations)[37], 2),
                                      gesture=round(1000*(release-start)),
                                      after_release=round(1000*(monotonic()-release)))
        # A clipped, disabled or ignored drag would look deceptively fast.
        assert changes.count() >= len(durations)-1, report["film_drag_ms"]
        assert window.history_index == history+1
        assert window.params["film_amount"] == track.value()
        assert window.display_revision == window.revision
        capture("05-film-adjusted")
        click(window.undo_button)
        settle()

    delivery_sizes = {}

    def inspect_delivery(dialog):
        p = dialog.preview
        master = window.current_path
        for index, path in enumerate(dialog.delivery_paths()):
            if index:
                click(p.next)
            assert p.path == path and window.current_path == master
            wait_for(lambda: p._reading is None and (not p.photo.pixmap().isNull() or path in window.thumbs.errors))
            assert not p.photo.pixmap().isNull() and "×" in p.size_label.text()
            delivery_sizes[path] = p.size_label.text()
            if index == 1:
                if dialog.settings_scroll:
                    QTest.keyClick(dialog.settings_scroll, Qt.Key.Key_PageDown)
                    app.processEvents()
                for field in (p.photo, p.position, p.size_label, p.output, p.status, dialog.ok):
                    assert field.visibleRegion().boundingRect().size() == field.size()
                capture("12-next", dialog)

    def modal(button, kind, name, export=False, prepare=None, accept=None):
        # Use the actual modal event loop. Record callback errors outside Qt.
        def inspect():
            dialog = QApplication.activeModalWidget()
            try:
                assert isinstance(dialog, kind), type(dialog)
                if export:
                    dialog.directory.setText(str(dest / "exports"))
                if prepare:
                    prepare(dialog)
                capture(name, dialog)
                if export:
                    inspect_delivery(dialog)
                    click(dialog.ok)
                elif accept:
                    click(accept(dialog))
                else:
                    dialog.reject()
            except Exception as exc:
                errors.append(repr(exc))
                if dialog:
                    dialog.reject()

        QTimer.singleShot(180, inspect)
        click(button)
        settle()

    def check_portrait_history():
        from qingying.history_panel import History
        from qingying.mix_ui import Breakdown

        start = window.history_index
        initial = window.signature()
        track = window.balanced_strength.slider
        reveal(track)
        amount = track.value()
        point = QPoint(6+round((track.width()-12)*.55), track.height()//2)
        QTest.mouseClick(track, Qt.MouseButton.LeftButton, pos=point)
        click(window.dir_actions["film"])
        settle()
        assert window.direction_tab == "film"
        click(window.dir_actions["full"])
        assert window._auto_current() and window._last_auto[4]["strength"] == track.value()
        assert window.history_index == start+1 and window.signature() != initial
        capture("03-strength")

        def adjust(dialog):
            if "texture" in dialog.mix.groups:
                dialog.groups.setCurrentIndex(dialog.groups.findData("texture"))
            dialog.amount.number.setValue(45)
            wait_for(lambda: dialog.confirm.isEnabled() and dialog.after is not None)
            report["portrait_history"] = dict(start=amount, adjusted=track.value(),
                                               group=dialog.groups.currentData(), mix=45)

        modal(window.balanced_button, Breakdown, "03-mix", prepare=adjust, accept=lambda d: d.confirm)
        assert window._mixed() and window.history_index == start+2
        mixed = window.signature()
        history = next(b for b in window.tool_rail.findChildren(QToolButton) if b.text() == "历史")

        def choose(dialog):
            dialog.steps.setCurrentRow(start)
            wait_for(dialog.split.isEnabled)
            dialog.split.click()

        modal(history, History, "03-history", prepare=choose, accept=lambda d: d.ok)
        assert window.signature() == initial and track.value() == amount
        for _ in range(2):
            click(window.redo_button)
            settle()
        assert window.signature() == mixed and window._mixed()
        assert window._last_mix[2][report["portrait_history"]["group"]] == 45
        capture("03-redo")
        for _ in range(2):
            click(window.undo_button)
            settle()
        assert window.signature() == initial and window._auto_current() and track.value() == amount

    def check_batch(name, mode):
        queue = window.batch_dialog
        assert window._batch_mode == mode and window.signature() == after
        assert {row.item.path for row in queue.rows} == set(files[1:])
        assert all(row.status in ("done", "warning") for row in queue.rows)
        assert files[0] not in queue.edits and queue.edits
        report[mode] = dict(changed=len(queue.edits),
                            warnings=[row.message for row in queue.rows if row.status == "warning"])
        saved = {path: window.states[path]["snapshot"] for path in queue.edits}
        if mode == "sync":
            assert len(saved) == len(files)-1
            assert all(film_presets.selected(p) == "portrait_portra" and p["exposure"] == 0
                       and p["skin_smooth"] == 0 for p, _ in saved.values())
        capture(name, queue)
        click(queue.undo_batch)
        settle()
        assert queue.undone and window.signature() == after
        assert all(window.states[path]["snapshot"] != pair for path, pair in saved.items())
        capture(name+"-undo", queue)
        click(queue.undo_batch)
        settle()
        assert not queue.undone and window.signature() == after
        assert all(window.states[path]["snapshot"] == pair for path, pair in saved.items())
        click(queue.dismiss)

    def prepare_auto(dialog):
        if apply_series:
            assert dialog.follow.isEnabled()
            reveal(dialog.follow)
            QTest.mouseClick(dialog.follow, Qt.MouseButton.LeftButton,
                             pos=QPoint(9, dialog.follow.height()//2))
            assert dialog.follow.isChecked()
        wait_for(lambda: all(not frame.pixmap().isNull() for frame in dialog.selection.visible_paths.values()))

    cards = window.card_lists["film"]

    def films_ready():
        return all(cards.item(i).data(style_cards.IMAGE) for i in range(6))

    def film_times(start):
        from PySide6.QtGui import QImage

        times = {}

        def ready():
            elapsed = round((monotonic()-start)*1000)
            for i in range(cards.count()):
                item = cards.item(i)
                if item.data(style_cards.IMAGE):
                    times.setdefault(item.data(Qt.ItemDataRole.UserRole), elapsed)
            return len(times) == 6

        wait_for(ready)
        pixels = {}
        for i in range(cards.count()):
            item = cards.item(i)
            image = item.data(style_cards.IMAGE).convertToFormat(QImage.Format.Format_RGBA8888)
            pixels[item.data(Qt.ItemDataRole.UserRole)] = hashlib.sha256(image.constBits()).hexdigest()
        return {"ms": times, "rgba": pixels}

    def check_proofs(dialog):
        from qingying import display_color, engine
        from qingying.canvas import rgb_image

        def ready():
            wait_for(lambda: dialog._errors or dialog._shown == (dialog.reference.currentData(), dialog.stock))
            assert not dialog._errors

        ready()
        assert not dialog.apply.isEnabled()
        grid = dialog.grid
        assert all(grid.viewport().rect().contains(grid.visualItemRect(grid.item(i))) for i in range(6))
        dialog.reference.setCurrentIndex(dialog.reference.findData("night_500t"))
        pos = grid.visualItemRect(grid.item(2)).center()
        QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        ready()
        assert dialog.stock == "gold_200" and dialog.apply.isEnabled()
        capture("05-proof", dialog)
        if dialog.detail.isVisible():
            click(dialog.detail)
        for key, img in zip(dialog._shown, (dialog.canvas.before, dialog.canvas.after), strict=True):
            params = window._params_for_style("film", key)
            exact = rgb_image(*engine.render_with_alpha(window.preview, params, portrait_state=window.portrait))
            assert img == display_color.preview_image(exact, window.display_profile)
        assert window.signature() == after
        report["proof"] = list(dialog._shown)

    window.resize(*size)
    window.show()
    settle()
    capture("01-start")
    if trial_stock:
        click(window.start_films[trial_stock])
        capture("01-stock")
        first, picker, response = window.start_apply, "getOpenFileName", files[0]
    else:
        first = next(b for b in window.findChildren(QPushButton) if b.text() == "导入照片" and b.isVisible())
        picker, response = "getOpenFileNames", files[:1]
    start = monotonic()
    with patch.object(QFileDialog, picker, return_value=(response, "")):
        click(first)
    settle()
    assert window.doc and window.current_path == files[0]
    report["import_s"] = round(monotonic() - start, 3)
    if trial_stock:
        assert window.direction_tab == "film" and film_presets.selected(window.params) == trial_stock
        report["trial"] = dict(stock=trial_stock, **film_times(start))
        capture("01-trial")
        click(window.undo_button)
        settle()
        assert not window.params["film_enabled"] and window.history_index == 0
        click(window.dir_actions["full"])
        start = monotonic()
    if window.portrait.get("face"):
        wait_for(lambda: all(tile.thumbnail or tile.error for tile in window.tiles))
    elif portrait_history:
        raise RuntimeError("The first photo needs a detected face for --portrait-history")
    report["portraits_s"] = round(monotonic() - start, 3)
    capture("02-portrait")
    assert window.canvas.before.save(str(dest / "original.png"))
    if window.portrait.get("face"):
        click(window.balanced_button)
        settle()
        capture("03-applied")
        assert window.canvas.after.save(str(dest / "portrait.png"))
        if live:
            inspect_drag(window.balanced_strength, "03-portrait-drag")
        if portrait_history:
            check_portrait_history()
        click(window.compare_button)
        click(window.face_zoom_button)
        settle()
        capture("04-loupe")
        canvas = window.canvas
        centre = QPointF(canvas.width()/2, canvas.height()/2)
        local = canvas.point_normalized(centre)
        split = canvas.split
        click(window.native_button)
        settle()
        capture("04-native")
        assert canvas.face_bookmark is not None and canvas.zoom_native
        drift = max(abs(a-b) for a, b in zip(local, canvas.point_normalized(centre), strict=True))
        assert drift < 1e-5 and abs(split-canvas.split) < 1e-5
        report["inspection_drift"] = drift
        click(window.face_zoom_button)
        assert canvas.face_bookmark is None
        settle()
        click(window.compare_button)
    contact_start = monotonic()
    click(window.dir_actions["film"])
    report["contact"] = film_times(contact_start)
    before = window.signature()
    cards.scrollToItem(cards.item(0))
    reveal(cards)
    assert cards.viewport().visibleRegion().contains(cards.visualItemRect(cards.item(0)).center())
    QTest.mouseClick(cards.viewport(), Qt.MouseButton.LeftButton,
                     pos=cards.visualItemRect(cards.item(0)).center())
    settle()
    wait_for(films_ready)
    after = window.signature()
    assert before != after
    capture("05-film")
    if proof:
        from qingying.film_review import FilmReview
        index = window.history_index
        modal(window.film_review, FilmReview, "05-proof-detail", prepare=check_proofs, accept=lambda d: d.apply)
        assert window.history_index == index+1 and film_presets.selected(window.params) == "gold_200"
        click(window.undo_button)
        settle()
        assert window.signature() == after
    if live:
        inspect_drag(window.smart_film_strength, "05-film-drag")
    if benchmark:
        measure_film_drag()
        assert window.signature() == after
    assert window.canvas.after.save(str(dest / "film.png"))
    click(window.compare_button)
    capture("06-split")
    click(window.compare_button)
    click(window.nav_buttons[0])
    capture("07-skin")
    click(window.undo_button)
    settle()
    assert window.signature() == before
    click(window.redo_button)
    settle()
    assert window.signature() == after
    if len(files) > 1:
        with patch.object(QFileDialog, "getOpenFileNames", return_value=(files[1:], "")):
            click(window.open_button)
        settle()
        window.focus_path(files[0])
        settle()
        click(window.select_button)
        click(window.mode_buttons[0])
        QTest.qWait(1200)
        capture("08-gallery")
        click(window.mode_buttons[1])
        click(window.nav_buttons[2])
        click(window.dir_actions["full"])
        settle()
        capture("09-multi")
        accept = (lambda d: d.ok) if apply_series else None
        modal(window.sync_button, Groups, "10-sync", accept=accept,
              prepare=(lambda d: click(d.film_only)) if apply_series else None)
        if apply_series:
            check_batch("10-results", "sync")
        modal(window.batch_auto_button, AutoPanel, "11-batch", prepare=prepare_auto, accept=accept)
        if apply_series:
            check_batch("11-results", "auto")
    modal(window.export_button, ExportPanel, "12-export", export=True)
    capture("13-queue", window.batch_dialog)
    assert len(window.batch_log) == len(files)
    for row in window.batch_log:
        assert row["status"] == "done" and digest(row["source"]) == row["sha256"]
        with Image.open(row["output"]) as photo:
            photo.load()
            assert list(photo.size) == row["size"] and photo.info.get("icc_profile")
            size_text = delivery_sizes[row["source"]]
            assert f"{photo.width} × {photo.height} px" in size_text, (row["number"], size_text, photo.size)
            # ICC creation timestamps can vary between otherwise identical exports.
            rgb = hashlib.sha256(photo.convert("RGB").tobytes()).hexdigest()
        report["exported"].append(dict(number=row["number"], size=row["size"], preview=size_text, rgb=rgb,
                                       seconds=row["seconds"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", default="1366x720")
    parser.add_argument("--work-area", help="Physical size after subtracting system bars, e.g. 1920x1000")
    parser.add_argument("--scale", type=float, help="Qt scale factor, used with --work-area")
    parser.add_argument("--benchmark", action="store_true", help="Measure a film strength drag, then undo it")
    parser.add_argument("--trial-stock", help="Import through a film choice, e.g. gold_200")
    parser.add_argument("--proof", action="store_true", help="Compare two film prints in a large split view")
    parser.add_argument("--live", action="store_true", help="Inspect timed portrait and film gestures")
    parser.add_argument("--portrait-history", action="store_true",
                        help="Exercise strength, mix and history dialogs on the first detected portrait")
    parser.add_argument("--apply-series", action="store_true",
                        help="Process selected targets and check batch undo and redo")
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    if args.scale is not None and (not args.work_area or not 0 < args.scale <= 8):
        parser.error("--scale must be in (0, 8] and used with --work-area")
    width, height = map(int, args.size.split("x"))
    files = [str(p.resolve(strict=True)) for p in args.photos]
    if args.apply_series and len(set(files)) < 2:
        parser.error("--apply-series requires at least two distinct photos")
    sources = [digest(file) for file in files]
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    os.environ["SILVERLAY_HOME"] = str(dest / "local")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if args.work_area:
        px, py = map(int, args.work_area.split("x"))
        config = dest / "screen.json"
        config.write_text(json.dumps({"screens": [
            dict(name="Review", x=0, y=0, width=px, height=py,
                 logicalDpi=96, logicalBaseDpi=96, dpr=1.0)]}), encoding="utf-8")
        # Qt's offscreen plugin can abort on non-ASCII platform arguments.
        # Pass just the filename, also avoiding the Windows drive separator.
        os.environ["QT_QPA_PLATFORM"] = f"offscreen:configfile={config.name}"
        os.environ["QT_SCALE_FACTOR"] = str(args.scale or 1)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from main import application, shutdown
    report = {"sources": sources, "steps": [], "exported": []}
    with chdir(dest) if args.work_area else nullcontext():
        app, window = application([])
    try:
        if args.work_area:
            screen = app.primaryScreen()
            area = screen.availableGeometry().size()
            report.update(work_area=area.toTuple(), scale=screen.devicePixelRatio())
            # Match main.py, including room for the native title bar.
            width, height = min(width, area.width()), min(height, area.height()-48)
        review(app, window, files, dest, (width, height), report, args.benchmark,
               args.portrait_history, args.apply_series, args.live, args.trial_stock, args.proof)
        assert sources == [digest(file) for file in files]
        report["verified"] = True
    finally:
        shutdown(app, window)
        (dest / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified {len(files)} export(s). Private results saved in {dest}")


if __name__ == "__main__":
    main()
