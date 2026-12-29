"""Large film proofs use the active edit without mutating it during inspection."""
from threading import Event

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QTimer
from PySide6.QtTest import QTest

from qingying import display_color, engine, film_presets, style_cards
from qingying.canvas import rgb_image
from qingying.film_review import FilmReview
from tests.test_library_review import app, settle, studio, wait_for


@pytest.fixture
def editor(app, studio, tmp_path):
    w, errors = studio
    source = tmp_path / "proof.png"
    chips = Image.new("RGBA", (352, 442), (80, 113, 97, 255))
    chips.paste((251, 253, 255, 255), (0, 0, 352, 100))
    chips.paste((0, 0, 0, 180), (0, 380, 352, 442))
    chips.save(source)
    w.resize(900, 420)
    w.open_paths([str(source)])
    settle(app, w)
    w._param("exposure", .45)
    w.commit()
    settle(app, w)
    w.dir_actions["film"].click()
    grid = w.card_lists["film"]
    wait_for(app, lambda: all(grid.item(i).data(style_cards.IMAGE) for i in range(6)))
    assert w.film_review.visibleRegion().contains(w.film_review.rect().center())
    yield w
    assert not errors


def choose(d, i):
    item = d.grid.item(i)
    rect = d.grid.visualItemRect(item)
    assert d.grid.viewport().rect().contains(rect)
    QTest.mouseClick(d.grid.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    assert d.stock == d._ids[i]


def ready(app, d):
    wait_for(app, lambda: d._errors or d._shown == (d.reference.currentData(), d.stock))
    assert not d._errors


def expected(w, params):
    photo = rgb_image(*engine.render_with_alpha(w.preview, params, portrait_state=w.portrait))
    return display_color.preview_image(photo, w.display_profile)


def test_film_review_from_sidebar_cancels_or_commits_one_exact_print(app, editor):
    w = editor
    original, index, main = w.signature(), w.history_index, w.canvas.after
    errors = []
    results = []

    def inspect():
        d = app.activeModalWidget()
        try:
            assert isinstance(d, FilmReview)
            d.resize(868, 420)
            QTest.qWait(45)
            assert d.height() == 420
            ready(app, d)
            assert d.canvas.before == main
            assert all(d.grid.viewport().rect().contains(d.grid.visualItemRect(d.grid.item(i))) for i in range(6))
            assert all(b.visibleRegion().boundingRect().size() == b.size() for b in (d.reference, d.apply, d.cancel))
            assert d.detail.isHidden()
            d.reference.setCurrentIndex(d.reference.findData("night_500t"))
            choose(d, 1)
            ready(app, d)
            d.canvas.set_zoom(2.)
            QTest.keyClick(d.canvas, Qt.Key.Key_BracketRight)
            split = d.canvas.split
            assert split > .5
            QTest.keyClick(d.canvas, Qt.Key.Key_Right)
            ready(app, d)
            assert d.stock == "gold_200" and d.canvas.zoom_scale == 2.
            assert d.canvas.split == pytest.approx(split)
            assert d.canvas.before == expected(w, w._params_for_style("film", "night_500t"))
            assert d.canvas.after == expected(w, w._params_for_style("film", "gold_200"))
            assert d.canvas.after.hasAlphaChannel()
            QTest.keyPress(d.canvas, Qt.Key.Key_Backslash)
            assert d.canvas.original and not d.apply.isEnabled()
            QTest.keyRelease(d.canvas, Qt.Key.Key_Backslash)
            assert not d.canvas.original and d.apply.isEnabled()
            assert w.signature() == original and w.history_index == index and w.canvas.after == main
            results.append(d.canvas.after)
            if len(results) == 1:
                QTest.keyClick(d.canvas, Qt.Key.Key_Escape)
            else:
                QTest.keyClick(d.canvas, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
            assert not d.isVisible()
        except BaseException as exc:
            errors.append(exc)
            if d:
                d.reject()

    for n in (1, 2):
        QTimer.singleShot(45, inspect)
        QTest.mouseClick(w.film_review, Qt.MouseButton.LeftButton)
        if errors:
            raise errors[0]
        assert len(results) == n
        settle(app, w)
        if n == 1:
            assert w.signature() == original and w.history_index == index
    assert w.history_index == index+1 and w.canvas.after == results[0] == results[1]
    assert w.params["exposure"] == .45 and film_presets.selected(w.params) == "gold_200"
    w.undo_button.click()
    settle(app, w)
    assert w.signature() == original and w.canvas.after == main
    w.redo_button.click()
    settle(app, w)
    assert w.canvas.after == results[1]


def test_applied_stock_has_clean_reference_and_does_not_apply_twice(app, editor):
    w = editor
    w._apply_film_preset("gold_200")
    settle(app, w)
    w.set_clipping("both")
    settle(app, w)
    d = FilmReview(w)
    d.show()
    try:
        ready(app, d)
        assert d.stock == "gold_200" and d.reference.currentData() == "off"
        assert not d.apply.isEnabled()
        assert d.canvas.after == expected(w, w.params)
        assert d.canvas.before == expected(w, {**w.params, "film_enabled": False})
        assert d.matches(w)
        w.params["exposure"] += .2
        assert not d.matches(w)
    finally:
        d.reject()
        d.deleteLater()


def test_cancel_or_replace_busy_proof_does_not_wait_or_show_superseded_frame(app, editor, monkeypatch):
    w = editor
    original, index = w.signature(), w.history_index
    gate, started = Event(), Event()
    render = engine.render_with_alpha

    def delayed(*args, **kwargs):
        started.set()
        assert gate.wait(10)
        # Simulate a backend that returns late despite a cancellation request.
        kwargs.pop("cancel_check", None)
        return render(*args, **kwargs)

    monkeypatch.setattr(engine, "render_with_alpha", delayed)
    d = FilmReview(w)
    d.show()
    try:
        wait_for(app, started.is_set)
        choose(d, 3)
        choose(d, 5)
        assert not d.apply.isEnabled()
        gate.set()
        ready(app, d)
        assert d.stock == "chrome_100" and "portrait_portra" not in d._images
        assert d.canvas.after == expected(w, w._params_for_style("film", d.stock))
        started.clear()
        gate.clear()
        choose(d, 4)
        wait_for(app, started.is_set)
        assert "仍显示" in d.status.text() and not d.apply.isEnabled()
    finally:
        d.reject()
        d.deleteLater()
        QCoreApplication.sendPostedEvents(d, QEvent.Type.DeferredDelete)
        gate.set()
    assert w.thumbnail_pool.waitForDone(20_000)
    app.processEvents()
    assert w.signature() == original and w.history_index == index


def test_a_failed_print_can_be_retried_without_applying(app, editor, monkeypatch):
    w = editor
    render, original = engine.render_with_alpha, w.signature()

    def fail(*args, **kwargs):
        raise ValueError("Unavailable proof")

    monkeypatch.setattr(engine, "render_with_alpha", fail)
    d = FilmReview(w)
    d.show()
    try:
        wait_for(app, lambda: d.retry.isVisible())
        assert "Unavailable proof" in d.status.toolTip() and not d.apply.isEnabled()
        monkeypatch.setattr(engine, "render_with_alpha", render)
        QTest.mouseClick(d.retry, Qt.MouseButton.LeftButton)
        ready(app, d)
        assert d.retry.isHidden() and d.apply.isEnabled()
        assert w.signature() == original
    finally:
        d.reject()
        d.deleteLater()
