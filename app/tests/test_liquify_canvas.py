"""Real Qt mouse events through a liquid brush, saved recipe, and local renderer."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from qingying.canvas import PhotoCanvas, rgb_image
from qingying.engine import load_document, render
from qingying.recipe import default_params, load_recipe, save_recipe


LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton
MIDDLE = Qt.MouseButton.MiddleButton
NONE = Qt.MouseButton.NoButton


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def canvas(app):
    widget = PhotoCanvas()
    widget.resize(600, 500)
    image = QImage(400, 300, QImage.Format.Format_RGB888)
    image.fill(Qt.GlobalColor.gray)
    widget.set_images(image, image, (400, 300))
    widget.radius = .15
    widget.strength = .75
    widget.tool = "push"
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def point(canvas, x, y):
    rect = canvas.image_rect()
    return QPointF(rect.x()+rect.width()*x, rect.y()+rect.height()*y)


def mouse(canvas, event_type, position, button=NONE, buttons=NONE):
    event = QMouseEvent(event_type, position, QPointF(canvas.mapToGlobal(position.toPoint())),
                        button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(canvas, event)


def press(canvas, x=.4, y=.5):
    mouse(canvas, QEvent.Type.MouseButtonPress, point(canvas, x, y), LEFT, LEFT)


def move(canvas, x, y, buttons=LEFT):
    mouse(canvas, QEvent.Type.MouseMove, point(canvas, x, y), NONE, buttons)


def release(canvas, x=.6, y=.5, button=LEFT, buttons=NONE):
    mouse(canvas, QEvent.Type.MouseButtonRelease, point(canvas, x, y), button, buttons)


def test_release_position_is_recorded_without_any_mouse_move(canvas):
    operations = []
    canvas.liquify_finished.connect(operations.append)
    press(canvas, .4, .45)
    release(canvas, .6, .57)
    assert len(operations) == 1
    assert operations[0]["mode"] == "push_path"
    assert operations[0]["radius"] == .15 and operations[0]["strength"] == .75
    np.testing.assert_allclose(operations[0]["points"][0], [.4, .45], atol=1e-14)
    np.testing.assert_allclose(operations[0]["points"][-1], [.6, .57], atol=1e-14)
    assert not canvas.points and not canvas.display_points


def test_release_is_newer_than_last_motion_and_non_left_release_never_commits(canvas):
    operations = []
    canvas.liquify_finished.connect(operations.append)
    press(canvas)
    move(canvas, .5, .55)
    release(canvas, .53, .55, RIGHT, LEFT)
    release(canvas, .54, .55, MIDDLE, LEFT)
    assert not operations and canvas.points
    release(canvas, .6, .56)
    np.testing.assert_allclose(operations[0]["points"][-1], [.6, .56], atol=1e-14)
    assert len(operations[0]["points"]) == 3  # press, motion, release
    assert len(operations) == 1
    release(canvas, .7, .7)
    assert len(operations) == 1


@pytest.mark.parametrize("mode", ["push", "grow", "shrink", "restore"])
def test_zero_strength_never_creates_an_edit(canvas, mode):
    operations = []
    canvas.liquify_finished.connect(operations.append)
    canvas.tool = mode
    canvas.strength = 0
    press(canvas)
    move(canvas, .6, .5)
    release(canvas)
    assert not operations and not canvas.points


def test_push_click_is_noop_but_radial_click_is_a_valid_operation(canvas):
    operations = []
    canvas.liquify_finished.connect(operations.append)
    for tool in ("push", "grow", "shrink"):
        canvas.tool = tool
        press(canvas)
        release(canvas, .4, .5)
    assert [op["mode"] for op in operations] == ["grow", "shrink"]
    assert all(len(op["points"]) == 1 and op["duration"] >= .4 for op in operations)


@pytest.mark.parametrize("action", ["clear", "change_tool", "zoom", "lost_button"])
def test_cancelled_gesture_leaves_no_stale_edit_or_trail(canvas, action):
    operations, strokes = [], []
    canvas.liquify_finished.connect(operations.append)
    canvas.stroke_finished.connect(strokes.append)
    press(canvas)
    move(canvas, .5, .6)
    if action == "clear":
        canvas.clear()
    elif action == "change_tool":
        canvas.tool = "grow"
    elif action == "zoom":
        canvas.set_native(True)
    else:
        move(canvas, .55, .6, NONE)
    assert not canvas.points and not canvas.display_points
    release(canvas)
    assert not operations and not strokes


def test_middle_pan_cancels_liquify_without_committing(canvas):
    operations = []
    canvas.liquify_finished.connect(operations.append)
    press(canvas)
    mouse(canvas, QEvent.Type.MouseButtonPress, point(canvas, .5, .5), MIDDLE, LEFT | MIDDLE)
    move(canvas, .55, .5, MIDDLE)
    release(canvas, .55, .5, MIDDLE)
    release(canvas)
    assert not operations and not canvas.points and canvas.drag_origin is None


def test_outside_release_clamps_to_image_and_keeps_source_mapping(canvas):
    yy, xx = np.mgrid[0:30, 0:40].astype(np.float32)
    canvas.source_map = np.dstack((xx/39*.8+.1, yy/29*.8+.1))
    operations = []
    canvas.liquify_finished.connect(operations.append)
    press(canvas, .4, .5)
    release(canvas, 1.3, -.2)
    np.testing.assert_allclose(operations[0]["points"][0], [.42, .5], atol=1e-6)
    np.testing.assert_allclose(operations[0]["points"][-1], [.9, .1], atol=1e-6)


def test_long_stroke_still_retains_final_release_endpoint(canvas):
    operations = []
    canvas.liquify_finished.connect(operations.append)
    press(canvas)
    for index in range(2005):
        move(canvas, .45+index*.00005, .5)
    assert len(canvas.points) == 2000
    release(canvas, .8, .7)
    np.testing.assert_allclose(operations[0]["points"][-1], [.8, .7], atol=1e-14)


def _textured(w=400, h=300):
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.dstack((xx/(w-1), yy/(h-1), ((xx//12+yy//12) % 2)*.6+.2))
    return rgb_image(rgb)


def test_push_previews_live_while_dragging_and_saves_only_on_release(canvas, app):
    image = _textured()
    canvas.set_images(image, image, (400, 300))
    operations = []
    canvas.liquify_finished.connect(operations.append)
    canvas.radius = .12
    cache_key = canvas.after.cacheKey()
    app.processEvents()
    before = canvas.grab().toImage()
    press(canvas, .3, .5)
    move(canvas, .5, .5)
    canvas._update_live()  # the 16 ms timer, run now
    app.processEvents()
    during = canvas.grab().toImage()
    assert canvas._live_patch is not None
    probe = point(canvas, .42, .5)
    assert during.pixelColor(round(probe.x()), round(probe.y())) != before.pixelColor(round(probe.x()), round(probe.y()))
    far = point(canvas, .9, .1)
    assert during.pixelColor(round(far.x()), round(far.y())) == before.pixelColor(round(far.x()), round(far.y()))
    assert canvas.after.cacheKey() == cache_key and not operations
    release(canvas, .55, .5)
    assert len(operations) == 1
    assert canvas._live_patch is not None  # held until the real render arrives
    canvas.set_images(image, image, (400, 300))
    assert canvas._live_patch is None


def test_rejected_edit_drops_preview(canvas):
    canvas.set_images(_textured(), _textured(), (400, 300))
    canvas.liquify_finished.connect(lambda _: canvas.drop_live())
    press(canvas, .3, .5)
    move(canvas, .5, .5)
    release(canvas, .55, .5)
    assert canvas._live_patch is None


def test_holding_radial_longer_records_longer_duration(canvas, monkeypatch):
    import qingying.canvas as module
    clock = [100.]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    operations = []
    canvas.liquify_finished.connect(operations.append)
    canvas.tool = "grow"
    for held in (0., 1.5, 9.):
        press(canvas, .5, .5)
        move(canvas, .6, .6)  # radial keeps its centre
        clock[0] += held
        release(canvas, .7, .7)
    assert [op["duration"] for op in operations] == [.4, 1.5, 3.]
    assert all(op["points"] == [[.5, .5]] for op in operations)


def test_restore_and_protect_brushes_emit_their_own_records(canvas):
    operations, protections = [], []
    canvas.liquify_finished.connect(operations.append)
    canvas.protect_finished.connect(protections.append)
    canvas.tool = "restore"
    press(canvas, .3, .5); move(canvas, .4, .5); release(canvas, .5, .5)
    canvas.tool = "protect"
    press(canvas, .3, .4); release(canvas, .3, .4)
    canvas.tool = "unprotect"
    press(canvas, .3, .4); move(canvas, .35, .4); release(canvas, .4, .4)
    assert [op["mode"] for op in operations] == ["restore"]
    assert operations[0]["strength"] == .75 and len(operations[0]["points"]) == 3
    assert [p["mode"] for p in protections] == ["add", "erase"]
    assert set(protections[0]) == {"mode", "points", "radius"}


def test_protection_overlay_shows_only_on_liquify_page(canvas, app):
    image = QImage(400, 300, QImage.Format.Format_RGB888); image.fill(Qt.GlobalColor.gray)
    canvas.set_images(image, image, (400, 300))
    canvas.set_protect([{"mode": "add", "points": [[.5, .5]], "radius": .1}])
    centre = point(canvas, .5, .5)
    canvas.show_protect = False; app.processEvents()
    off = canvas.grab().toImage().pixelColor(round(centre.x()), round(centre.y()))
    canvas.show_protect = True; canvas.update(); app.processEvents()
    on = canvas.grab().toImage().pixelColor(round(centre.x()), round(centre.y()))
    assert on.red() > off.red() and on.blue() < off.blue()


@pytest.mark.parametrize("mode", ["push", "grow", "shrink"])
def test_mouse_operation_changes_render_replays_exactly_and_preserves_source(canvas, tmp_path, mode):
    yy, xx = np.mgrid[0:180, 0:240].astype(np.float32)
    rgb = np.dstack((xx/239, yy/179, ((xx//9+yy//9) % 2)*.6+.2))
    source = tmp_path / "source.png"
    Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(source)
    source_bytes = source.read_bytes()
    doc = load_document(source)
    original_pixels = doc.rgb.copy()
    params = default_params()
    baseline = render(doc, params)
    canvas.set_images(rgb_image(baseline), rgb_image(baseline), (doc.width, doc.height))
    canvas.tool = mode
    operations = []
    canvas.liquify_finished.connect(operations.append)
    press(canvas, .48, .5)
    release(canvas, .56, .54)
    assert len(operations) == 1
    state = {"liquify": operations}
    result = render(doc, params, portrait_state=state)
    assert np.max(np.abs(result-baseline)) > .02
    np.testing.assert_array_equal(result[:20], baseline[:20])
    recipe_file = tmp_path / "edit.json"
    save_recipe(recipe_file, doc, params, portrait_state=state)
    restored = load_recipe(recipe_file)
    replayed = render(doc, restored["params"], portrait_state=restored["portrait_state"])
    np.testing.assert_array_equal(result, replayed)
    np.testing.assert_array_equal(doc.rgb, original_pixels)
    assert source.read_bytes() == source_bytes


def test_regular_stroke_also_keeps_release_position_and_cancel_on_tool_change(canvas):
    strokes = []
    canvas.stroke_finished.connect(strokes.append)
    canvas.tool = "hairline"
    press(canvas)
    release(canvas, .6, .55)
    np.testing.assert_allclose(strokes[0]["points"][-1], [.6, .55], atol=1e-14)
    press(canvas)
    canvas.tool = "hair_cleanup"
    release(canvas)
    assert len(strokes) == 1
