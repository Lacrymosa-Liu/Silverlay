"""Canvas event safety during repeated model and project changes."""
from PySide6.QtCore import QEvent, QPersistentModelIndex, Qt

from tests.test_library_review import app, studio


def test_face_selector_keeps_disabled_header_through_model_rebuilds(app,studio):
    w,errors=studio
    selector=w.face_select
    heading=QPersistentModelIndex(selector.model().index(0,0))
    for count in (0,1,3,0,2,1,0):
        w.faces=[{"id":i} for i in range(count)]
        w.portrait["face"]=w.faces[-1] if count else None
        w._sync_face_list()
        # A deleted header can leave a stale Python wrapper at the same
        # address that Qt later gives a queued canvas event.
        assert heading.isValid() and heading.row()==0
        assert not heading.flags() & Qt.ItemFlag.ItemIsEnabled
        assert [selector.itemData(i) for i in range(selector.count())]==[-1,*range(count)]
        assert selector.currentIndex()==count
        assert not selector.signalsBlocked()
    assert not errors


def test_sampler_never_calls_type_on_a_non_event(app,studio):
    w,errors=studio
    class StaleItem:
        def type(self):
            raise AssertionError("Native method called on a stale Qt wrapper")
    w.sample_info.setText("R 125 G 144 B 158")
    assert w.sampler.eventFilter(w.canvas,StaleItem()) is False
    assert w.sample_info.text()
    assert w.sampler.eventFilter(w.canvas,QEvent(QEvent.Type.Leave)) is False
    assert not w.sample_info.text() and not errors


def test_dialog_split_has_reachable_handle_hold_and_transparent_before(app):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtTest import QTest

    from qingying.split_preview import SplitPreview

    image = QImage(300, 300, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    after = image.copy()
    after.fill(QColor("#E8BA77"))
    panel = SplitPreview()
    panel.resize(420, 300)
    panel.set_pair(image, after)
    panel.show()
    panel.setFocus()
    app.processEvents()
    result = panel.grab().toImage()
    assert panel.rect_image.width() == 300
    # Transparent pixels on the left show the same matte as a held original.
    assert result.pixelColor(100, 90).name() == "#101114"
    # A face in the centre has a hairline over it, not a circular button.
    assert result.pixelColor(216, 150).name() == "#e8ba77"
    QTest.keyClick(panel, Qt.Key.Key_BracketLeft)
    assert panel.fraction == .45
    QTest.keyClick(panel, Qt.Key.Key_BracketRight)
    assert panel.fraction == .5
    QTest.mouseClick(panel, Qt.MouseButton.LeftButton, pos=QPoint(1, 100))
    assert panel.fraction * 300 >= 15
    QTest.mouseDClick(panel, Qt.MouseButton.LeftButton, pos=QPoint(90, 110))
    assert panel.fraction == .5
    QTest.keyPress(panel, Qt.Key.Key_Backslash)
    assert panel.hold and panel.grab().toImage().pixelColor(260, 90).name() == "#101114"
    QTest.keyRelease(panel, Qt.Key.Key_Backslash)
    assert not panel.hold
    panel.set_split(False)
    QTest.keyClick(panel, Qt.Key.Key_BracketLeft)
    assert panel.fraction == .5
    panel.close()


def test_magnification_keeps_an_off_centre_inspection_and_the_split(app):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from qingying.canvas import PhotoCanvas

    panel = PhotoCanvas()
    panel.resize(855, 533)
    image = QImage(64, 48, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.gray)
    panel.set_images(image, image, (3600, 2400))
    centre = QPointF(panel.width()/2, panel.height()/2)
    panel.compare = True
    panel.set_zoom(.88)
    panel.offset = QPointF(130, -175)
    panel.split = .47
    assert panel.inspect_person([.08, .14, .13, .23])
    details = panel.point_normalized(centre)
    split = panel.split
    panel.set_native(True)
    assert panel.zoom_native and panel.face_bookmark is not None
    assert all(abs(x-y) < 1e-6 for x, y in zip(panel.point_normalized(centre), details))
    assert abs(panel.split-split) < 1e-6
    for ratio in (2., .25, 4., .5):
        panel.set_zoom(ratio, keep_detail=True)
        assert abs(panel.split-split) < 1e-6
        assert all(abs(x-y) < 1e-6 for x, y in zip(panel.point_normalized(centre), details))
    assert panel.inspect_person(None)
    assert panel.offset == QPointF(130, -175) and panel.zoom_scale == .88 and abs(panel.split-.47) < 1e-6
    # With no loupe, a zoomed and panned inspection should also stay in view.
    details = panel.point_normalized(centre)
    panel.set_native(True)
    assert all(abs(x-y) < 1e-6 for x, y in zip(panel.point_normalized(centre), details))
    panel.set_native(False)
    assert panel.offset.isNull() and panel.zoom_scale is None
    panel.close()


def test_comparison_captions_never_straddle_photo_edges(app):
    from PySide6.QtCore import QRectF
    from qingying.canvas import PhotoCanvas

    canvas = PhotoCanvas()
    canvas.resize(697, 424)
    area = QRectF(canvas.rect())
    for captions in (("原图", "调整后"), ("参照", "试片")):
        canvas.comparison_labels = captions
        for margin in range(-40, 155, 5):
            for top in (0, 14, 42, 90):
                photo = area.adjusted(margin, top, -margin, -top)
                for right in (False, True):
                    badge = canvas._badge_rect(photo, right)
                    assert area.contains(badge)
                    assert photo.contains(badge) or not photo.intersects(badge)
    canvas.close()
