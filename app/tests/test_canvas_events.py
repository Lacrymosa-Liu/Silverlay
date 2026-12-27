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
