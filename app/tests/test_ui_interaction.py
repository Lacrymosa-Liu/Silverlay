"""Real Qt events: scrolling must navigate, never silently edit a photograph."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import time
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QWheelEvent
from PySide6.QtWidgets import QApplication
from qingying.canvas import PhotoCanvas
from qingying.ui import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wheel(widget, delta, position=None):
    pos=position or QPointF(widget.rect().center())
    event=QWheelEvent(pos,QPointF(widget.mapToGlobal(pos.toPoint())),QPoint(),QPoint(0,delta),
                      Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
    QApplication.sendEvent(widget,event)


def test_curve_display_preserves_every_real_knot_and_valid_point_budget(app):
    from qingying.styles import resolve_style_params
    from qingying.recipe import validate_params
    window=MainWindow()
    window.params.update(portrait_style="cream_soft",portrait_style_amount=68.)
    window._sync_controls()
    effective=resolve_style_params(window.params)["curve"]
    shown=window.curve.points
    x=np.linspace(0,1,1001)
    np.testing.assert_allclose(np.interp(x,*np.asarray(shown).T),
                               np.interp(x,*np.asarray(effective).T),atol=1e-15)
    assert set(p[0] for p in effective)<=set(p[0] for p in shown)
    window.params.update(portrait_style="none",portrait_style_amount=0.,
                         curve=[[float(x),float(x**.85)] for x in np.linspace(0,1,32)])
    window._sync_controls()
    assert len(window.curve.points)==32
    validate_params({"curve":window.curve.points})
    window.timer.stop();window.refine_timer.stop();window.thumbnail_timer.stop()
    window.close()


def test_wheel_zooms_about_cursor_and_middle_view_can_pan(app):
    canvas=PhotoCanvas();canvas.resize(900,650);canvas.show()
    image=QImage(1800,1200,QImage.Format.Format_RGB888);image.fill(Qt.GlobalColor.gray)
    canvas.set_images(image,image,(6000,4000));app.processEvents()
    pos=QPointF(520,310);before=canvas.point_normalized(pos)
    old=canvas.scale
    wheel(canvas,120,pos)
    assert canvas.scale>old
    np.testing.assert_allclose(canvas.point_normalized(pos),before,atol=1e-7)
    for _ in range(9):wheel(canvas,120,pos)
    assert canvas.uses_full_resolution
    canvas.set_native(True);assert canvas.scale==1
    canvas.set_native(False);assert canvas.zoom_scale is None
    assert canvas.offset==QPointF()
    canvas.close()


def test_wheel_over_controls_scrolls_sidebar_without_editing(app):
    window=MainWindow();window.resize(1080,720);window.show();window.sidebar.setEnabled(True);window.tabs.setCurrentIndex(5)
    app.processEvents()
    scroll=window.tabs.currentWidget();bar=scroll.verticalScrollBar()
    window.subnav_buttons["眼鼻唇"].click();window.controls["eye_brighten"].setEnabled(True);app.processEvents()
    assert bar.maximum()>0
    for widget,get_value in [(window.controls["eye_brighten"].slider,window.controls["eye_brighten"].slider.value),
                              (window.controls["eye_brighten"].number,window.controls["eye_brighten"].number.value)]:
        widget.setEnabled(True);bar.setValue(0);old=get_value();widget.setFocus();app.processEvents()
        wheel(widget,-120);app.processEvents()
        assert get_value()==old
        assert bar.value()>0
        assert window.tabs.currentIndex()==5
    window.tabs.setCurrentIndex(4);app.processEvents()
    scroll=window.tabs.currentWidget();bar=scroll.verticalScrollBar();bar.setValue(0)
    before=window.hsl_select.currentIndex();wheel(window.hsl_select,-120);app.processEvents()
    assert window.hsl_select.currentIndex()==before and bar.value()>0
    assert len(window.nav_buttons)==9
    assert all(button.isVisible() for button in window.nav_buttons.values())
    window.close()


def test_progressive_preview_reuses_original_and_zoom_needs_no_render(app,tmp_path):
    from PIL import Image
    path=tmp_path/"portrait.png";Image.new("RGB",(2100,1400),(120,140,150)).save(path)
    window=MainWindow();window.error=lambda message:pytest.fail(message);window.show();window.open_paths([str(path)])
    def settle():
        deadline=time.monotonic()+15
        while window.active_job or window.jobs or window.needs_render or window.timer.isActive() or window.refine_timer.isActive():
            app.processEvents();time.sleep(.005)
            assert time.monotonic()<deadline
        app.processEvents()
    settle()
    assert window.render_tier=="preview"
    before=window.canvas.before.cacheKey();revision=window.revision
    wheel(window.canvas,120);app.processEvents()
    assert window.revision==revision and not window.active_job
    window._param("exposure",.5);window.commit();settle()
    assert window.render_tier=="preview"
    assert window.canvas.before.cacheKey()==before
    assert window.display_revision==window.revision
    window.saved_signature=window.signature();window.close()


def test_primary_navigation_stays_selected_when_clicked_again(app):
    window=MainWindow();window.show();window.sidebar.setEnabled(True)
    try:
        assert window.tabs.currentIndex()==2
        assert list(window.nav_buttons)==[2,0,5,1,3,4,6,8,7]
        for index in (0,0,5,5,1,1,6,6,8,8,7,7):
            window.nav_buttons[index].click();app.processEvents()
            assert window.tabs.currentIndex()==index
            assert [i for i,button in window.nav_buttons.items() if button.isChecked()]==[index]
    finally:
        window.close()


def test_liquify_has_dedicated_tools_and_independent_brush_settings(app):
    window=MainWindow();window.show();window.sidebar.setEnabled(True)
    try:
        window.nav_buttons[8].click();app.processEvents()
        window.liquify_size.number.setValue(6.5);window.liquify_strength.number.setValue(42)
        for index,tool in ((9,"push"),(10,"grow"),(11,"shrink")):
            assert window.brush_mode.view().isRowHidden(index)
            window.liquify_buttons[index].click();app.processEvents()
            assert window.tabs.currentIndex()==8 and window.canvas.tool==tool
            assert window.canvas.radius==pytest.approx(.065)
            assert window.canvas.strength==pytest.approx(.42)
            assert [i for i,b in window.liquify_buttons.items() if b.isChecked()]==[index]
        window.nav_buttons[6].click();app.processEvents()
        assert window.canvas.tool=="pan" and not window.tool_status.isVisible()
        assert not any(b.isChecked() for b in window.liquify_buttons.values())
        assert window.brush_size.number.value()==2.5
        assert window.brush_strength.number.value()==70
    finally:
        window.close()


def test_hair_subpages_exit_previous_tool_and_local_menu_has_no_duplicates(app):
    window=MainWindow();window.show();window.sidebar.setEnabled(True)
    try:
        window.nav_buttons[1].click();app.processEvents()
        window.subnav_buttons["手动"].click()
        tools=(("填充发缝",window.fill_button,14,"hair_fill"),
               ("细丝修复",window.cleanup_button,13,"hair_cleanup"),
               ("发际线",window.hairline_button,12,"hairline"))
        for index in (12,13,14):
            assert window.brush_mode.view().isRowHidden(index)
            assert not window.brush_mode.model().item(index).isEnabled()
        for page,entry,index,tool in (*tools,tools[0]):
            window.subnav_buttons[page].click();app.processEvents()
            assert window.canvas.tool=="pan" and window.brush_mode.currentIndex()==0
            assert not window.tool_status.isVisible()
            assert entry.isVisible()
            assert all(not button.isChecked() for _,button,_,_ in tools)
            entry.click();app.processEvents()
            assert window.brush_mode.currentIndex()==index and window.canvas.tool==tool
            assert entry.isChecked() and window.tool_status.isVisible()
            assert window.tabs.currentIndex()==1
        window.nav_buttons[6].click();app.processEvents()
        assert window.canvas.tool=="pan" and window.brush_mode.currentIndex()==0
        assert not window.tool_status.isVisible()
        window.brush_mode.setCurrentIndex(11)
        QApplication.sendEvent(window.brush_mode,QKeyEvent(
            QEvent.Type.KeyPress,Qt.Key.Key_Down,Qt.KeyboardModifier.NoModifier))
        assert window.brush_mode.currentIndex()==11
    finally:
        window.close()


def test_liquify_restore_and_protect_tools_and_overlay_scope(app):
    window=MainWindow();window.show();window.sidebar.setEnabled(True)
    try:
        window.nav_buttons[8].click();app.processEvents()
        assert window.canvas.show_protect
        for index,tool in ((15,"restore"),(16,"protect"),(17,"unprotect")):
            assert window.brush_mode.view().isRowHidden(index)
            window.liquify_buttons[index].click();app.processEvents()
            assert window.tabs.currentIndex()==8 and window.canvas.tool==tool
            assert window.liquify_hint.text()==window.LIQUIFY_HINTS[index]
        window.nav_buttons[4].click();app.processEvents()
        assert window.canvas.tool=="pan" and not window.canvas.show_protect
    finally:
        window.close()
