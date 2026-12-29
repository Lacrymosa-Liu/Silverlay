"""Qt scheduling, stale-result rejection, and full-frame style previews."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import copy
import threading
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from qingying import ui
from qingying.canvas import rgb_image
from qingying.engine import load_document, prepare_preview, render_with_alpha
from qingying.recipe import default_params, validate_portrait_state


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for(app,predicate,timeout=8):
    deadline=time.monotonic()+timeout
    while not predicate():
        app.processEvents();time.sleep(.005)
        assert time.monotonic()<deadline,"Qt operation timed out"
    app.processEvents()


def attach(window,path):
    window.doc=load_document(path);window.preview=prepare_preview(window.doc,1800)
    window.fast_preview=prepare_preview(window.doc,960);window.current_path=str(path)
    window.params=default_params();window.portrait=validate_portrait_state(None)
    window.history=[window.snapshot()];window.history_index=0
    window.saved_signature=window.signature();window.needs_render=False
    window._sync_controls();window.last_edit_time=0
    window._refresh_style_thumbnails()


@pytest.fixture
def photo(tmp_path):
    pixels=np.zeros((700,350,3),np.uint8)
    pixels[:350]=[200,40,50];pixels[350:]=[20,60,210]
    path=tmp_path/"photo.png";Image.fromarray(pixels).save(path)
    return path


@pytest.fixture
def window(app,photo,monkeypatch):
    w=ui.MainWindow();errors=[];w.error=errors.append;w.show();attach(w,photo);app.processEvents()
    yield w
    w.thumbnails_active=False;w.thumbnail_generation+=1;w.thumbnail_timer.stop()
    wait_for(app,lambda:w.thumbnail_job is None)
    wait_for(app,lambda:w.active_job is None and not w.jobs and not w.needs_render and not w.timer.isActive() and not w.refine_timer.isActive())
    w.saved_signature=w.signature();w.close();app.processEvents()
    assert not errors


def ready(window):
    return sum(window.card_lists[kind].item(i).data(Qt.ItemDataRole.UserRole+1) is not None
               for kind in window.card_lists for i in range(window.card_lists[kind].count()))


def mock_renderer(monkeypatch,calls,gate=None):
    def render(doc,params,portrait_mask=None,portrait_state=None,*,cancel_check=None,cache=None):
        is_thumb=max(doc.width,doc.height)<=320
        if is_thumb:
            calls.append((doc.path,copy.deepcopy(params),copy.deepcopy(portrait_state)))
            if gate is not None:gate.wait(timeout=5)
            else:time.sleep(.008)
        if cancel_check and cancel_check():raise ui.RenderCancelled()
        return np.full((doc.height,doc.width,3),.3+params["exposure"]*.1,np.float32),doc.alpha
    monkeypatch.setattr(ui,"render_with_alpha",render)


def test_automatic_progressive_previews_are_nonexclusive_and_full_frame(app,window,monkeypatch):
    calls=[];mock_renderer(monkeypatch,calls)
    wait_for(app,lambda:0<ready(window)<26)
    assert window.locked() is False and window.active_job is None and window.jobs==[]
    assert window.sidebar.isEnabled() and window.canvas.isEnabled()
    assert window.tabs.currentIndex()==2
    wait_for(app,lambda:ready(window)==26)
    assert len(window.thumbnail_requests)==26 and not window.thumbnail_errors
    assert all((image.width(),image.height())==(160,320) for image in window.thumbnail_cache.values())
    # The portrait is fit inside a landscape card, leaving both top and bottom intact.
    image=rgb_image(np.concatenate((np.full((160,160,3),[1.,0.,0.]),np.full((160,160,3),[0.,0.,1.])),axis=0).astype(np.float32))
    card=window._thumbnail_icon(image).pixmap(145,92).toImage()
    assert card.pixelColor(72,2).red()>240 and card.pixelColor(72,89).blue()>240
    assert card.pixelColor(2,46).red()<50


def test_visible_filter_cards_are_prioritized(app,window,monkeypatch):
    calls=[];mock_renderer(monkeypatch,calls)
    for _ in range(5):app.processEvents()
    window.tabs.widget(2).verticalScrollBar().setValue(window.tabs.widget(2).verticalScrollBar().maximum())
    app.processEvents()
    wait_for(app,lambda:bool(calls))
    assert calls[0][1]["filter_style"]!="none"


def test_leaving_page_pauses_pending_work_and_return_reuses_cache(app,window,monkeypatch):
    calls=[];mock_renderer(monkeypatch,calls)
    wait_for(app,lambda:ready(window)>0)
    window.nav_buttons[3].click();app.processEvents()
    wait_for(app,lambda:window.thumbnail_job is None)
    saved=set(window.thumbnail_cache);count=len(calls)
    for _ in range(20):app.processEvents();time.sleep(.005)
    assert len(calls)==count and not window.thumbnail_timer.isActive()
    window.nav_buttons[2].click();app.processEvents()
    assert saved.issubset(window.thumbnail_cache)
    wait_for(app,lambda:ready(window)==26)
    count=len(calls)
    window.nav_buttons[0].click();window.nav_buttons[2].click();app.processEvents()
    for _ in range(20):app.processEvents();time.sleep(.005)
    assert len(calls)==count


def test_stale_photo_and_mode_callbacks_cannot_replace_current_cards(app,window,monkeypatch,tmp_path):
    calls=[];gate=threading.Event();mock_renderer(monkeypatch,calls,gate)
    wait_for(app,lambda:bool(calls))
    previous=window.thumbnail_context
    other=tmp_path/"other.png";Image.new("RGB",(480,240),(20,210,30)).save(other)
    attach(window,other);window.params["portrait_mode"]="male";window._refresh_style_thumbnails()
    current=window.thumbnail_context
    assert previous!=current and ready(window)==0
    gate.set();wait_for(app,lambda:ready(window)==26)
    assert window.thumbnail_context==current
    assert all(image.width()==320 and image.height()==160 for image in window.thumbnail_cache.values())
    assert all(c[0]==str(other.resolve()) for c in calls[1:])
    assert all(c[1]["portrait_mode"]=="male" for c in calls[1:])


def test_main_preview_preempts_a_thumbnail_and_no_stale_param_image_is_applied(app,window,monkeypatch):
    calls=[];gate=threading.Event();mock_renderer(monkeypatch,calls,gate)
    wait_for(app,lambda:bool(calls))
    window._param("exposure",.8);window.commit();app.processEvents()
    assert ready(window)==0
    wait_for(app,lambda:window.display_revision==window.revision)
    assert window.thumbnail_job is not None  # the independently running item never locked main rendering
    gate.set();wait_for(app,lambda:ready(window)==26)
    assert all(c[1]["exposure"]==.8 for c in calls[1:])
    assert all(image.pixelColor(0,0).red()==97 for image in window.thumbnail_cache.values())


def test_preview_params_match_click_and_preserve_manual_edits_and_no_makeup(app,window,monkeypatch):
    window.thumbnails_active=False;window.thumbnail_timer.stop()
    window.params.update(exposure=.3,eye_size=12,portrait_mode="neutral",lip_color="original",
                         portrait_style="natural_clear",portrait_style_amount=43,filter_style="bw_soft",filter_amount=61,
                         portrait_style_version=1,skin_algorithm_version=1)
    window.portrait["face"]={"landmarks":[[.5,.5]]*478,"face_count":1}
    expected=window._params_for_style("portrait","sweet_energy")
    monkeypatch.setattr(window,"request_render",lambda:None)
    window._select_style("portrait","sweet_energy");window.refine_timer.stop()
    assert window.params==expected
    assert expected["portrait_style_amount"]==43 and expected["filter_style"]=="bw_soft"
    assert expected["eye_size"]==12 and expected["lip_color"]=="original" and expected["portrait_mode"]=="neutral"
    assert expected["portrait_style_version"]==expected["skin_algorithm_version"]==2
    assert window.controls["eye_size"].number.value()==round(ui.resolve_style_params(expected)["eye_size"])
    assert "实际值" in window.geometry_style_note.text() and "已叠加" in window.geometry_style_note.text()
    assert "眼睛" in window.style_effects.toolTip()
    window.portrait["face"]=None;window._sync_style_effects()
    assert "未生效" in window.style_effects.text()


def test_real_engine_thumbnail_uses_current_full_frame_configuration(app,window):
    window.params.update(exposure=.4,temperature=8,filter_amount=57,lip_color="original")
    window._refresh_style_thumbnails()
    wait_for(app,lambda:ready(window)==26,timeout=15)
    request=next(r for r in window.thumbnail_requests if r[:2]==("filter","bw_classic"))
    params=window._params_for_style("filter","bw_classic")
    assert params==request[3]
    proxy=prepare_preview(window.fast_preview,320)
    rgb,alpha=render_with_alpha(proxy,params,portrait_state=window.portrait)
    expected=rgb_image(rgb,alpha);actual=window.thumbnail_cache[request[2]]
    assert bytes(expected.constBits())==bytes(actual.constBits())
    assert "未应用美颜" in window.card_lists["portrait"].item(0).toolTip()


def test_effective_sliders_materialize_once_and_undo_restores_style(app,window,monkeypatch):
    window.thumbnails_active=False;window.thumbnail_timer.stop()
    monkeypatch.setattr(window,"request_render",lambda:None)
    window.portrait["face"]={"landmarks":[[.5,.5]]*478,"face_count":1}
    window.params.update(portrait_style="sweet_energy",portrait_style_amount=55,portrait_mode="neutral",exposure=.2,filter_style="fresh_mint",filter_amount=48)
    original=copy.deepcopy(window.params);window.history=[window.snapshot()];window.history_index=0
    window._sync_controls()
    expected=ui.resolve_style_params(original)
    assert window.controls["eye_size"].number.value()==round(expected["eye_size"])
    assert window.controls["skin_smooth"].number.value()==round(expected["skin_smooth"])
    window._param("eye_size",0);window.commit();window.refine_timer.stop()
    assert window.params["eye_size"]==0 and window.params["portrait_style"]=="none"
    assert window.params["skin_smooth"]==expected["skin_smooth"]
    assert window.params["filter_style"]=="fresh_mint" and window.params["filter_amount"]==48
    assert "自定义" in window.style_description.text()
    assert len(window.history)==2
    window.undo();window.refine_timer.stop()
    assert window.params==original
    window._param("portrait_style_amount",30);window.refine_timer.stop()
    assert window.params["portrait_style"]=="sweet_energy"
    assert window.controls["eye_size"].number.value()==round(ui.resolve_style_params(window.params)["eye_size"])
    window._hsl("s",0);window.commit();window.refine_timer.stop()
    assert window.params["portrait_style"]=="none" and window.params["hsl"]["red"]["s"]==0


def test_film_presets_are_visible_on_default_editor_and_previews_use_exact_recipe(app,window,monkeypatch):
    from qingying import film_presets
    calls=[];mock_renderer(monkeypatch,calls)
    window.film_available=True
    window._sync_controls()
    assert window.direction_tab=="full" and window.film_quick.isVisible()
    assert window.home_film_presets.count()==7
    window.dir_actions["film"].click()
    app.processEvents()
    assert window.direction_tab=="film" and window.film_presets_box.isVisible()
    assert not window.film_quick.isVisible()
    cards=window.card_lists["film"]
    assert cards.count()==6
    wait_for(app,lambda:all(cards.item(i).data(Qt.ItemDataRole.UserRole+1) for i in range(6)),timeout=15)
    requests=[r for r in window.thumbnail_requests if r[0]=="film"]
    assert len(requests)==6
    for kind,k,_,p,_ in requests:
        assert all(p[key]==value for key,value in film_presets.patch(k).items())
    window.params["skin_smooth"]=28.
    window.params["exposure"]=.3
    window._select_style("film","portrait_portra")
    assert film_presets.selected(window.params)=="portrait_portra"
    assert window.home_film_presets.currentData()=="portrait_portra"
    assert window.params["skin_smooth"]==28. and window.params["exposure"]==.3
    window.dir_actions["full"].click()
    app.processEvents()
    assert window.film_quick.isVisible() and not window.film_presets_box.isVisible()


def test_film_strength_visible_and_all_three_selectors_reflect_custom_or_undone_look(app,window,monkeypatch):
    mock_renderer(monkeypatch,[])
    window.film_available=True
    window._sync_controls()
    combos=(window.home_film_presets,window.smart_film_presets,window.film_presets_combo)
    assert not window.smart_film_strength.isEnabled()
    window.dir_actions["film"].click()
    window._apply_film_preset("portrait_portra")
    assert window.smart_film_strength.isVisible() and window.smart_film_strength.isEnabled()
    assert all(c.currentData()=="portrait_portra" for c in combos)
    assert window.smart_film_strength.number.value()==85
    window.smart_film_strength.number.setValue(55)
    window.commit()
    assert window.params["film_amount"]==55
    assert window.controls["film_amount"].number.value()==55
    assert all(c.currentData() is None and "自定义胶片" in c.currentText() for c in combos)
    window.undo()
    assert window.params["film_amount"]==85
    assert window.smart_film_strength.number.value()==85
    assert all(c.currentData()=="portrait_portra" for c in combos)
    window.undo()
    assert not window.params["film_enabled"] and not window.smart_film_strength.isEnabled()
    assert all("自定义" not in c.currentText() for c in combos)


def test_film_drag_keeps_canonical_cards_and_finishes_on_exact_revision(app,window,monkeypatch):
    calls=[];mock_renderer(monkeypatch,calls)
    window.film_available=True
    window._sync_controls()
    window.dir_actions["film"].click()
    window._apply_film_preset("portrait_portra")
    cards=window.card_lists["film"]

    def finished():
        return (window.canvas.edit_ready and window.display_revision==window.revision
                and all(cards.item(i).data(Qt.ItemDataRole.UserRole+1) for i in range(6)))

    wait_for(app,finished)
    generation=window.thumbnail_generation
    count=len(calls)
    index=window.history_index
    full_syncs=[]
    original=window._sync_controls
    monkeypatch.setattr(window,"_sync_controls",lambda:(full_syncs.append(True),original()))
    slider=window.smart_film_strength.slider
    slider.setSliderDown(True)
    for amount in (65,32,21,44):
        slider.setValue(amount)
        assert window.preview_marker.isVisible()
        assert not window.canvas.edit_ready
        assert window.controls["film_amount"].number.value()==amount
        assert window.history_index==index
    slider.setSliderDown(False)
    wait_for(app,finished)
    assert not full_syncs and not window.preview_marker.isVisible()
    assert window.history_index==index+1
    assert window.thumbnail_generation==generation and len(calls)==count
    assert not cards.selectedItems()
    window.undo()
    wait_for(app,finished)
    assert slider.value()==85 and cards.item(0).isSelected()
    assert window.thumbnail_generation==generation
    # A base exposure change must still invalidate all six previews.
    window._param("exposure",.6);window.commit()
    wait_for(app,finished)
    assert window.thumbnail_generation>generation
    assert all(request[3]["exposure"]==.6 for request in window.thumbnail_requests)


def test_film_is_independent_of_applied_and_mixed_portrait_direction(app,window,monkeypatch):
    from qingying import film_presets, mix
    mock_renderer(monkeypatch,[])
    window.film_available=True
    window.params.update(skin_smooth=7.,exposure=.25)
    original=window.snapshot()
    window._auto_origin=original
    window.params.update(skin_smooth=43.,eye_size=18.,exposure=.4)
    applied=window.snapshot()
    choices={**window._choices(),"scope":"full"}
    window._last_auto=(window.preview,window.current_path,original,applied,choices)
    window.commit()
    assert window._auto_current()
    window._apply_film_preset("portrait_portra")
    assert window._auto_current()
    baseline=window._baseline("full")
    assert baseline[0]["skin_smooth"]==7 and baseline[0]["exposure"]==.25
    assert film_presets.selected(baseline[0])=="portrait_portra"
    # Adjust only skin/geometry instead of stacking an already-applied recipe.
    report={"patch":{"skin_smooth":43.,"eye_size":18.,"exposure":.4}}
    m=mix.Mix(baseline[0],window._with_current_look(applied)[0],report)
    m.set("texture",50.)
    window.params=m.resolve()
    window._last_mix=(window._last_auto,window.snapshot(),dict(m.amounts))
    assert window._mixed() and window._auto_current()
    window._apply_film_preset("air_400h")
    assert window._mixed() and window._auto_current()
    assert window.params["skin_smooth"]==25.
    # Classic portrait style replacement does not revert film to the old state.
    replacement=window._params_for_style("portrait","sweet_energy")
    assert film_presets.selected(replacement)=="air_400h"
    # Manual strength stays with film when the automatic portrait is restored.
    window._param("film_amount",62.)
    window.commit()
    assert window._mixed() and window._auto_current()
    window.restore_direction()
    assert window.params["film_enabled"] and window.params["film_stock"]=="fujifilm_pro_400h"
    assert window.params["film_amount"]==62.
    assert window.params["skin_smooth"]==7. and window.params["exposure"]==.25
    assert window.params["eye_size"]==original[0]["eye_size"]
    assert not window._auto_current()
    # The historical snapshots, including original disabled film, are unmodified.
    assert not original[0]["film_enabled"] and not applied[0]["film_enabled"]
