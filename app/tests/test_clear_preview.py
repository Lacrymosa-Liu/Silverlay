"""The main canvas must not exchange resolved pixels for a draft during waits."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import threading

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from qingying import engine, local_masks, ui
from qingying.canvas import _tiled_image, rgb_image
from qingying.live_preview import DragFeedback
from qingying.preview_cache import PreviewCache
from tests.test_library_review import app,studio,settle,wait_for
from tests.test_lut_source import replace_cube


@pytest.fixture
def chart(tmp_path):
    # Repeated thin edges, bright highlights and a two-channel gradient.
    y,x=np.ogrid[:640,:2048]
    pixels=np.empty((640,2048,3),np.uint8)
    pixels[:,:,0]=x//8
    pixels[:,:,1]=36+((x+y)%3)*83
    pixels[:,:,2]=(y*3+x//9)%253
    path=tmp_path/"测试细节.png"
    Image.fromarray(pixels).save(path)
    return str(path)


def show(app,w,chart,native=False):
    w.open_paths([chart])
    settle(app,w)
    w.nav_buttons[3].click()
    if native:
        w.canvas.set_native(True)
    settle(app,w)
    assert w.canvas.edit_ready and w.canvas.after
    assert w.render_tier==("full" if native else "preview")


def exact(w):
    doc=w.doc if w.render_tier=="full" else w.preview
    expected=engine.render_with_alpha(doc,w.params,portrait_state=w.portrait)
    assert w.canvas.source_after==rgb_image(*expected)
    assert w.display_revision==w.revision and w.canvas.edit_ready
    assert w.canvas.interaction is None


def move(app,w,key,value):
    slider=w.controls[key].slider
    if not slider.isSliderDown():
        slider.setSliderDown(True)
    old=w.canvas.interaction
    slider.setValue(round(value*w.controls[key].factor))
    wait_for(app,lambda:w.canvas.interaction is not old and w.canvas.interaction is not None)
    return slider


def pixels(image):
    data=image.convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(data.constBits(),np.uint8).reshape(
        data.height(),data.bytesPerLine())[:,:data.width()*3].reshape(data.height(),data.width(),3).copy()


@pytest.mark.parametrize("native",[False,True])
def test_drag_keeps_precise_pixels_picker_and_original_until_one_exact_commit(
        app,studio,chart,native):
    w,errors=studio
    show(app,w,chart,native)
    c=w.canvas
    edge=2048 if native else 1800
    initial=c.source_after
    before=c.source_before
    old_history=w.history_index
    old_revision=w.display_revision
    old_digest=w.doc.source_hash
    slider=move(app,w,"exposure",.6)
    try:
        patch=c.interaction
        x0,y0,x1,y1=patch.area
        assert (patch.image.width(),patch.image.height())==(x1-x0,y1-y0)
        assert not np.array_equal(pixels(patch.image),pixels(initial)[y0:y1,x0:x1])
        assert c.source_after is initial and c.source_before is before and c.after.width()==edge
        assert w.display_revision==old_revision<w.revision and not c.edit_ready
        assert w.doc.source_hash==old_digest
        # A backup during the same continuous drag cannot add undo steps.
        w.backup_changes()
        wait_for(app,lambda:not w.backup_job)
        assert w.history_index==old_history
        move(app,w,"exposure",.25)
        assert c.source_after is initial and c.source_before is before and not c.edit_ready
        w._show_before(True)
        shown=pixels(c.grab().toImage())
        w._show_before(False)
        assert not np.array_equal(shown,pixels(c.grab().toImage()))
        tapped=[]
        c.point_picked.connect(lambda *a:tapped.append(a))
        c.tool="picker"
        QTest.mouseClick(c,Qt.MouseButton.LeftButton,pos=c.rect().center())
        assert not tapped
        c.tool="pan"
    finally:
        slider.setSliderDown(False)
    settle(app,w)
    assert w.history_index==old_history+1 and w.params["exposure"]==.25
    assert c.source_after.width()==edge and c.source_before.cacheKey()==before.cacheKey()
    exact(w)
    w.undo()
    settle(app,w)
    assert c.source_after==initial and w.history_index==old_history
    if not native:
        assert w.render_cache.view_hits>=1
    w.redo()
    settle(app,w)
    exact(w)
    assert not errors


def test_clipped_highlights_return_during_exposure_drag(app,studio,chart):
    w,errors=studio
    show(app,w,chart,True)
    w._param("exposure",2.)
    w.commit()
    settle(app,w)
    slider=move(app,w,"exposure",0.)
    try:
        patch=w.canvas.interaction
        x0,y0,x1,y1=patch.area
        shown=pixels(patch.image)
        original=pixels(w.canvas.source_before)[y0:y1,x0:x1]
        np.testing.assert_allclose(shown,original,atol=1.)
        assert (pixels(w.canvas.source_after)[y0:y1,x0:x1]==255).sum()>shown.size*.15
    finally:
        slider.setSliderDown(False)
    settle(app,w)
    exact(w)
    assert not errors


def test_late_slider_result_cannot_paint_over_next_photo(app,studio,chart,tmp_path,monkeypatch):
    w,errors=studio
    show(app,w,chart)
    next_image=tmp_path/"下一张.jpg"
    Image.new("RGB",(120,80),"darkred").save(next_image)
    release=threading.Event()
    entered=threading.Event()
    original=DragFeedback.estimate
    shown=[]
    show_patch=w.canvas.set_feedback
    def late(self,kind,params,state,profile,clipping,cancel):
        # Simulate an uninterruptible back-end returning a perfectly valid
        # result after its originating gesture and document have both ended.
        patch=original(self,kind,params,state,profile,clipping,lambda:False)
        entered.set()
        assert release.wait(10)
        return patch
    def audit(patch):
        if patch is not None:shown.append(patch)
        show_patch(patch)
    monkeypatch.setattr(DragFeedback,"estimate",late)
    monkeypatch.setattr(w.canvas,"set_feedback",audit)
    slider=w.controls["exposure"].slider
    slider.setSliderDown(True)
    slider.setValue(11)
    try:
        wait_for(app,entered.is_set)
        slider.setSliderDown(False)
        w.open_paths([str(next_image)])
        assert w.canvas.loading_name==next_image.name
    finally:
        release.set()
    settle(app,w)
    assert not shown and not w.canvas.loading_name
    assert w.current_path==str(next_image) and w.params["exposure"]==0.
    exact(w)
    assert not errors


def test_visible_tile_for_radial_adjustment_and_veto_for_selection_or_pose_change(app,studio,chart):
    w,errors=studio
    show(app,w,chart)
    layer=local_masks.new_mask("radial")
    w.portrait["masks"]=[layer]
    w.active_layer=0
    w.commit()
    w.request_render()
    settle(app,w)
    session=DragFeedback(w.canvas,w.preview)
    p,state=w.snapshot()
    state["masks"][0]["adjust"]["exposure"]=1.
    assert session.plan(p,state)=="delta"
    patch=session.estimate("delta",p,state,w.display_profile,"off",lambda:False)
    edited=pixels(patch.image)
    original=pixels(w.canvas.source_after)
    assert np.array_equal(edited[:30],original[:30])
    assert np.any(edited!=original)
    moved=deepcopy(state)
    moved["masks"][0]["start"]=[.1,.3]
    assert not session.plan(p,moved)
    assert not session.plan({**p,"face_slim":22},state)
    assert not session.plan({**p,"lens_distortion":90},state)
    assert not session.plan(p,{**state,"frame":{"bounds":[0.,0.,.6,.7]}})
    exact(w)
    assert not errors


def test_brush_history_and_overlay_changes_never_insert_a_lower_resolution(
        app,studio,chart,monkeypatch):
    w,errors=studio
    show(app,w,chart,True)
    sizes=[]
    original=w.canvas.set_images
    def observe(before,after,*args):
        sizes.append((before.width(),after.width()))
        return original(before,after,*args)
    monkeypatch.setattr(w.canvas,"set_images",observe)
    w._stroke({"mode":"add","points":[[.44,.3],[.5,.46]],"radius":.07})
    settle(app,w)
    w.mask_check.setChecked(True)
    settle(app,w)
    assert w.canvas.overlay is not None and w.canvas.after.width()==2048
    w.nav_buttons[4].click()
    w.undo()
    settle(app,w)
    w.redo()
    settle(app,w)
    assert sizes and set(sizes)=={(2048,2048)}
    exact(w)
    assert not errors


def test_superseded_native_raw_can_reuse_only_verified_sensor_samples(
        app,studio,tmp_path,monkeypatch):
    path=tmp_path/"样片.cr3"
    path.write_bytes(b"the original camera file")
    w,errors=studio
    def fake(src,*,proxy_edge,raw_kelvin=0):
        return np.full((310,2100,3),.29,"f4"),None,"",{"raw":True}
    monkeypatch.setattr(engine,"_read_raw",fake)
    show(app,w,str(path))
    assert w.doc.metadata["preview_only"]
    received=threading.Event()
    gate=threading.Event()
    calls=[]
    normal=ui.load_document
    def read(source):
        calls.append(source)
        loaded=normal(source)
        received.set()
        assert gate.wait(10)
        return loaded
    monkeypatch.setattr(ui,"load_document",read)
    w.canvas.set_native(True)
    try:
        wait_for(app,received.is_set)
        w._param("exposure",.25)
        w.commit()
    finally:
        gate.set()
    settle(app,w)
    assert len(calls)==1 and w.render_tier=="full" and w.doc.width==2100
    assert w.render_cache.pending_raw is None
    exact(w)
    assert not errors


def test_native_and_history_views_cannot_bypass_lut_content_on_same_timestamp(
        app,studio,chart,tmp_path):
    w,errors=studio
    show(app,w,chart)
    cube=tmp_path/"调色.cube"
    replace_cube(cube)
    w.params.update(lut_path=str(cube),lut_amount=100.)
    w.commit()
    w.request_render()
    settle(app,w)
    original=w.canvas.source_after.copy()
    w.canvas.set_native(True)
    settle(app,w)
    native=w.canvas.source_after.copy()
    replace_cube(cube,True,inplace=True)
    w.request_render()
    settle(app,w)
    assert w.canvas.source_after!=native
    exact(w)
    w.canvas.set_native(False)
    settle(app,w)
    assert w.canvas.source_after!=original
    exact(w)
    assert not errors


def test_display_cache_bounded_and_dropped_on_switch():
    cache=PreviewCache(extra_bytes=1024**2)
    view=QImage(126,123,QImage.Format.Format_RGB888)
    view.fill(Qt.GlobalColor.darkGray)
    sample=np.zeros((14,18,3),np.float32)
    for key in range(12):
        cache.keep_view(key,view,view,sample,{})
        assert cache.view_bytes<=cache.view_limit
    assert not cache.find_view(1) and cache.find_view(11)[2] is sample
    cache.clear()
    assert cache.view_bytes==0 and not cache.find_view(11)


@pytest.mark.parametrize("alpha",[False,True])
def test_tiled_screen_conversion_preserves_rounding_and_pixels(alpha):
    rng=np.random.default_rng(85)
    rgb=rng.uniform(-.1,1.1,(926,1003,3)).astype("f4")
    a=rng.uniform(0.,1.,rgb.shape[:2]).astype("f4") if alpha else None
    base=rgb.copy()
    for linear in (False,True):
        image=_tiled_image(rgb,a,linear=linear)
        channels=4 if alpha else 3
        observed=np.frombuffer(image.constBits(),np.uint8).reshape(
            image.height(),image.bytesPerLine())[:,:channels*image.width()].reshape(*rgb.shape[:2],channels)
        display=engine.linear_to_srgb(rgb) if linear else rgb
        expected=np.rint(np.clip(display,0,1)*255).astype(np.uint8)
        if alpha:expected=np.dstack((expected,np.rint(a*255).astype(np.uint8)))
        np.testing.assert_array_equal(observed,expected)
    np.testing.assert_array_equal(rgb,base)


@pytest.mark.parametrize("native", [False, True])
def test_film_drag_keeps_detail_reuses_endpoints_and_commits_exactly_once(
        app, studio, chart, native, monkeypatch):
    from qingying import film_presets

    w, errors = studio
    show(app, w, chart, native)
    w.params.update(film_presets.patch("air_400h"))
    w.commit()
    w.request_render()
    settle(app, w)
    w._sync_controls()
    c = w.canvas
    baseline = c.source_after
    history = w.history_index
    renders = []
    normal = DragFeedback._small

    def count(self, params, state, cancel):
        renders.append(params["film_amount"])
        return normal(self, params, state, cancel)

    monkeypatch.setattr(DragFeedback, "_small", count)
    slider = move(app, w, "film_amount", 40)
    try:
        first = c.interaction
        assert w._drag_session.plan(w.params, w.portrait) == "film"
        assert c.source_after is baseline and "快速预览" in w.preview_marker.text()
        move(app, w, "film_amount", 12)
        assert c.interaction.image != first.image and renders == [85, 0]
        move(app, w, "film_amount", 85)
        x0, y0, x1, y1 = c.interaction.area
        np.testing.assert_array_equal(pixels(c.interaction.image), pixels(baseline)[y0:y1, x0:x1])
        move(app, w, "film_amount", 98)
        move(app, w, "film_amount", 52)
        assert renders == [85, 0, 100]
        assert w.history_index == history and not c.edit_ready
    finally:
        slider.setSliderDown(False)
    settle(app, w)
    assert w.history_index == history + 1 and w.params["film_amount"] == 52
    exact(w)
    w.undo()
    settle(app, w)
    assert c.source_after == baseline and not errors


def test_film_exposure_and_skin_use_the_active_response_and_veto_spatial_edits(
        app, studio, chart):
    from qingying import film_presets

    w, errors = studio
    show(app, w, chart)
    w.params.update(film_presets.patch("chrome_100"))
    w.commit()
    w.request_render()
    settle(app, w)
    gesture = DragFeedback(w.canvas, w.preview)
    p, state = w.snapshot()
    assert gesture.plan({**p, "exposure": -.3}, state) == "delta"
    assert gesture.plan({**p, "skin_smooth": 60}, state) == "delta"
    for key, value in (("film_grain", 90), ("film_date", True), ("film_enabled", False),
                       ("face_slim", 5), ("lens_distortion", 10), ("film_stock", "kodak_gold_200")):
        assert gesture.plan({**p, "film_amount": 50, key: value}, state) is None
    assert gesture.plan({**p, "film_amount": 50}, {**state, "strokes": [{}]}) is None
    slider = move(app, w, "exposure", -.3)
    assert w.canvas.interaction and not w.canvas.edit_ready
    slider.setSliderDown(False)
    settle(app, w)
    exact(w)
    assert w.params["film_stock"] == p["film_stock"] and not errors


def test_portrait_spatial_preview_uses_the_exact_grid_without_replacing_the_image(
        app, studio, chart, monkeypatch):
    from qingying import batch
    from tests.test_optics import CANON

    def adjust(doc, params, state, faces, **options):
        # Exercise a real spatial operation without requiring face landmarks
        # in this synthetic striped chart.
        patch = {"lens_distortion": options["strength"] / 3}
        return {**params, **patch}, state, {"patch": patch}

    monkeypatch.setattr(batch, "auto_pair", adjust)
    # Supply supported calibration metadata for the synthetic test chart.
    with Image.open(chart) as picture:
        sample = picture.crop((0, 0, 960, 640))
    sample.save(chart)
    w, errors = studio
    w.open_paths([chart])
    settle(app, w)
    w.doc.metadata.update(CANON)
    w.preview.metadata.update(CANON)
    w.balanced_button.click()
    settle(app, w)
    assert not errors and w.canvas.edit_ready
    before = w.canvas.source_after
    history = w.history_index
    hits = w.render_cache.stage_hits["local"]
    slider = w.balanced_strength.slider
    slider.setSliderDown(True)
    try:
        slider.setValue(27)
        wait_for(app, lambda: w.canvas.interaction is not None)
        patch = w.canvas.interaction
        assert w.render_cache.stage_hits["local"] > hits
        assert w.canvas.source_after is before and w.history_index == history
        assert patch.image != before and patch.image.size() == before.size()
    finally:
        slider.setSliderDown(False)
    settle(app, w)
    assert w.canvas.after == patch.image and w.history_index == history + 1
    exact(w)
    assert not errors
