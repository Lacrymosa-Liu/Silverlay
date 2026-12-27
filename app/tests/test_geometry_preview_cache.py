"""Projection cache keys describe geometry, never irrelevant tone/skin strength."""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from qingying import geometry,hair_geometry,ui
from qingying.recipe import default_params
from qingying.styles import materialize_portrait_style


@pytest.fixture
def context(monkeypatch):
    app=QApplication.instance() or QApplication([])
    window=ui.MainWindow();calls=[]
    def project(rgb,face,params,liquify,alpha=None):
        calls.append(rgb.shape)
        return rgb.copy(),None if alpha is None else alpha.copy()
    monkeypatch.setattr(geometry,"apply_geometry",project)
    monkeypatch.setattr(hair_geometry,"apply_hairline",lambda rgb,guide,amount,alpha=None:(rgb.copy(),alpha))
    doc=SimpleNamespace(path="test.png",source_hash="source-one",width=160,height=100)
    state={"face":{"landmarks":[[.4,.3]]*478},"strokes":[],"liquify":[],"hairline":None}
    params=default_params();params.update(portrait_style="natural_clear",portrait_style_amount=73)
    yield window,doc,state,params,calls
    window.close();app.processEvents()


def test_equal_effective_geometry_and_skin_color_edits_reuse_projection(context):
    window,doc,state,params,calls=context
    mask=np.ones((doc.height,doc.width),np.float32)
    first=window._geometry_preview(doc,params,state,mask);count=len(calls)
    baked=materialize_portrait_style(params)
    baked.update(exposure=.5,temperature=20,skin_smooth=95,skin_shine=80)
    second=window._geometry_preview(doc,baked,state,mask)
    assert len(calls)==count and first[0] is second[0]
    assert not second[0].flags.writeable
    with pytest.raises(ValueError):second[0][0,0,0]=1
    before=bytes(second[1].constBits());first[1].fill(0)
    third=window._geometry_preview(doc,baked,state,mask)
    assert bytes(third[1].constBits())==before


@pytest.mark.parametrize("change",["face","stroke","hairline","hair_shift","geometry","liquify","mask","size","source"])
def test_projection_invalidates_only_when_its_inputs_change(context,change):
    window,doc,state,params,calls=context
    state["hairline"]={"points":[[.3,.3],[.7,.3]],"radius":.02}
    mask=np.ones((doc.height,doc.width),np.float32)
    window._geometry_preview(doc,params,state,mask);count=len(calls)
    state=copy.deepcopy(state);params=copy.deepcopy(params)
    if change=="face":state["face"]["landmarks"][0][0]=.41
    elif change=="stroke":state["strokes"].append({"mode":"add","points":[[.5,.5]],"radius":.05})
    elif change=="hairline":state["hairline"]["points"][0][1]=.32
    elif change=="hair_shift":params["hairline_shift"]=12
    elif change=="geometry":params["eye_size"]=18
    elif change=="liquify":state["liquify"].append({"mode":"push","start":[.5,.5],"end":[.52,.5],"radius":.1,"strength":.5})
    elif change=="mask":mask=None
    elif change=="size":doc.width=180;mask=np.ones((doc.height,doc.width),np.float32)
    elif change=="source":doc.source_hash="source-two"
    window._geometry_preview(doc,params,state,mask)
    assert len(calls)>count


def test_cache_is_bounded_and_off_page_edits_do_not_hash_card_configs(context,monkeypatch):
    window,doc,state,params,calls=context
    for width in (160,180,200,220):
        doc.width=width;window._geometry_preview(doc,params,state,None)
    assert len(window.geometry_preview_cache)==3
    assert sorted(key[2] for key in window.geometry_preview_cache)==[180,200,220]
    window.doc=doc;window.thumbnails_active=False
    monkeypatch.setattr(window,"_thumbnail_digest",lambda _:pytest.fail("Hidden cards should not be hashed"))
    window._refresh_style_thumbnails()
    assert not window.thumbnail_timer.isActive()
    window.doc=None
