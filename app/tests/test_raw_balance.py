"""Sensor WB, old-recipe compatibility and non-destructive UI bindings."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from qingying import engine, raw_balance as wb, recipe, sync
from qingying.preview_cache import PreviewCache
from tests.test_library_review import app, studio, settle, paths


def camera(make="fuji"):
    samples={
        "fuji": ([569,302,526,0],[1.9434623,.93599457,1.3768547,0],
                 [[1.3426,-.6334,-.1177],[-.4244,1.2136,.2371],[-.058,.1303,.598]]),
        "canon": ([1768,1024,1736,1024],[1.7880862,.93274015,1.4489385,0],
                 [[.9269,-.2012,-.1107],[-.399,1.1762,.2527],[-.0569,.2093,.4913]]),
    }
    shot,daylight,matrix=samples[make]
    return SimpleNamespace(num_colors=3,color_desc=b"RGBG",camera_whitebalance=shot,
                           daylight_whitebalance=daylight,rgb_xyz_matrix=np.array(matrix,dtype=np.float32))


def header(make="fuji"):
    return {"raw":True,**wb.calibration(camera(make))}


def synthetic(path, size=(90,120), make="fuji", value=(.22,.24,.29)):
    raw=np.broadcast_to(np.array(value,dtype=np.float32),(*size,3)).copy()
    raw.flags.writeable=False
    path=Path(path)
    if not path.exists():
        path.write_bytes(b"synthetic sensor bytes")
    meta={"original_width":size[1],"original_height":size[0],**header(make)}
    return engine.Document(str(path),raw,None,"",engine.hash_file(path),meta)


@pytest.mark.parametrize("k",[True,False,-1000,1,1999,12001,"5400",None,float("nan"),3200.5])
def test_invalid_kelvin(k):
    with pytest.raises(ValueError,match="raw_kelvin"):
        recipe.validate_params({"raw_kelvin":k})


def test_schema_defaults_and_legacy_recipe(tmp_path):
    assert recipe.validate_params({})["raw_kelvin"]==0
    for k in (0,2000,5250,6500.,12000):
        result=recipe.validate_params({"raw_kelvin":k})
        assert result["raw_kelvin"]==k and type(result["raw_kelvin"]) is int
    spec=recipe.parameter_schema()["properties"]["raw_kelvin"]
    assert spec["type"]=="integer" and spec["default"]==0
    doc=synthetic(tmp_path/"camera.raf")
    target=tmp_path/"side.json"
    recipe.save_recipe(target,doc,{"raw_kelvin":5250,"temperature":1.5})
    assert recipe.load_recipe(target)["params"]["raw_kelvin"]==5250
    import json
    data=json.loads(target.read_text("utf8"))
    assert data["version"]==5
    plain=json.loads(recipe.recipe_bytes(doc,{"temperature":1.5}))
    assert plain["version"]==4 and "raw_kelvin" not in plain["params"]
    modern=json.loads(recipe.recipe_bytes(doc,{"denoise_luma":10.}))
    assert modern["version"]==5 and "raw_kelvin" not in modern["params"]
    del data["params"]["raw_kelvin"]
    target.write_text(json.dumps(data),"utf8")
    old=recipe.load_recipe(target)["params"]
    assert old["raw_kelvin"]==0 and old["temperature"]==1.5
    assert np.array_equal(engine.render(doc,old),engine.render(doc,{"temperature":1.5}))


@pytest.mark.parametrize("make,expected,red,blue",[
    ("fuji",5250,2.076,1.471), ("canon",5400,1.917,1.553)])
def test_d65_camera_calibration_and_as_shot(make,expected,red,blue):
    meta=header(make)
    assert wb.available(meta) and meta["camera_wb_kelvin"]==expected
    assert wb.settings(meta,0)=={"use_camera_wb":True}
    options=wb.settings(meta,6504)
    assert options["use_camera_wb"] is False
    assert options["user_wb"]==pytest.approx([red,1.,blue,1.],abs=.002)
    for k in (2000,2200,2850,3200,4000,5000,5600,6504,7500,12000):
        gains=wb.settings(meta,k)["user_wb"]
        assert min(gains)==1 and all(np.isfinite(gains)) and gains[1]==gains[3]
        assert abs(wb.estimate_kelvin(wb.illuminant(k))-k)<=50


@pytest.mark.parametrize("name,bad",[
    ("camera_whitebalance",[1,0,1,1]),("camera_whitebalance",[1,1,1,3]),
    ("camera_whitebalance",[float("inf"),1,1,1]),("camera_whitebalance",[1]),
    ("daylight_whitebalance",[1,1,1,0]),("daylight_whitebalance",None),
    ("num_colors",4),("color_desc",b"GBRG"),("rgb_xyz_matrix",np.zeros((4,3))),
    ("rgb_xyz_matrix",np.eye(3)),("rgb_xyz_matrix",np.full((3,3),np.nan)),
])
def test_untrusted_calibrations_do_not_disable_as_shot(name,bad):
    cam=camera()
    setattr(cam,name,bad)
    meta={"raw":True,**wb.calibration(cam)}
    assert not wb.available(meta)
    assert wb.settings(meta,0)=={"use_camera_wb":True}
    with pytest.raises(ValueError,match="校准"):
        wb.settings(meta,5200)
    assert wb.calibration(object())=={}


def test_sync_is_explicit_and_skips_uncalibrated_files(tmp_path):
    source=synthetic(tmp_path/"model.raf")
    target=synthetic(tmp_path/"other.cr3",make="canon")
    current={"exposure":.8,"temperature":4.5,"tint":3.5,"raw_kelvin":7200}
    old=sync.make_preset("旧版光色",{"exposure":.15},["light","color"])
    assert "raw_balance" not in sync.DEFAULT_GROUPS and "raw_kelvin" not in old["values"]
    p,_,warn=sync.apply_preset(current,None,old,doc=target)
    assert p["raw_kelvin"]==7200 and not warn
    selected=sync.make_preset("棚拍",current,["raw_balance"])
    assert selected["values"]=={"raw_kelvin":7200}
    p,_,warn=sync.apply_preset({"temperature":-7.},None,selected,doc=target)
    assert not warn and p["raw_kelvin"]==7200 and p["temperature"]==-7.
    assert wb.settings(target.metadata,7200)!=wb.settings(source.metadata,7200)
    for missing in (None,{},{"raw":False},{"raw":True}):
        p,_,warnings=sync.apply_preset({},None,selected,doc=missing)
        assert p["raw_kelvin"]==0 and "已跳过 RAW" in warnings[0]
    full=sync.make_preset("整体",current,["raw_balance","light"])
    p,_,warnings=sync.apply_preset({},None,full,doc={"raw":False})
    assert p["raw_kelvin"]==0 and p["exposure"]==.8 and p["temperature"]==4.5 and warnings
    incomplete=deepcopy(selected)
    incomplete["values"].pop("raw_kelvin")
    with pytest.raises(ValueError,match="缺少"):
        sync.validate_preset(incomplete)


def test_cache_scope_reuse_no_mutation_and_cancellation(tmp_path,monkeypatch):
    doc=synthetic(tmp_path/"原件.raf")
    before=doc.rgb.copy()
    calls=[]
    def read(path,*,proxy_edge,raw_kelvin):
        calls.append((str(path),raw_kelvin))
        out=doc.rgb.copy()
        out[:,:,0]*=raw_kelvin/6000.
        return out,None,"",dict(doc.metadata)
    monkeypatch.setattr(engine,"_read_raw",read)
    cache=PreviewCache()
    def render(settings):
        return engine.render_with_alpha(doc,settings,cache=cache)[0]
    original=render({})
    assert not calls
    first=render({"raw_kelvin":7100})
    again=render({"raw_kelvin":7100})
    assert len(calls)==1 and np.array_equal(first,again)
    assert np.max(np.abs(first-original))>.03
    changed=render({"raw_kelvin":7100,"temperature":10})
    assert len(calls)==1 and not np.array_equal(changed,first)
    reduced=engine.prepare_preview(doc,60)
    engine.render(reduced,{"raw_kelvin":7100})
    assert len(calls)==1
    second=render({"raw_kelvin":4500})
    assert len(calls)==2 and not np.array_equal(first,second)
    assert np.array_equal(original,render({"raw_kelvin":0}))
    assert np.array_equal(before,doc.rgb) and not doc.rgb.flags.writeable
    with pytest.raises(engine.RenderCancelled):
        engine.render_with_alpha(doc,{"raw_kelvin":3000},cancel_check=lambda:True)
    assert len(calls)==2
    Path(doc.path).write_bytes(b"replacement file")
    with pytest.raises(ValueError,match="原片内容已变更"):
        wb.develop(doc,6500,lambda:None)
    assert len(calls)==2


def test_scoped_grade_uses_same_developed_base(tmp_path,monkeypatch):
    from qingying import regions
    doc=synthetic(tmp_path/"cam.raf")
    def read(*args,**kwargs):
        return doc.rgb.copy()*.55,None,"",dict(doc.metadata)
    monkeypatch.setattr(engine,"_read_raw",read)
    monkeypatch.setattr(regions,"document_regions",lambda doc,**k:(np.zeros(doc.rgb.shape[:2],"f4"),None))
    reference=engine.render(doc,{"raw_kelvin":5700})
    hidden=engine.render(doc,{"raw_kelvin":5700,"grade_scope":"subject","temperature":40})
    assert np.max(np.abs(reference-hidden)) < 5e-6


def test_sensor_cache_matches_uint16_at_native_size(tmp_path,monkeypatch):
    doc=synthetic(tmp_path/"big.raf",(1600,2048))
    codes=np.arange(doc.width*doc.height*3,dtype=np.uint16).reshape(doc.rgb.shape)
    monkeypatch.setattr(engine,"_read_raw",lambda *a,**k:(codes.astype("f4")/65535.,None,"",doc.metadata))
    first=wb.develop(doc,7000,lambda:None)
    assert doc._wb_cache[1].dtype==np.uint16
    first.flat[0]=1.
    assert np.array_equal(wb.develop(doc,7000,lambda:None),codes.astype("f4")/65535.)


def test_neutral_picker_solve_and_boundaries(tmp_path):
    doc=synthetic(tmp_path/"photo.raf")
    p=wb.neutral_patch(doc,[.1,.9],15)
    assert 5400<=p["raw_kelvin"]<=7200
    jpeg=engine.Document("j.jpg",doc.rgb)
    manual=wb.neutral_patch(jpeg,[0.,0.])
    assert "raw_kelvin" not in manual
    assert np.ptp(engine.render(jpeg,manual)[0,0]) < .001
    with pytest.raises(ValueError):
        wb.neutral_patch(jpeg,[.5,.5],5)
    for color in ((.001,.1,.5),(.03,.8,.2),(1.,1.,1.)):
        with pytest.raises(ValueError):
            wb.neutral_patch(engine.Document("x",np.full((20,20,3),color,"f4")),[.5,.5])
    jpeg.alpha=np.zeros(jpeg.rgb.shape[:2],"f4")
    with pytest.raises(ValueError,match="透明"):
        wb.neutral_patch(jpeg,[.5,.5])
    with pytest.raises(ValueError,match="可靠"):
        wb.automatic(jpeg)


def test_high_iso_picker_aggregates_consistent_regions(tmp_path):
    doc=synthetic(tmp_path/"iso.cr3",make="canon",value=(.32,.31,.3))
    doc.metadata["iso_speed"]=32000
    noisy=np.random.default_rng(7309).normal(doc.rgb,.056).astype(np.float32)
    doc.rgb=noisy
    assert 4800<wb.neutral_patch(doc,[.5,.5],31)["raw_kelvin"]<5900
    doc.rgb[:,60:] *= np.array([.2,1.,1.5])
    with pytest.raises(ValueError):
        wb.neutral_patch(doc,[.5,.5],31)


def test_ui_kelvin_commit_only_history_and_switch(app,studio,paths,monkeypatch):
    from qingying.dialogs import Groups
    w,errors=studio
    w.open_paths(paths)
    settle(app,w)
    assert not w.wb_row.isVisible() and not w.params["raw_kelvin"]
    panel=Groups(w,count=2)
    panel.choose(panel.checks)
    assert "raw_balance" not in panel.groups()
    panel.deleteLater()
    w.doc.metadata.update(header())
    def mapped(doc,k,check):
        return doc.rgb.copy()*float(k)/8000.
    monkeypatch.setattr(wb,"_fresh",mapped)
    w._sync_controls()
    w.focus_white_balance()
    assert w.wb_row.isVisible() and w.wb_mode.currentData()==0
    assert w.wb_kelvin.value()==5250 and w.history_index==0
    w.wb_kelvin.setFocus()
    w.wb_kelvin.selectAll()
    QTest.keyClicks(w.wb_kelvin,"6770")
    assert w.params["raw_kelvin"]==0
    QTest.keyClick(w.wb_kelvin,Qt.Key.Key_Return)
    settle(app,w)
    assert w.params["raw_kelvin"]==6770 and w.history_index==1
    panel=Groups(w,count=2)
    panel.choose(panel.checks)
    assert "raw_balance" in panel.groups() and "6770" in panel.checks["raw_balance"].text()
    panel.deleteLater()
    w.wb_mode.setCurrentIndex(w.wb_mode.findData(4000))
    settle(app,w)
    assert w.params["raw_kelvin"]==4000
    w.undo()
    settle(app,w)
    assert w.params["raw_kelvin"]==6770 and w.wb_kelvin.value()==6770
    w.redo()
    settle(app,w)
    assert w.params["raw_kelvin"]==4000
    w.reset_white_balance()
    settle(app,w)
    assert w.params["raw_kelvin"]==0 and w.wb_mode.currentData()==0
    w.focus_path(paths[1])
    settle(app,w)
    assert not w.wb_row.isVisible() and not w.params["raw_kelvin"] and not errors
    with pytest.raises(ValueError,match="校准"):
        engine.render(w.doc,{"raw_kelvin":4200})


def test_native_raw_promotion_keeps_kelvin_entry_and_tiff_delivery(app,studio,tmp_path,monkeypatch):
    """The 100% worker replaces self.doc but does not switch photographs."""
    from qingying import batch
    path = tmp_path / "工作室 甲.cr3"
    path.write_bytes(b"camera A")
    other = tmp_path / "工作室 乙.cr3"
    other.write_bytes(b"camera B")
    def camera_read(src, *, proxy_edge, raw_kelvin=0):
        pixels = np.full((200, 2000, 3), .22, np.float32)
        if raw_kelvin:
            pixels[..., 0] += (raw_kelvin - 5400) / 18000.
        return pixels, None, "", header("canon")
    monkeypatch.setattr(engine, "_read_raw", camera_read)
    w, errors = studio
    w.open_paths([str(path), str(other)])
    settle(app, w)
    w.focus_white_balance()
    initial = w.preview
    assert w.doc.width == 1800 and w.doc.metadata["preview_only"]
    QTest.mouseClick(w.native_button, Qt.MouseButton.LeftButton)
    settle(app, w)
    assert w.render_tier == "full" and w.doc.width == 2000 and w.preview is initial

    def enter(k):
        w.wb_mode.setCurrentIndex(w.wb_mode.findData(-1))
        w.wb_kelvin.setFocus()
        w.wb_kelvin.selectAll()
        QTest.keyClicks(w.wb_kelvin, str(k))
        QTest.keyClick(w.wb_kelvin, Qt.Key.Key_Return)
        settle(app, w)
        assert w.params["raw_kelvin"] == k and w.wb_kelvin.value() == k

    enter(7100)
    assert w.history_index == 1
    w.undo()
    settle(app, w)
    assert w.params["raw_kelvin"] == 0 and w.history_index == 0
    w.redo()
    settle(app, w)
    assert w.params["raw_kelvin"] == 7100
    QTest.mouseClick(w.fit_button, Qt.MouseButton.LeftButton)
    settle(app, w)
    enter(3850)
    w.focus_path(str(other))
    settle(app, w)
    assert w.params["raw_kelvin"] == 0 and w.preview is not initial
    w.focus_path(str(path))
    settle(app, w)
    assert w.params["raw_kelvin"] == 3850
    QTest.mouseClick(w.native_button, Qt.MouseButton.LeftButton)
    settle(app, w)
    enter(6230)
    assert w.render_tier == "full"
    item = w.job_items([w.current_path])[0]
    result = batch.export_item(item, batch.Output(str(tmp_path / "输出"), ext=".tif",
                               depth=16, profile="displayp3", sidecar=True))
    assert result.status == "done" and result.size == (2000, 200)
    assert recipe.load_recipe(result.sidecar)["params"]["raw_kelvin"] == 6230
    saved = engine.load_document(result.output)
    assert saved.metadata["bit_depth"] == 16 and saved.metadata["embedded_icc"]
    expected = engine.render(w.doc, w.params)
    np.testing.assert_allclose(engine.linear_to_srgb(saved.rgb), expected, atol=.0002)
    assert not errors


def test_xtrans_proxy_uses_linear_without_changing_full_processing(tmp_path,monkeypatch):
    import rawpy
    calls=[]
    class XTrans:
        raw_pattern=np.zeros((6,6),dtype=np.uint8)
        sizes=SimpleNamespace(raw_width=620,raw_height=430,width=600,height=400,iwidth=600,iheight=400,flip=0)
        def __enter__(self):
            return self
        def __exit__(self,*_):
            return False
        def postprocess(self,**kwargs):
            calls.append(kwargs)
            assert not kwargs["half_size"]
            return np.full((400,600,3),28000,np.uint16)
    path=tmp_path/"sample.raf"
    path.write_bytes(b"virtual X-Trans sensor")
    monkeypatch.setattr(rawpy,"imread",lambda p:XTrans())
    proxy=engine.load_proxy(path,180)
    full=engine.load_document(path)
    assert proxy.metadata["preview_only"] and proxy.metadata["raw_proxy_method"]=="xtrans_linear"
    assert proxy.metadata["original_width"]==600 and proxy.metadata["original_height"]==400
    assert calls[0]["demosaic_algorithm"]==rawpy.DemosaicAlgorithm.LINEAR
    assert "demosaic_algorithm" not in calls[1] and "raw_proxy_method" not in full.metadata
    assert proxy.rgb.shape==(120,180,3) and np.allclose(proxy.rgb,28000/65535.)
    assert full.rgb.shape==(400,600,3)
    with pytest.raises(ValueError,match="预览代理"):
        engine.export_document(proxy,{},tmp_path/"preview.jpg")


def test_mcp_jpeg_cannot_publish_or_receive_raw_kelvin(tmp_path):
    from tests.test_mcp_server import StdioRPC
    from PIL import Image
    from qingying import catalog
    source=tmp_path/"camera.jpg"
    Image.new("RGB",(130,100),(120,130,134)).save(source)
    rpc=StdioRPC()
    try:
        rpc.initialize()
        data=rpc.structured("open_photo",{"path":str(source),"expected_revision":0})
        rev=data["revision"]
        rpc.call("set_parameters",dict(expected_revision=rev,patch={"raw_kelvin":4500}),expect_error=True)
        assert rpc.structured("get_parameters")["revision"]==rev
        target=tmp_path/"unexpected.qypreset"
        rpc.call("save_preset",dict(path=str(target),name="错误",groups=["raw_balance"],
                                   expected_revision=rev),expect_error=True)
        assert not target.exists()
        preset=sync.make_preset("日光",{"raw_kelvin":5500,"exposure":.5},["raw_balance","light"])
        valid=tmp_path/"sample.qypreset"
        catalog.atomic_json(valid,preset)
        result=rpc.structured("apply_preset",dict(path=str(valid),expected_revision=rev))
        assert "已跳过 RAW" in result["warnings"][0] and result["params"]["raw_kelvin"]==0
        assert result["params"]["exposure"]==.5
    finally:
        rpc.close()


def test_one_pass_is_only_used_for_unambiguous_global_delivery(tmp_path,monkeypatch):
    from qingying import batch
    path=tmp_path/"studio.cr3"
    doc=synthetic(path)
    params={"raw_kelvin":6300,"tint":4.8,"contrast":6.,"shadows":2.}
    frame={"frame":{"bounds":[.04,.09,.94,.8]}}
    item=batch.Item.from_pair(path,doc.source_hash,(params,frame))
    assert wb.delivery_kelvin(item)==6300
    for changing in ({'grade_scope':'subject'},{'skin_protect':1},{'skin_smooth':10},
                     {'hair_gloss':20},{'portrait_style':'none','arm_slim':2}):
        changed=batch.Item.from_pair(path,pair=({**params,**changing},frame))
        assert not wb.delivery_kelvin(changed)
    from dataclasses import replace
    assert not wb.delivery_kelvin(replace(item,state={"masks":[{"amount":1}]}))
    assert not wb.delivery_kelvin(replace(item,state={"face":{"bbox":[.1,.1,.5,.6]}}))
    assert not wb.delivery_kelvin(replace(item,path="test.jpg"))
    calls=[]
    def read(src,*,proxy_edge,raw_kelvin=0):
        calls.append((proxy_edge,raw_kelvin))
        pixels=doc.rgb.copy()
        pixels[:,:,0]*=1.4 if raw_kelvin else 1.
        return pixels,None,"",dict(doc.metadata)
    monkeypatch.setattr(engine,"_read_raw",read)
    fast=batch._open(item,True)
    assert fast.source_hash==doc.source_hash
    assert fast.metadata["raw_decoded_kelvin"]==6300
    out=engine.render_with_alpha(fast,item.params,portrait_state=item.state)[0]
    assert calls==[(None,6300)]
    baseline=engine.render_with_alpha(doc,item.params,portrait_state=item.state)[0]
    assert np.array_equal(baseline,out)
    with pytest.raises(ValueError,match="不一致"):
        engine.render(fast,{"raw_kelvin":6500})
    with pytest.raises(ValueError,match="不一致"):
        engine.render(fast,{})
