"""Conservative capture pairing, scope isolation and Qt selection safety."""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from qingying import engine, pairing, recipe
from qingying.dialogs import ExportPanel
from tests.test_library_review import app, studio, settle, wait_for, check_selection
from tools.verify_windows_runtime import check_raw_chart

META = dict(camera_make="Canon", camera_model="EOS R50", lens_model="EF-S18-55mm f/3.5-5.6 IS",
            captured_at="2023-06-22T09:20:01", subsecond="12", iso_speed=100., shutter_speed=1/80,
            aperture=5.6, focal_length=35., image_id="a"*32)
GRAY = np.random.default_rng(21389).normal(118, 32, (128,192)).astype("f4")


def test_candidates_keep_folder_stem_and_ambiguity():
    names = ["A/AB.RAF", "A/ab.JPG", "B/ab.CR3", "B/ab.jpeg", "B/ab.JPG", "C/ab.RAF",
             "D/ab.JPG", "A/ab (1).jpg", "A/ab.tif", "A/ab.png", "A/ab.raw.txt"]
    actual = pairing.candidates(names)
    canonical = [[str(Path(p)) for p in row] for row in (names[0:1], names[1:2], names[2:3], names[3:5])]
    assert actual == [tuple(canonical[:2]), tuple(canonical[2:])]
    skipped = pairing.scan(names[2:])
    assert len(skipped.issues)==1 and "多个同名" in skipped.issues[0].reason


def test_exif_image_id_and_fraction_are_only_local(tmp_path):
    source=tmp_path/"A.jpg"
    ex=Image.Exif()
    ex[271]="Canon"
    ex[272]="Canon EOS R50"
    ex[306]="2023:06:22 09:20:01"
    ex[37521]="1200"
    ex[42016]="A"*32
    ex[34855]=100
    ex[37386]=35
    Image.fromarray(np.clip(GRAY,0,255).astype("u1")).save(source,exif=ex)
    meta,ratio,gray=pairing._inspect(str(source),False)
    assert ratio==1.5 and gray.shape==GRAY.shape
    assert meta["subsecond"]=="12" and meta["image_id"]=="a"*32
    pairing._check_capture(META,meta)
    assert "image_id" not in engine.load_document(source).metadata
    Image.new("L",(70,75)).save(source)
    with pytest.raises(ValueError,match="太小"):
        pairing._inspect(str(source),False)
    Image.new("L",(180,180)).save(source,format="PNG")
    with pytest.raises(ValueError,match="JPEG"):
        pairing._inspect(str(source),False)


@pytest.mark.parametrize("changed,reason",[
    ({"camera_make":""},"机身"), ({"camera_model":"EOS R50 V"},"型号"),
    ({"camera_make":"FUJIFILM"},"厂商"), ({"captured_at":""},"缺少拍摄"),
    ({"captured_at":"2023-06-22T09:20:02"},"时间不一致"),
    ({"subsecond":"121"},"时间不一致"), ({"image_id":"b"*32},"标识不一致"),
    ({"lens_model":"EF-S18-135mm"},"镜头"), ({"iso_speed":125},"感光度"),
    ({"shutter_speed":1/60},"快门"), ({"aperture":6.3},"光圈"), ({"focal_length":32},"焦距"),
    ({"shutter_speed":None,"aperture":None,"focal_length":None},"不足两项"),
])
def test_capture_crosschecks(changed,reason):
    with pytest.raises(ValueError,match=reason):
        pairing._check_capture(META,{**META,**changed})


def test_same_frame_vetoes_movement_even_with_large_static_background():
    assert pairing._check_scene(GRAY,GRAY*1.01+2)[0]>.999
    with pytest.raises(ValueError,match="太少"):
        pairing._check_scene(GRAY,np.full_like(GRAY,80))
    with pytest.raises(ValueError,match="方向"):
        pairing._check_scene(GRAY,GRAY.T)
    with pytest.raises(ValueError,match="轮廓"):
        pairing._check_scene(GRAY,GRAY[:,::-1].copy())
    moving=GRAY.copy()
    moving[32:39,36:44]+=40
    with pytest.raises(ValueError,match="局部"):
        pairing._check_scene(GRAY,moving)


def write_pair(tmp_path,stem="IMG01"):
    raw,jpeg=[tmp_path/(stem+ext) for ext in (".CR3",".JPG")]
    raw.write_bytes(b"fixture")
    jpeg.write_bytes(b"companion")
    return str(raw),str(jpeg)


def mock_capture(path,is_raw):
    return dict(META),1.5,GRAY.copy()


def test_scan_only_succeeds_if_source_is_unchanged(tmp_path,monkeypatch):
    raw,jpeg=write_pair(tmp_path)
    # Missing or malformed inputs must not abort verification of other groups.
    assert pairing.scan([raw,jpeg]).issues
    monkeypatch.setattr(pairing,"_inspect",mock_capture)
    assert pairing.scan([raw,jpeg],{raw:"f"*64}).issues
    expected={p:engine.hash_file(p) for p in (raw,jpeg)}
    matched=pairing.scan([raw,jpeg],expected)
    assert len(matched.pairs)==1 and not matched.issues
    pair=matched.pairs[0]
    assert pair.current()
    assert pair.other(raw)==jpeg and pair.other(jpeg)==raw
    with pytest.raises(ValueError):
        pair.other("unrelated.png")
    def changing(path,is_raw):
        if not is_raw:
            Path(raw).write_bytes(b"replaced after initial verification")
        return mock_capture(path,is_raw)
    monkeypatch.setattr(pairing,"_inspect",changing)
    assert "发生变化" in pairing.scan([raw,jpeg]).issues[0].reason
    assert not pair.current()
    Path(raw).unlink()
    assert not pair.current()


def test_scan_progress_cancel_and_partial_results(tmp_path,monkeypatch):
    paths=sum((list(write_pair(tmp_path,str(i))) for i in range(3)),[])
    def one_failure(path,is_raw):
        if path==paths[3]:
            raise OSError("I/O interrupted")
        return mock_capture(path,is_raw)
    monkeypatch.setattr(pairing,"_inspect",one_failure)
    progress=[]
    assert pairing.scan(paths,cancel=lambda:len(progress)==2,
                        progress=lambda *p:progress.append(p)) is None
    assert progress==[(1,3),(2,3)]
    result=pairing.scan(paths)
    assert [p.raw for p in result.pairs]==[paths[0],paths[4]]
    assert result.issues[0].paths==tuple(paths[2:4])


def test_projection_respects_filter_order_and_choice(tmp_path,monkeypatch):
    a,j=write_pair(tmp_path,"a")
    b,k=write_pair(tmp_path,"b")
    paths=[j,"extra.png",a,b,k]
    monkeypatch.setattr(pairing,"_inspect",mock_capture)
    index=pairing.lookup(pairing.scan(paths).pairs)
    assert pairing.project(paths,index,"raw")==["extra.png",a,b]
    assert pairing.project(paths,index,"jpeg")==[j,"extra.png",k]
    assert pairing.project(paths,index,"raw",{a:j},expanded=b)==[j,"extra.png",b,k]
    assert pairing.project(paths,index,"both")==paths
    assert pairing.project([j,b],index,"raw")==[j,b]
    assert pairing.project([j,b],index,"jpeg")==[j,b]
    with pytest.raises(ValueError):
        pairing.project(paths,index,"wrong")


@pytest.fixture
def capture(app,studio,tmp_path,monkeypatch):
    # Exercise real DNG/JPEG decoders and thumbnails. The chart has no EXIF,
    # so substitute only the capture-inspection result. verify_pairs.py runs
    # the full scanner against actual camera RAWs without this substitution.
    w,errors=studio
    folder=tmp_path/"客户原件"
    folder.mkdir()
    check_raw_chart(engine,folder,{},verbose=False)
    raw=str(next(folder.glob("*.dng")))
    jpeg=str(Path(raw).with_suffix(".jpg"))
    Image.fromarray(np.clip(GRAY,0,255).astype("u1")).convert("RGB").save(jpeg)
    monkeypatch.setattr(pairing,"_inspect",mock_capture)
    w.open_paths([str(folder)])
    settle(app,w)
    assert set(w.shown)=={raw,jpeg} and not w.pairs.active
    assert not errors
    return w,raw,jpeg


def switch_on(app,w):
    QTest.mouseClick(w.pair_toggle,Qt.MouseButton.LeftButton)
    wait_for(app,lambda:w.pairs.job is None)
    settle(app,w)
    assert w.pairs.active


def test_fold_split_filtered_target_and_rating_history(app,capture,studio):
    w,raw,jpeg=capture
    w.selected={jpeg}
    w._selection_ui()
    switch_on(app,w)
    assert w.shown==[jpeg] and w.pair_switch.isVisible()
    check_selection(w,[jpeg])
    w.pairs.show_mode("raw")
    check_selection(w,[raw])
    w.mark_photos("rating",3)
    assert w.records[raw]["rating"]==3 and w.records[jpeg]["rating"]==0
    w.pairs.sync_rating(True)
    w.mark_photos("rating",5)
    assert w.records[raw]["rating"]==w.records[jpeg]["rating"]==5
    w.undo_mark()
    assert w.records[raw]["rating"]==3 and w.records[jpeg]["rating"]==0
    w.redo_mark()
    assert w.records[raw]["rating"]==w.records[jpeg]["rating"]==5
    w.mark_photos("flag","keep",[jpeg])
    w.mark_photos("label",2,[jpeg])
    assert w.records[raw]["flag"]=="none" and w.records[raw]["label"]==0
    w.apply_filter("keep")
    assert w.shown==[jpeg]
    dlg=ExportPanel(w)
    dlg.pair_policy.setCurrentIndex(dlg.pair_policy.findData("raw"))
    assert dlg.delivery_paths()==[jpeg]
    dlg.deleteLater()
    w.pairs.compare(jpeg)
    settle(app,w)
    assert w.survey.targets==[raw,jpeg]
    w.set_workspace(0)
    assert w.filter_combo.currentData()=="keep" and w.shown==[jpeg]
    w.clear_filters()
    w.pairs.show_mode("both")
    w.select_visible(force=True)
    check_selection(w,[raw,jpeg])
    assert not w.pair_switch.isVisible()
    QTest.mouseClick(w.pair_toggle,Qt.MouseButton.LeftButton)
    assert not w.pairs.index and not w.pairs.sync_stars
    assert set(w.shown)=={raw,jpeg}
    assert not studio[1]


def test_switch_recipe_compare_edit_isolation_and_narrow_toolbar(app,capture,studio,tmp_path):
    w,raw,jpeg=capture
    w.resize(1080,700)
    w.selected={raw}
    w._selection_ui()
    switch_on(app,w)
    QTest.mouseClick(w.pair_switch,Qt.MouseButton.LeftButton)
    settle(app,w)
    assert w.current_path==jpeg and w.workspace_stack.currentIndex()==1
    assert w.pair_switch.isVisible()
    assert w.file_info.text().lower().endswith(".jpg")
    assert not w.pair_switch.geometry().intersects(w.photo_info.geometry())
    assert not w.pair_switch.geometry().intersects(w.file_info.geometry())
    w._param("exposure",.35)
    w.commit()
    QTest.mouseClick(w.pair_switch,Qt.MouseButton.LeftButton)
    settle(app,w)
    assert w.current_path==raw and w.params["exposure"]==0
    assert w.states[jpeg]["snapshot"][0]["exposure"]==.35
    w.pairs.compare(raw)
    settle(app,w)
    assert w.survey.targets==[raw,jpeg] and not w.pair_switch.isVisible()
    w.set_workspace(0)
    assert w.shown==[raw]
    file=tmp_path/"同拍配方.json"
    recipe.save_recipe(file,engine.load_document(jpeg),{"exposure":.75})
    w.open_recipe(file)
    settle(app,w)
    assert w.shown==[jpeg] and w.current_path==jpeg and w.params["exposure"]==.75
    check_selection(w,[jpeg])
    assert not studio[1]


def test_explicit_detach_survives_catalog_append_and_reset_clears_links(app,capture,tmp_path):
    w,raw,jpeg=capture
    switch_on(app,w)
    w.pairs.independent(w.pairs.index[raw])
    assert not w.pairs.index and set(w.shown)=={raw,jpeg}
    path=tmp_path/"new.png"
    Image.new("RGB",(100,80)).save(path)
    w.open_paths([str(path)])
    wait_for(app,lambda:w.pairs.job is None)
    settle(app,w)
    assert not w.pairs.index and len(w.shown)==3
    w.pairs.rescan()
    wait_for(app,lambda:w.pairs.job is None)
    assert len(w.pairs.index)==2 and len(w.shown)==2
    w.pairs.sync_rating(True)
    w.new_project()
    settle(app,w)
    assert not w.pairs.active and not w.pairs.sync_stars and not w.pairs.index


def test_export_scope_unpaired_warning_and_stale_stop(app,capture,monkeypatch):
    w,raw,jpeg=capture
    w.select_visible(force=True)
    dlg=ExportPanel(w)
    assert not dlg.pair_policy and "同名 RAW" in dlg.sample.text()
    assert set(dlg.delivery_paths())=={raw,jpeg}
    dlg.deleteLater()
    switch_on(app,w)
    w.pairs.show_mode("both")
    w.select_visible(force=True)
    dlg=ExportPanel(w)
    for mode,wanted in [("raw",{raw}),("jpeg",{jpeg}),("both",{raw,jpeg}),("view",{raw})]:
        dlg.pair_policy.setCurrentIndex(dlg.pair_policy.findData(mode))
        assert set(dlg.delivery_paths())==wanted
        assert ("去重" in dlg.sample.text())==(len(wanted)==1)
    warnings=[]
    monkeypatch.setattr(QMessageBox,"warning",lambda *a:warnings.append(a))
    Path(jpeg).write_bytes(b"another file")
    dlg.validate()
    assert warnings and dlg.result()==0
    assert not w.pairs.index and set(w.shown)=={raw,jpeg}
    dlg.deleteLater()


def test_changed_file_cannot_receive_ratings_or_trigger_switch(app,capture):
    w,raw,jpeg=capture
    switch_on(app,w)
    w.pairs.sync_rating(True)
    Path(jpeg).rename(Path(jpeg).with_name("moved.jpg"))
    w.mark_photos("rating",4,[raw])
    assert w.records[raw]["rating"]==4 and w.records[jpeg]["rating"]==0
    assert not w.pairs.index and set(w.shown)=={raw,jpeg}


def test_cancellation_stale_worker_and_chunked_rescan(app,capture,monkeypatch):
    w,raw,jpeg=capture
    started,go=threading.Event(),threading.Event()
    def slow(path,is_raw):
        if path==raw and is_raw:
            started.set()
            assert go.wait(15)
        return mock_capture(path,is_raw)
    monkeypatch.setattr(pairing,"_inspect",slow)
    w.pairs.toggle()
    try:
        wait_for(app,started.is_set)
        w.pairs.toggle()
        assert not w.pairs.active and not w.pairs.index and not w.pairs.job
        w.pairs._ready(w.pairs.token-1,pairing.Report())
        assert not w.pairs.active
    finally:
        go.set()
    wait_for(app,lambda:w.thumbs.pool.activeThreadCount()==0)
    assert not w.pairs.index and not w.pairs.active
    folder=Path(raw).parent
    new=[]
    for i in range(7):
        r,j=folder/f"extra{i}.dng",folder/f"extra{i}.jpg"
        r.write_bytes(Path(raw).read_bytes())
        j.write_bytes(Path(jpeg).read_bytes())
        new.extend([str(r),str(j)])
    w.open_paths(new)
    settle(app,w)
    switch_on(app,w)
    assert len(w.pairs.index)==16 and len(w.shown)==8
