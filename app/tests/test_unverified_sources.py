"""Unresolved studio photos cannot acquire a replacement by accident."""
from functools import partial
from pathlib import Path

from PIL import Image
import pytest

from qingying import batch, catalog, engine, pairing, proofbook
from tests.test_mcp_server import rpc


@pytest.fixture
def order(tmp_path):
    a,b=(str(tmp_path/name) for name in ("第一张.png","失联.png"))
    project=tmp_path/"顾客.qystudio"
    Image.new("RGB",(96,64),"orange").save(a)
    records={b:{**catalog.default_info(),"flag":"keep","note":"订单一"}}
    catalog.save_project(project,[a,b],records,{},a,[a,b])
    Image.new("RGB",(96,64),"red").save(b)
    return project,a,b


def test_saved_blank_stays_unverified_even_when_a_replacement_exists(order,tmp_path):
    project,a,b=order
    source=catalog.open_project(project)
    args=(source.paths,source.records,source.states,a,source.selection)
    copy=tmp_path/"迁移"/"另存.qystudio"
    catalog.save_project(copy,*args,unverified={b})
    reopened=catalog.open_project(copy)
    assert reopened.records[b]["sha256"]==""
    assert reopened.records[b]["note"]=="订单一"
    assert reopened.records[a]["sha256"]==engine.hash_file(a)
    pending=tmp_path/"恢复.qystudio"
    catalog.save_project(pending,*args,recovery=True,verify=False,unverified={b})
    assert catalog.open_project(pending).pending_relinks=={b}
    data=catalog.read_json(pending)
    data["pending_relinks"]=[2]
    catalog.atomic_json(pending,data)
    with pytest.raises(ValueError,match="待关联"):
        catalog.open_project(pending)


def test_guard_fails_before_read_without_affecting_fresh_imports(order,tmp_path,monkeypatch):
    project,a,b=order
    output=batch.Output(str(tmp_path/"交付"),".png",template="{num}")
    item=batch.Item.from_pair(b,requires_relink=True)
    for name in ("load_document","load_proxy"):
        original=getattr(engine,name)
        def guarded(path,*args,reader=original,**kwargs):
            assert str(path)!=b,"An unresolved source was read"
            return reader(path,*args,**kwargs)
        monkeypatch.setattr(engine,name,guarded)
    rows=batch.run([item,batch.Item.from_pair(a,number=2)],partial(batch.export_item,options=output))
    assert rows[0].source_error and rows[0].message==catalog.UNVERIFIED_SOURCE
    assert rows[1].status=="done" and rows[1].updated.sha256==engine.hash_file(a)
    assert [f.name for f in Path(output.directory).iterdir()]==["002.png"]
    with pytest.raises(ValueError,match="原片缺少内容指纹"):
        proofbook.preview(item,proofbook.Options())


def test_unattended_existing_project_cannot_rebind_lost_source(rpc,order,tmp_path):
    project,a,b=order
    path=str(project)
    original=project.read_bytes()
    rows=rpc.structured("list_project",dict(path=path))["photos"]
    assert [r["requires_relink"] for r in rows]==[False,True]
    read=rpc.structured("cull_project",dict(path=path,indices=[1,0],detect_people=False))
    assert [r["error"] for r in read["rows"]]==[catalog.UNVERIFIED_SOURCE,""]
    common=dict(path=path,expected_revision=0)
    rpc.call("open_project_photo",dict(**common,index=1),expect_error=True)
    out=tmp_path/"交片"
    results=rpc.structured("export_project",dict(**common,indices=[1,0],output_dir=str(out),
                                    options={"template":"{num}","ext":".png","depth":8}))["results"]
    assert [r["status"] for r in results]==["failed","done"]
    assert results[0]["message"]==catalog.UNVERIFIED_SOURCE
    assert [p.name for p in out.iterdir()]==["001.png"]
    book=tmp_path/"返片.html"
    rpc.call("create_proof_book",dict(**common,indices=[1],output_html=str(book)),expect_error=True)
    assert not book.exists()
    rpc.structured("open_project_photo",dict(**common,index=0))
    clone=tmp_path/"成品项目.qystudio"
    rpc.structured("save_project_photo",dict(path=path,output_project=str(clone),index=0,expected_revision=1))
    assert catalog.open_project(clone).records[b]["sha256"]==""
    assert project.read_bytes()==original


def test_discovery_never_hashes_and_pair_scan_does_not_adopt_replacements(tmp_path,monkeypatch):
    raw,jpeg=(tmp_path/f"DSCF2001{ext}" for ext in (".raf",".jpg"))
    raw.write_bytes(b"camera original")
    jpeg.write_bytes(b"camera companion")
    stamps={}
    def unexpected(*args,**kwargs):
        pytest.fail("Should reject before file hashing, RAW or JPEG decoding")
    monkeypatch.setattr(engine,"hash_file",unexpected)
    monkeypatch.setattr(engine,"load_document",unexpected)
    monkeypatch.setattr(pairing,"_inspect",unexpected)
    paths,issues=catalog.discover([raw,jpeg],stamps=stamps)
    assert not issues and list(stamps)==paths
    item=batch.Item.from_pair(paths[1],import_stamp=stamps[paths[1]])
    jpeg.rename(tmp_path/"原片.jpg")
    jpeg.write_bytes(b"other order")
    with pytest.raises(ValueError,match="缺少内容指纹"):
        batch._open(item,True)
    for options in (dict(stamps=stamps),dict(unverified={paths[1]})):
        with pytest.raises(ValueError,match="缺少内容指纹"):
            pairing.verify(*paths,{},**options)
