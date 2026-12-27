"""XMP interoperability concerns metadata only; no camera file is decoded."""
from __future__ import annotations
from dataclasses import replace
import os
from pathlib import Path

import pytest
from qingying import xmp,engine,catalog


def photo(path,*,label=2,stars=1,flag="keep",digest=True):
    path.parent.mkdir(exist_ok=True)
    path.write_bytes((path.name+" photographed").encode())
    return xmp.Shot.from_info(path,dict(label=label,rating=stars,flag=flag,
                sha256=engine.hash_file(path) if digest else ""))


def sample(fields="",attrs="",name="meta"):
    xml=f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
    <x:xmpmeta xmlns:x="adobe:ns:meta/">
    <r:RDF xmlns:r="{xmp.RDF}">
    <r:Description r:about="" xmlns:{name}="{xmp.XMP}" xmlns:cam="{xmp.CRS}" {attrs}>
    {fields}
    </r:Description></r:RDF></x:xmpmeta><?xpacket end="w"?>"""
    return xml.encode()


def test_fields_elements_attributes_and_unknown_names(tmp_path):
    value=xmp.parse(sample("<meta:Rating> 4.00 </meta:Rating><meta:Label>红色</meta:Label>"))
    assert value.rating==4 and value.color==1
    assert xmp.parse(sample(attrs='a:Rating="0" a:Label=""',name="a")).color==0
    assert xmp.parse(sample(attrs='meta:Label="客户审批"')).color is None
    assert xmp.parse(sample(attrs='meta:Label="YELLOW"')).color==3
    assert xmp.parse(sample("<r:Bag><r:li><r:Description meta:Rating='1'/></r:li></r:Bag>",
                            attrs="meta:Rating='5'")).rating==5
    assert xmp.parse(sample("<meta:Rating>-1</meta:Rating>",attrs='cam:RawFileName="DSCF0099.RAF"')).source=="DSCF0099.RAF"
    assert xmp.parse(sample("<meta:Label>蓝</meta:Label>").decode().encode("utf-16")).color==5


@pytest.mark.parametrize("bad",[
 b"",b"<x/>",b"<xml",b"<!DOCTYPE x><x/>",b'<!DOCTYPE x [<!ENTITY a SYSTEM "bad">]><x>&a;</x>',
 sample(attrs='meta:Rating="6"'),sample(attrs='meta:Rating="-2"'),sample(attrs='meta:Rating="2.5"'),
 sample(attrs='meta:Rating="NaN"'),sample(attrs='meta:Rating="False"'),sample(attrs='meta:Rating="+infinity"'),
 sample("<meta:Rating>5</meta:Rating>",'meta:Rating="3"'),
 sample("<meta:Rating><r:Bag><r:li>3</r:li></r:Bag></meta:Rating>"),
 sample("<meta:Label>"+"a"*513+"</meta:Label>"),
 sample("<r:Description meta:Rating='1'/>"),sample("<r:Bag>"*65+"</r:Bag>"*65),
 sample(attrs='meta:Rating="1" xmlns:sl="urn:silverlay:sidecar:1.0/" sl:SourceSHA256="wrong"')
])
def test_reject_corrupt_or_ambiguous_xml(bad):
    with pytest.raises(ValueError):
        xmp.parse(bad)


def test_sidecars_managed_by_another_developer_do_not_move_or_change(tmp_path):
    raw=photo(tmp_path/"富士 人像.raf")
    side=tmp_path/"富士 人像.XMP"
    payload=sample(attrs='meta:Label="Purple" meta:Rating="5" cam:Exposure2012="+0.62"')
    side.write_bytes(payload)
    args=xmp.Options()
    read=xmp.inspect([raw])
    assert not read[0].error and read[0].changes(args)==dict(label=6,rating=5)
    source={raw.path:catalog.check_info(dict(flag="keep",sha256=raw.digest,label=2,rating=1,note="客户反馈"))}
    after,step=xmp.metadata_transaction(xmp.transfer(read,args),source)
    assert step[1][raw.path]==dict(label=2,rating=1,flag="keep")
    assert after[raw.path]=={**source[raw.path],"rating":5,"label":6}
    assert source[raw.path]["rating"]==1
    assert xmp.inspect([raw],write=True)[0].error
    assert side.read_bytes()==payload
    assert [p for p in tmp_path.iterdir() if p.suffix.lower()==".xmp"]==[side]


def test_reject_does_not_erase_an_existing_star_rating_unless_explicit(tmp_path):
    raw=photo(tmp_path/"A.cr3",stars=5)
    side=tmp_path/"A.xmp"
    side.write_bytes(sample(attrs='meta:Label="自定义标签" meta:Rating="-1"'))
    row=xmp.inspect([raw])[0]
    assert row.changes(xmp.Options())=={}
    assert row.changes(xmp.Options(rejects=True))=={"flag":"reject"}
    old=replace(raw,flag="reject")
    assert xmp.packet_for(old,xmp.Options()).rating==5
    assert xmp.packet_for(old,xmp.Options(rejects=True)).rating==-1


@pytest.mark.parametrize("chinese",[True,False])
@pytest.mark.parametrize("label",range(7))
def test_sidecar_roundtrip_independent_folders_and_no_silent_overwrite(tmp_path,label,chinese):
    raw=photo(tmp_path/"样片"/"A.CR3",label=label)
    outside=tmp_path/"结果"
    outside.mkdir()
    args=xmp.Options(chinese=chinese)
    write=xmp.inspect([raw],write=True,directory=outside)
    result=xmp.transfer(write,args,write=True,directory=outside)
    assert not result.errors and len(result.completed)==1
    data=(outside/"A.xmp").read_bytes()
    assert str(tmp_path).encode() not in data and b"A.CR3" not in data
    assert xmp.parse(data).color==label
    assert xmp.parse(data).digest==raw.digest
    read=xmp.inspect([replace(raw,rating=0,label=(label+1)%7)],directory=outside)
    change=xmp.transfer(read,args,directory=outside).completed[0]
    assert change.changes=={"rating":1,"label":label}
    assert not (tmp_path/"样片"/"A.xmp").exists()
    conflict=xmp.transfer(write,args,write=True,directory=outside)
    assert not conflict.completed and len(conflict.errors)==1
    assert (outside/"A.xmp").read_bytes()==data


def test_case_duplicate_stems_raw_pairs_and_missing_original(tmp_path):
    one=photo(tmp_path/"a"/"SHOT.RAF")
    two=photo(tmp_path/"b"/"shot.CR3")
    duplicate=photo(tmp_path/"b"/"SHOT.raf")
    jpeg=photo(tmp_path/"a"/"shot.JPG")
    assert xmp.inspect([one],write=True)[0].paired
    assert all(r.error for r in xmp.inspect([one,two],write=True,directory=tmp_path))
    assert all(r.error for r in xmp.inspect([two,duplicate],write=True))
    assert xmp.inspect([jpeg],write=True)[0].error
    assert xmp.inspect([photo(tmp_path/"a"/"raw.dng")],write=True)[0].error
    Path(one.path).unlink()
    assert xmp.inspect([one],write=True)[0].error


def test_reviewed_files_and_imported_stamps_are_checked_again(tmp_path):
    shot=photo(tmp_path/"B.raf",digest=False)
    side=tmp_path/"B.xmp"
    side.write_bytes(sample(attrs='meta:Rating="4"'))
    read=xmp.inspect([shot])
    old=side.stat()
    side.write_bytes(sample(attrs='meta:Rating="5"'))
    os.utime(side,ns=(old.st_atime_ns,old.st_mtime_ns))
    with pytest.raises(ValueError,match="没有写入项目"):
        xmp.transfer(read,xmp.Options())
    raw=Path(shot.path)
    shot=replace(shot,stamp=catalog.file_stamp(raw.stat()))
    assert xmp.inspect([replace(shot,unverified=True)])[0].error
    assert not xmp.inspect([shot])[0].error
    raw.write_bytes(b"changed")
    assert xmp.inspect([shot])[0].error
    another=photo(tmp_path/"C.raf")
    (tmp_path/"C.xmp").write_bytes(sample(attrs='meta:Rating="4" cam:RawFileName="B.raf"'))
    assert xmp.inspect([another])[0].error
    (tmp_path/"C.xmp").write_bytes(xmp.encode(xmp.Packet(5),"c"*64))
    assert xmp.inspect([another])[0].error
    unrecorded=xmp.inspect([replace(another,digest="")])
    with pytest.raises(ValueError,match="指纹"):
        xmp.transfer(unrecorded,xmp.Options())


def test_cancel_is_reported_and_does_not_replace_a_source(tmp_path):
    rows=[photo(tmp_path/f"F{i}.raf") for i in range(3)]
    stop=[]
    result=xmp.transfer(xmp.inspect(rows,write=True),xmp.Options(),write=True,
                        progress=stop.append,cancel=lambda:len(stop)>0)
    assert result.cancelled and len(result.completed)==1
    assert {f.name for f in tmp_path.glob("*.xmp")}=={"F0.xmp"}
    assert all(engine.hash_file(s.path)==s.digest for s in rows)
    with pytest.raises(ValueError):
        xmp.metadata_transaction(result,{})
    with pytest.raises(engine.RenderCancelled):
        xmp.inspect(rows,cancel=lambda:True)


def test_checked_sidecar_never_overwrites_late_camera_adjustment(tmp_path,monkeypatch):
    raw=photo(tmp_path/"DSCF9001.raf")
    row=xmp.inspect([raw],write=True)[0]
    path=Path(row.path)
    create=xmp._create
    original=sample(attrs='cam:Exposure2012="+0.3"')
    def interleave(target,data):
        path.write_bytes(original)
        create(target,data)
    monkeypatch.setattr(xmp,"_create",interleave)
    result=xmp.transfer([row],xmp.Options(),write=True)
    assert not result.completed and len(result.errors)==1
    assert path.read_bytes()==original


def test_stdio_reviews_bind_the_file_options_approved_set_and_output(tmp_path):
    from tests.test_mcp_server import StdioRPC
    files=[photo(tmp_path/n).path for n in ("a.raf","b.CR3","c.jpeg")]
    (tmp_path/"a.xmp").write_bytes(sample(attrs='meta:Rating="4" meta:Label="Red"'))
    b=tmp_path/"b.xmp"
    b.write_bytes(sample(attrs='meta:Rating="-1" meta:Label="custom_text"'))
    project=tmp_path/"source.qystudio"
    handoff=tmp_path/"chosen.qystudio"
    folder=tmp_path/"New"
    folder.mkdir()
    catalog.save_project(project,files,{}, {},files[0],files[1:])
    previous=engine.hash_file(project)
    client=StdioRPC()
    try:
        client.initialize()
        query=dict(path=str(project),indices=[0,1,2],action="import",rejects=True)
        plan=client.structured("review_xmp_marks",query)
        assert plan["count"]==2 and plan["rows"][1]["sidecar"]["custom_label"]
        assert "custom_text" not in str(plan)
        assert not plan["rows"][2]["actionable"]
        apply={**query,"approved_indices":[1],"review_key":plan["review_key"],
               "output_project":str(handoff),"expected_revision":0}
        for change in (dict(approved_indices=[2]),dict(approved_indices=[0,0]),dict(rejects=False),
                       dict(indices=[1,0,2]),dict(expected_revision=1)):
            client.call("apply_xmp_marks",{**apply,**change},True)
            assert not handoff.exists()
        b.write_bytes(sample(attrs='meta:Rating="5" meta:Label="Blue"'))
        client.call("apply_xmp_marks",apply,True)
        assert not handoff.exists()
        apply["review_key"]=client.structured("review_xmp_marks",query)["review_key"]
        result=client.structured("apply_xmp_marks",apply)
        assert result["completed_indices"]==[1]
        client.call("apply_xmp_marks",apply,True)
        other=catalog.open_project(handoff)
        assert other.records[files[1]]["label"]==5 and other.records[files[1]]["rating"]==5
        assert other.records[files[0]]["rating"]==0 and other.selection==files[1:]
        assert previous==engine.hash_file(project)
        query=dict(path=str(handoff),indices=[1,2],directory=str(folder),action="export")
        client.call("review_xmp_marks",{**query,"directory":str(tmp_path)},True)
        review=client.structured("review_xmp_marks",query)
        commit={**query,"review_key":review["review_key"],"approved_indices":[1],"expected_revision":0}
        result=client.structured("apply_xmp_marks",commit)
        assert result["completed_indices"]==[1] and not result["failed"]
        data=(folder/"b.xmp").read_bytes()
        assert xmp.parse(data).rating==5 and xmp.parse(data).color==5
        client.call("apply_xmp_marks",commit,True)
        assert (folder/"b.xmp").read_bytes()==data
        assert not (folder/"c.xmp").exists()
    finally:
        client.close()
