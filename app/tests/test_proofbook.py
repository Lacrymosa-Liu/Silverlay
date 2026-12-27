"""Offline proof books never interpret an untrusted reply as a path or an edit."""
from __future__ import annotations

from pathlib import Path
from copy import deepcopy
import re,json,base64,io
import pytest
import numpy as np
from PIL import Image

from qingying import proofbook as proofs,batch,engine,catalog,recipe
from qingying.proof_dialog import ReplyPanel,BookPanel
from tests.test_library_review import studio,app,paths,settle


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False),encoding="utf8")


def items(paths):
    return [batch.Item.from_pair(f,number=n) for n,f in enumerate(paths,1)]


def returned(book,path,notes=None):
    data={"format":"silverlay-picks","id":book.id,"version":1,
          "selected":[{"number":k,"note":v} for k,v in (notes or {3:"明亮一些",1:"不动眉形"}).items()]}
    write(path,data)
    return data


def output(root,paths):
    home=root/"home"
    batch1=proofs.publish(root/"客户选择.html",home,items(paths))
    records={p:catalog.default_info() for p in paths}
    target=root/"return.slpick.json"
    returned(batch1,target)
    return home,batch1,records,target


def test_payload_is_literal_and_does_not_contain_project_or_location(tmp_path):
    f=tmp_path/"极私密.jpg"
    exif=Image.Exif()
    exif[270]="private-description"
    im=Image.new("RGB",(1000,625),"#243741")
    im.save(f,exif=exif)
    orig=engine.hash_file(f)
    target=tmp_path/"proof.html"
    opts=proofs.Options('A</script><img src=x>选片册',800,"摄影 02")
    row=batch.Item.from_pair(f,orig,pair=({"exposure":.51},{"frame":{"turns":1}}))
    calls=[]
    made=proofs.publish(target,tmp_path,[row],opts,progress=calls.append)
    assert calls==[1] and made.size==target.stat().st_size
    html=target.read_text('utf8')
    assert opts.title not in html and f.name not in html and "private-description" not in html
    assert orig not in html and "landmarks" not in html and str(tmp_path) not in html
    raw=re.search(r'<script type="application/json" id="proof">(.+?)</script>',html).group(1)
    data=json.loads(raw)
    assert set(data)=={"id","version","title","photos"} and data["title"]==opts.title
    assert data["id"]==made.id and data["version"]==1 and data["photos"][0]["number"]==1
    assert set(data["photos"][0])=={"image","number"}
    picture=base64.b64decode(data["photos"][0]["image"].split(',')[1],validate=True)
    with Image.open(io.BytesIO(picture)) as image:
        assert image.size==(500,800) and image.info.get("icc_profile")
        assert not image.getexif() and image.format=="JPEG"
        expected,_=proofs.preview(row,proofs.Options(edge=800))
        reference=Image.open(io.BytesIO(expected))
        diff=np.any(np.asarray(image)!=np.asarray(reference),axis=2)
        assert diff[-70:,-260:].any() and not diff[:660,:].any()
    ledger=(tmp_path/'Proofs'/f'{made.id}.json').read_text('utf8')
    assert orig in ledger and str(tmp_path) not in ledger and f.name not in ledger
    assert engine.hash_file(f)==orig


@pytest.mark.parametrize("t",["","   ","line\u0000",42,"a"*49,"\u202eabc"])
def test_invalid_titles(t):
    with pytest.raises(ValueError):
        proofs.Options(t).checked()


def test_immutable_publication_and_cleanup(tmp_path,paths,monkeypatch):
    target=tmp_path/"test.html"
    target.write_text("keep")
    rows=items(paths)
    with pytest.raises(ValueError):
        proofs.publish(target,tmp_path,rows)
    assert target.read_text()=="keep"
    with pytest.raises(ValueError):
        proofs.publish(tmp_path/"second.html",tmp_path,[rows[0],rows[0]])
    target=tmp_path/"cancel.html"
    n=[]
    with pytest.raises(engine.RenderCancelled):
        proofs.publish(target,tmp_path,rows,cancel=lambda:bool(n),progress=n.append)
    assert n==[1] and not target.exists()
    monkeypatch.setattr(proofs,"MAX_BOOK",45)
    with pytest.raises(ValueError,match="192 MiB"):
        proofs.publish(target,tmp_path,rows)
    assert not target.exists() and not (tmp_path/"Proofs").exists()
    assert not list(tmp_path.glob(".sl-*"))


def test_bad_source_and_late_collision_cleanup(tmp_path,paths,monkeypatch):
    f=tmp_path/"first.html"
    with pytest.raises(ValueError,match="第 2 张"):
        proofs.publish(f,tmp_path,items(paths[:1])+[batch.Item.from_pair(tmp_path/"not-here.png")])
    assert not f.exists()
    real=catalog.atomic_json
    def collide(*a,**kw):
        real(*a,**kw)
        f.write_text("other")
    monkeypatch.setattr(catalog,"atomic_json",collide)
    with pytest.raises(FileExistsError):
        proofs.publish(f,tmp_path,items(paths))
    assert f.read_text()=="other"
    assert not list((tmp_path/'Proofs').glob('*.json'))
    assert not list(tmp_path.glob('.sl-*'))


def test_same_stem_moved_duplicate_missing_and_content_replacement(tmp_path,paths):
    out=tmp_path/"second"
    out.mkdir()
    p=out/Path(paths[0]).name
    Image.new("RGB",(200,155),"red").save(p)
    paths[2]=str(p)
    home,book,records,reply=output(tmp_path,paths)
    found=proofs.reconcile(reply,home,dict(reversed(list(records.items()))),{})
    assert [r.path for r in found.rows]==[paths[0],str(p)] and all(not r.error for r in found.rows)
    dest=str(tmp_path/"renamed.png")
    p.rename(dest)
    records[dest]=records.pop(str(p))
    again=proofs.reconcile(reply,home,records,{})
    assert again.rows[1].path==dest and again.rows[1].moved
    add=tmp_path/"duplicate.png"
    add.write_bytes(Path(dest).read_bytes())
    records[str(add)]=catalog.default_info()
    ambiguous=proofs.reconcile(reply,home,records,{})
    assert "多份" in ambiguous.rows[1].error
    with pytest.raises(ValueError):
        proofs.changes(ambiguous,[1,3],records)
    for f in (dest,str(add)):
        del records[f]
    Image.new("RGB",(100,111),"red").save(paths[0])
    problem=proofs.reconcile(reply,home,records,{})
    assert "变化" in problem.rows[0].error and "匹配" in problem.rows[1].error
    assert not any(r.path for r in problem.rows)


def test_path_reuse_and_editor_change_after_review(tmp_path,paths):
    home,book,records,reply=output(tmp_path,paths)
    snap={paths[0]:({"exposure":.8},{})}
    found=proofs.reconcile(reply,home,records,snap)
    assert found.rows[0].modified and not found.rows[1].modified
    Path(paths[2]).write_bytes(b"other")
    before=deepcopy(records)
    with pytest.raises(ValueError,match="变更"):
        proofs.changes(found,[1,3],records,flag=True)
    assert records==before


def test_invalid_replies_rejected_before_trying_photos(tmp_path,paths):
    home,book,records,reply=output(tmp_path,paths)
    data=returned(book,reply)
    with pytest.raises(ValueError,match="本机"):
        proofs.read_selection(reply,tmp_path/"other")
    for patch in ({"id":"../filename"},{"format":"other"},{"version":True},{"selected":[]},
                  {"selected":[{"number":1,"note":"xy","path":paths[0]}]},
                  {"selected":[{"number":-1,"note":""}]},{"selected":[{"number":True,"note":""}]},
                  {"selected":[{"number":1,"note":None}]},{"selected":[{"number":1,"note":"a"*241}]},
                  {"selected":[{"number":1,"note":"ok"}]*2},{"selected":[{"number":7,"note":"outside"}]}):
        write(reply,{**data,**patch})
        with pytest.raises(ValueError):
            proofs.read_selection(reply,home)
    reply.write_text('{"id":"a","id":"b"}')
    with pytest.raises(ValueError):
        proofs.read_selection(reply,home)
    reply.write_bytes(b' '*(proofs.MAX_RETURN+1))
    with pytest.raises(ValueError,match="大小限制"):
        proofs.read_selection(reply,home)


def test_receipt_exclusion_append_undo_and_reread(tmp_path,paths,studio,app):
    w,_=studio
    w.open_paths(paths)
    settle(app,w)
    w.set_workspace(0)
    w.select_visible(True)
    settings=BookPanel(w)
    assert settings.selected()==paths
    settings.deleteLater()
    home,book,records,reply=output(tmp_path,paths)
    w.mark_photos("flag","reject",[paths[2]])
    w.mark_photos("note","摄影师备注",[paths[0]])
    previous=deepcopy(w.records)
    result=proofs.reconcile(reply,home,w.records,{})
    d=ReplyPanel(w,result)
    assert d.chosen()=={1}
    d.flag.setChecked(True)
    d.confirm()
    w.apply_client_picks(d.items)
    d.deleteLater()
    assert w.selected_paths()==[paths[0]]
    assert "摄影师备注" in w.records[paths[0]]["note"] and "不动眉形" in w.records[paths[0]]["note"]
    assert w.records[paths[0]]["flag"]=="keep" and w.records[paths[2]]==previous[paths[2]]
    final=deepcopy(w.records)
    w.user_undo()
    assert w.records==previous
    w.user_redo()
    assert w.records==final
    n=len(w._order_actions)
    w.apply_client_picks(proofs.changes(result,{1},w.records,flag=True))
    assert w.records==final and len(w._order_actions)==n
    w.records[paths[0]]["note"]="a"*2000
    with pytest.raises(ValueError,match="超限"):
        proofs.changes(result,{1},w.records)
    assert proofs.changes(result,{1},w.records,notes=False)[paths[0]]["note"]=="a"*2000


def test_client_tools_through_real_stdio(tmp_path,paths,monkeypatch):
    from tests.test_mcp_server import StdioRPC
    monkeypatch.setenv("SILVERLAY_HOME",str(tmp_path/"data"))
    rpc=StdioRPC()
    base=tmp_path/"base.qystudio"
    saved=tmp_path/"returned.qystudio"
    book=tmp_path/"book.html"
    reply=tmp_path/"results.slpick.json"
    try:
        rpc.initialize()
        records={path:catalog.default_info() for path in paths}
        records[paths[3]]["flag"]="reject"
        catalog.save_project(base,paths,records,{},paths[0],paths[:1])
        unchanged=engine.hash_file(base)
        args={"path":str(base),"output_html":str(book),"indices":[2,0,1],"max_edge":800,
              "title":"演示","expected_revision":0}
        rpc.call("create_proof_book",{**args,"indices":[2,3]},True)
        assert not book.exists()
        made=rpc.structured("create_proof_book",args)
        assert made["count"]==3 and made["revision"]==0 and made["size_bytes"]==book.stat().st_size
        rpc.call("create_proof_book",args,True)
        data={"format":"silverlay-picks","version":1,"id":made["book_id"],
              "selected":[{"number":1,"note":"test client note"},{"number":3,"note":""}]}
        write(reply,data)
        params={"path":str(base),"reply_path":str(reply)}
        report=rpc.structured("review_client_picks",params)
        assert report["matched"]==2 and "test client note" not in str(report)
        show=rpc.structured("review_client_picks",{**params,"include_notes":True})
        assert show["rows"][0]["client_note"]=="test client note" and show["review_key"]==report["review_key"]
        commit={**params,"expected_revision":0,"output_project":str(saved),
                "numbers":[1,3],"review_key":report["review_key"],"flag_keep":True,"append_notes":True}
        rpc.call("accept_client_picks",{**commit,"numbers":[0,2]},True)
        rpc.call("accept_client_picks",{**commit,"numbers":[1,1]},True)
        rpc.call("accept_client_picks",{**commit,"expected_revision":1},True)
        data["selected"][0]["note"]="updated note"
        write(reply,data)
        rpc.call("accept_client_picks",commit,True)
        assert not saved.exists()
        commit["review_key"]=rpc.structured("review_client_picks",params)["review_key"]
        done=rpc.structured("accept_client_picks",commit)
        assert done["revision"]==0 and done["selection"]==[1,2]
        out=catalog.open_project(saved)
        assert out.selection==paths[1:3] and out.records[paths[1]]["flag"]=="keep"
        assert out.records[paths[2]]["note"].endswith("updated note") and out.records[paths[3]]["flag"]=="reject"
        rpc.call("accept_client_picks",commit,True)
        assert engine.hash_file(base)==unchanged
    finally:
        rpc.close()
