"""Public StudioBatch command through the real local MCP client and server."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from qingying import catalog,recipe,engine
from tools import studio_batch as runner


def test_selection_never_promotes_a_rejected_image_implicitly():
    photos=[dict(index=i,flag=f,selected=s) for i,(f,s) in enumerate(
        [("reject",True),("keep",True),("none",True),("keep",False),("reject",False)])]
    assert runner.selected(photos,"selected")==[1,2]
    assert runner.selected(photos,"unrejected")==[1,2,3]
    assert runner.selected(photos,"keep")==[1,3]
    assert runner.selected(photos,"all")==[0,1,2,3,4]


@pytest.mark.parametrize("args",[
    ["pic.jpg","--master","1"],["test.qystudio","--shape","0"],
    ["pic.jpg","--preset","model.qypreset","--shape","100"],
    ["pic.jpg","--preset","model.json"],["pic.jpg","--strength","nan"],
    ["test.qystudio","--develop","--master","0"],["x.jpg","--max-edge","0"],
    ["pic.jpg","--format","png","--quality","91"],["pic.jpg","--batch-size","101"],
    ["pic.jpg","--pick","keep"],["first.qystudio","next.qystudio"],
])
def test_bad_invocations_do_not_begin_a_job(args):
    with pytest.raises(SystemExit):
        runner.parse([*args,"--out","dest"])


def test_command_keeps_existing_outputs(tmp_path):
    out=tmp_path/"输出"
    out.mkdir()
    user=out/"user.txt"
    user.write_text("unchanged")
    with pytest.raises(FileExistsError):
        runner.main(["x.png","--out",str(out)])
    assert user.read_text()=="unchanged" and not (out/"report.json").exists()


def test_noninteractive_development_then_repeat_as_saved(tmp_path,monkeypatch):
    monkeypatch.setenv("SILVERLAY_HOME",str(tmp_path/"profile"))
    monkeypatch.setenv("QINGYING_GPU","0")
    files=[]
    for i in (1,2):
        f=tmp_path/f'同名 {i}'/'花园.png'
        f.parent.mkdir()
        y,x=np.mgrid[:240,:360].astype(np.uint16)
        z=((x+y+i*16)%145+51).astype(np.uint8)
        Image.fromarray(np.dstack([z,z+2,z])).save(f)
        files.append(str(f))
    hashes=[engine.hash_file(f) for f in files]
    out=tmp_path/"项目 与 预览"
    manifest=tmp_path/"照片清单.txt"
    manifest.write_text("\n".join('"'+str(Path(f).relative_to(tmp_path))+'"' for f in files),encoding="utf-8-sig")
    assert runner.main(["--list",str(manifest),"--shape","0","--batch-size","1","--out",str(out),
                        "--max-edge","180","--cull"])==0
    r=json.loads((out/"report.json").read_text("utf8"))
    assert r["manifest"]==dict(name=manifest.name,sha256=engine.hash_file(manifest),files=2)
    assert r["selection"]==[1,2] and r["status"]=="passed" and len(r["culling"])==2
    assert len(r["development"])==len(r["delivery"])==2
    project=Path(r["developed_project"])
    project_hash=engine.hash_file(project)
    snapshot=catalog.open_project(project)
    assert snapshot.selection==snapshot.paths
    other=tmp_path/"另版"
    assert runner.main([str(project),"--out",str(other),"--format","png","--profile","displayp3"])==0
    s=json.loads((other/"report.json").read_text("utf8"))
    assert s["source_project_unchanged"] and s["selection"]==[1,2] and s["status"]=="passed"
    assert not s.get("development") and not list(other.glob("*.qystudio"))
    for a,b in zip(r["delivery"],s["delivery"],strict=True):
        assert a["size"]==[180,120] and b["size"]==[360,240]
        assert a["depth"]==8 and b["depth"]==16
        assert a["profile_verified"] and b["profile_verified"]
        wrong={**s["export_options"],"profile":"adobergb"}
        rec=b.copy()
        runner.verify_delivery(rec,wrong)
        assert rec["status"]=="verification_error" and "ICC" in rec["message"]
        assert a["output_sha256"]==engine.hash_file(a["output"])
        assert b["recipe_sha256"]==engine.hash_file(b["recipe"])
        first,second=recipe.load_recipe(a["recipe"]),recipe.load_recipe(b["recipe"])
        assert first["params"]==second["params"]
        assert first["portrait_state"]==second["portrait_state"]
    assert hashes==[engine.hash_file(f) for f in files] and project_hash==engine.hash_file(project)


def test_manifest_literal_paths_do_not_need_shell_quoting(tmp_path):
    listing=tmp_path/'清单.txt'
    names=['#01 & name.jpg','50% finished.png','@portrait.jpg',"试修项目.tif"]
    for name in names:
        (tmp_path/name).write_bytes(b'test')
    listing.write_text('\r\n'.join(['',*names,'']),encoding="utf8")
    args=runner.parse(["--list",str(listing),"--out","new"])
    assert [p.name for p in args.inputs]==names
    assert args.manifest_digest==engine.hash_file(listing)
    assert args.develop and args.pick=="all"


@pytest.mark.parametrize("value",['', '  \n', 'a.jpg\na.jpg','a.jpg\n./a.jpg','a.jpg\nf.jpg',
                                  '""','"a.jpg','a.jpg\x00','.','album.qystudio'])
def test_invalid_manifest_leaves_no_output(tmp_path,value):
    path=tmp_path/"list.txt"
    for name in ("album.qystudio","a.jpg"):
        (tmp_path/name).write_bytes(b'test')
    path.write_text(value,encoding='utf8')
    with pytest.raises(SystemExit):
        runner.main(["--list",str(path),"--out",str(tmp_path/"results")])
    assert not (tmp_path/"results").exists()


def test_manifest_cli_mutual_exclusion(tmp_path):
    for args in ([],["--list","file-list","photo.jpg"]):
        with pytest.raises(SystemExit):
            runner.parse([*args,"--out",str(tmp_path/"new")])


def test_profile_check_accepts_only_cms_header_time_and_id_changes():
    from qingying.photo_io import output_icc
    for k in ("srgb","adobergb","displayp3"):
        data=output_icc(k)
        assert runner.profile_key(data)==runner.expected_profile(k)
        changed=bytearray(data)
        changed[29]^=1
        changed[98]^=1
        assert runner.profile_key(changed)==runner.expected_profile(k)
        changed[121]^=1
        assert runner.profile_key(changed)!=runner.expected_profile(k)
