"""Studio workflows: real image saves, no UI or private image requirements."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from qingying import analysis,batch,catalog,engine,framing,local_masks,recipe,sync


def make(path,size=(220,150),*,seed=14):
    path.parent.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0,256,(size[1],size[0],4),np.uint8)
    pixels[...,3]=255
    pixels[:,1:8,3]=0
    Image.fromarray(pixels).save(path)
    return str(path)


@pytest.fixture
def entries(tmp_path):
    return [make(tmp_path/d/"样片.png",seed=i+1) for i,d in enumerate(("a","b","c"))]


def test_discover_nonrecursive_duplicate_and_skip(entries,tmp_path):
    (tmp_path/"notes.txt").write_text("keep me")
    paths,issues = catalog.discover([tmp_path],recursive=True,existing=entries[:1])
    assert paths==entries[1:]
    assert issues==[(entries[0],"重复")]
    assert catalog.discover([tmp_path])[0]==[]
    assert catalog.discover([entries[0],entries[0],tmp_path/"notes.txt"])[0]==entries[:1]


@pytest.mark.parametrize("i",[0,1,2,3])
@pytest.mark.parametrize("mirror",[True,False])
def test_transformed_alpha_and_exact_roi(entries,i,mirror):
    doc=engine.load_document(entries[0])
    frame = dict(turns=i,mirror=mirror,bounds=[.1,.08,.86,.77])
    rgb,alpha=engine.render_with_alpha(doc,{},portrait_state={"frame":frame})
    raw = engine.render(doc,{})
    expected=np.rot90(raw,-i)
    expected_a=np.rot90(doc.alpha,-i)
    if mirror:
        expected=expected[:,::-1]
        expected_a=expected_a[:,::-1]
    h,w=expected_a.shape
    crop=np.s_[round(.08*h):round(.77*h),round(.1*w):round(.86*w)]
    np.testing.assert_array_equal(rgb,expected[crop])
    np.testing.assert_array_equal(alpha,expected_a[crop])
    assert (rgb.shape[1],rgb.shape[0])==framing.final_size(doc.width,doc.height,recipe.validate_portrait_state({"frame":frame}).get("frame"))


def test_rotate_has_no_blank_triangles():
    for a in (-45.,-8.,.01,21.4,45.):
        r=np.ones((280,400,3),np.float32)*.6
        p=framing.default_frame()
        p["angle"]=a
        out,alpha=framing.apply(r,np.ones(r.shape[:2],np.float32),p)
        np.testing.assert_allclose(alpha,1.,atol=.00001)
        np.testing.assert_allclose(out,.6,atol=.00001)


@pytest.mark.parametrize("mask",[
    {"kind":"color","tolerance":-3},{"kind":"invalid"},{"kind":"radial","start":[-1,.5]},
    {"kind":"luma","low":92,"high":10},{"kind":"linear","end":[.5,.22]},
    {"kind":"paint","brushes":[{"mode":"add","points":[]}]},
    {"kind":"paint","brushes":[{"mode":"add","points":[[0,1]],"radius":.1,"strength":2}]},
    {"kind":"subject","enabled":1},{"kind":"background","adjust":{"exposure":-3.01}},
    {"kind":"color","adjust":{"shadows":float("nan")}},
])
def test_local_masks_reject_invalid(mask):
    with pytest.raises(ValueError):
        recipe.validate_portrait_state({"masks":[mask]})


def test_mask_blend_paint_alpha_erase_and_roundtrip(entries,tmp_path):
    doc=engine.load_document(entries[0])
    layer=dict(kind="paint",adjust={"exposure":.8},brushes=[
        dict(mode="add",radius=.1,points=[[.3,.5],[.7,.5]]),
        dict(mode="erase",radius=.07,points=[[.5,.5]])])
    s=dict(masks=[layer],frame={"turns":1,"angle":-3.2})
    m=recipe.validate_portrait_state(s)["masks"][0]
    mask=local_masks.weight(doc,m)
    assert mask[74,80]>.9 and mask[74,111]<.01
    p=dict(grade_highlights_sat=28,grade_highlights_hue=31,curve_red=[[0,0],[.5,.65],[1,1]])
    a=engine.render(doc,p,portrait_state=s)
    b=engine.render(doc,p,portrait_state={"frame":s["frame"]})
    assert np.max(abs(a-b))>.01
    path=tmp_path/"qy.json"
    recipe.save_recipe(path,doc,p,s)
    rec=recipe.load_recipe(path)
    assert rec["version"]==5
    np.testing.assert_array_equal(engine.render(doc,rec["params"],portrait_state=rec["portrait_state"]),a)


def test_sync_uses_effective_values_and_preserves_local(entries):
    base=recipe.validate_params(dict(portrait_style="cream_soft",portrait_style_amount=75,exposure=.2))
    from qingying.styles import resolve_style_params
    expected=resolve_style_params(base)
    preset=sync.make_preset("分组测试",base,["color","light","skin"])
    assert not (set(preset["values"]) & {"face","strokes","hair_fill_amount","waist_slim","hairline_shift"})
    s=recipe.validate_portrait_state(dict(frame={"turns":1},local_strokes=[
        dict(mode="burn",points=[[.52,.48]],radius=.03,strength=.4)]))
    p=recipe.validate_params(dict(sharpness=20,denoise_luma=18))
    a,t,w=sync.apply_preset(p,s,preset)
    assert w and s==t and a["exposure"]==expected["exposure"] and a["skin_smooth"]==0
    assert a["hsl"]==expected["hsl"] and a["sharpness"]==20 and a["denoise_luma"]==18
    assert sync.apply_preset(a,t,preset)[0]==a
    t["frame"]["turns"]=2
    assert s["frame"]["turns"]==1 and base["portrait_style"]=="cream_soft"


def test_project_history_and_move(entries,tmp_path):
    states={}
    info={path:{**catalog.default_info(),"rating":i,"label":i+2,"flag":"keep"} for i,path in enumerate(entries)}
    one=entries[0]
    saved=catalog.new_state()
    for i in range(29):
        s={"frame":{"turns":i%4}}
        pair=recipe.validate_params(dict(exposure=i/10.)),recipe.validate_portrait_state(s)
        saved=catalog.append_edit(saved,pair)
    states[one]=saved
    target=tmp_path/"初选.qystudio"
    catalog.save_project(target,entries,info,states,one,entries[:2])
    opened=catalog.open_project(target)
    assert opened.current==one and opened.selection==entries[:2]
    assert opened.paths==entries and opened.records[entries[1]]["label"]==3
    assert opened.states[one]["history"]==saved["history"][-20:]
    assert opened.states[one]["snapshot"]==saved["snapshot"]
    assert str(tmp_path) not in target.read_text()
    assert opened.records[one]["sha256"]==engine.hash_file(one)
    Path(one).write_bytes(Path(entries[1]).read_bytes())
    with pytest.raises(ValueError):
        catalog.check_source(engine.load_document(one),opened.records[one]["sha256"])


def test_failed_project_write_leaves_previous_snapshot(entries,tmp_path):
    file=tmp_path/"project.qystudio"
    catalog.save_project(file,entries,{}, {},entries[0])
    old=file.read_bytes()
    with pytest.raises(ValueError):
        catalog.save_project(file,entries,{entries[0]:{"rating":9}},{},entries[0])
    assert file.read_bytes()==old
    with pytest.raises(ValueError):
        catalog.atomic_json(file,{"bad":float("inf")})
    assert file.read_bytes()==old


def test_batch_failure_rename_retry_and_source_hash(entries,tmp_path):
    out=tmp_path/"交付"
    before=[engine.hash_file(f) for f in entries]
    items=[batch.Item.from_pair(p,h,number=i+1) for i,(p,h) in enumerate(zip(entries,before))]
    fault=tmp_path/"broken.png"
    fault.write_text("corrupt")
    items[1]=replace(items[1],path=str(fault))
    options=batch.Output(str(out),".png",max_edge=128,sidecar=True)
    def save(item,cancel):
        return batch.export_item(item,options,entries,cancel=cancel)
    results=batch.run(items,save)
    assert [r.status for r in results]==["done","failed","done"]
    assert results[0].output!=results[2].output
    for r in results[::2]:
        assert Path(r.sidecar).exists()
        assert recipe.load_recipe(r.sidecar)["source"]["sha256"]==r.item.sha256
        with Image.open(r.output) as im:
            assert im.mode=="RGBA" and im.size==(128,87) and im.info["icc_profile"]
    fault.write_bytes(Path(entries[1]).read_bytes())
    again=batch.run([results[1].item],save)
    assert again[0].status=="done" and again[0].item.number==2
    assert [engine.hash_file(f) for f in entries]==before
    assert not list(out.glob("*.tmp"))


def test_cancel_only_publishes_completed_items(entries,tmp_path):
    options=batch.Output(str(tmp_path/"out"))
    items=[batch.Item.from_pair(p) for p in entries]
    done=[]
    def record(pos,total,result):
        if result.status=="done":
            done.append(result.output)
    rows=batch.run(items,lambda item,cancel:batch.export_item(item,options,cancel=cancel),
                   progress=record,cancel=lambda:bool(done))
    assert [r.status for r in rows]==["done","cancelled","cancelled"]
    assert [str(f) for f in (tmp_path/"out").iterdir()]==done


@pytest.mark.parametrize("template",["../x","A/B","xx*","{unrecognized}","x:",""])
def test_template_invalid(template,tmp_path):
    with pytest.raises(ValueError):
        batch.Output(str(tmp_path),template=template).validate()


def test_auto_repeatable_and_not_uniform(entries):
    d=engine.load_document(entries[0])
    dark=engine.Document("dark.jpg",d.rgb*.085)
    report=analysis.analyze_document(d)
    first=analysis.apply_suggestion(recipe.default_params(),report)
    assert first==analysis.apply_suggestion(first,report)
    assert analysis.analyze_document(dark)["patch"]["exposure"]>first["exposure"]
    assert not report["measurements"]["portrait_available"]
    assert not first["face_slim"] and not first["skin_smooth"]
    assert analysis.analyze_document(d,strength=0)["patch"]=={}


def test_preset_parameter_disjointness():
    keys=[k for name,fields in sync.GROUPS.values() for k in fields]
    assert len(keys)==len(set(keys))
    assert set(keys)<=set(recipe.default_params())
    assert not (set(keys)&{"hairline_shift","hair_cleanup_amount","hair_fill_amount","arm_slim"})
