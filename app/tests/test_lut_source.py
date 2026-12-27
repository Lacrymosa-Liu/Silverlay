"""A receipt, a preview and the pixels they describe must agree on LUT bytes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import os

import numpy as np
from PIL import Image
import pytest

from qingying import batch, engine, export_resume as er, looks, lut_recovery, lut_source
from qingying.preview_cache import PreviewCache
from tests.test_export_resume import export, output, scope
from tests.test_library_review import paths


def replace_cube(path, invert=False, *, inplace=False, invalid=False):
    text = "LUT_3D_SIZE 2\n" + "".join(
        f"{1-x if invert else x}.0 {y}.0 {z}.0\n"
        for z in range(2) for y in range(2) for x in range(2))
    if invalid:
        text = text.replace("LUT_3D_SIZE 2","LUT_3D_SIZE 8")
    source = path if inplace else path.with_suffix(".update")
    source.write_bytes(text.encode("ascii"))
    os.utime(source,(1_700_000_000,1_700_000_000))
    if not inplace:
        source.replace(path)
    return {"lut_path":str(path),"lut_amount":100}


@pytest.mark.parametrize("inplace",[False,True])
def test_same_size_same_time_must_refresh_pixels_preview_and_receipt(
        scope,output,paths,tmp_path,inplace):
    cube = tmp_path/"订单.cube"
    params = replace_cube(cube)
    stamp = cube.stat()
    item = batch.Item.from_pair(paths[0],pair=(params,None))
    settings = replace(output,ext=".png",sidecar=False)
    doc = engine.load_document(paths[0])
    cache = PreviewCache()
    first = engine.render_with_alpha(doc,params,cache=cache)[0]
    old = export(scope,settings,[item])[0]
    assert old.status=="done"
    ticket = er.recent(scope,paths)[0]
    replace_cube(cube,True,inplace=inplace)
    assert (cube.stat().st_size,cube.stat().st_mtime_ns)==(stamp.st_size,stamp.st_mtime_ns)
    assert lut_recovery.validate(cube)==str(cube.resolve())
    current = engine.render_with_alpha(doc,params,cache=cache)[0]
    assert cache.stage_hits["finished"]==0 and cache.stage_hits["portrait"]==1
    assert not np.array_equal(current,first)
    np.testing.assert_allclose(current[:,:,0],1-first[:,:,0],atol=1e-6)
    np.testing.assert_array_equal(current,engine.render(doc,params))
    changed = export(scope,settings,[item],ticket)[0]
    assert changed.status=="done" and changed.output!=old.output
    with Image.open(old.output) as a, Image.open(changed.output) as b:
        assert a.getpixel((0,0))==(20,58,143)
        assert b.getpixel((0,0))==(235,58,143)
    retained = export(scope,settings,[item],ticket)[0]
    assert retained.status=="verified" and retained.output==changed.output
    replace_cube(cube,invalid=True,inplace=inplace)
    assert lut_recovery.problem(cube)
    with pytest.raises(looks.CubeFormatError):
        engine.render_with_alpha(doc,params,cache=cache)
    assert export(scope,settings,[item],ticket)[0].status=="failed"


def test_one_snapshot_per_render_even_if_replaced_during_scene(tmp_path,paths,monkeypatch):
    cube = tmp_path/"scene.cube"
    params = replace_cube(cube)
    doc = engine.load_document(paths[0])
    reference = engine.render(doc,params)
    cache = PreviewCache()
    original = engine._render_scene
    def replace_before_local(*args,**kwargs):
        replace_cube(cube,True)
        return original(*args,**kwargs)
    monkeypatch.setattr(engine,"_render_scene",replace_before_local)
    rendered = engine.render_with_alpha(doc,params,cache=cache)[0]
    np.testing.assert_array_equal(reference,rendered)
    next_frame = engine.render_with_alpha(doc,params,cache=cache)[0]
    assert not np.array_equal(reference,next_frame)
    np.testing.assert_array_equal(next_frame,engine.render(doc,params))


def test_pinned_version_is_local_and_ignores_other_paths(tmp_path):
    path = tmp_path/"a.cube"
    params = replace_cube(path)
    pinned = lut_source.snapshot(path)
    assert lut_source.fingerprint(params)==pinned.digest==sha256(path.read_bytes()).hexdigest()
    replace_cube(path,True)
    other = replace_cube(tmp_path/"b.cube",True)
    current = lut_source.fingerprint(params)
    with lut_source.use(pinned):
        assert lut_source.fingerprint(params)==current!=pinned.digest
        assert lut_source.for_render(params) is pinned
        assert lut_source.for_render(other).digest==current
        with ThreadPoolExecutor(1) as worker:
            assert worker.submit(lut_source.for_render,params).result().digest==current
        with pytest.raises(engine.RenderCancelled):
            with lut_source.use(None):
                assert lut_source.for_render(params).digest==current
                lut_source.snapshot(path,cancel=lambda:True)
        assert lut_source.for_render(params) is pinned
    assert lut_source.for_render(params).digest==current
    path.unlink()
    assert lut_source.for_render({**params,"lut_amount":0}) is None
    assert lut_source.fingerprint({**params,"lut_amount":0})==""


def test_warm_cache_reuses_decoded_table_and_respects_limits(tmp_path,monkeypatch):
    path = tmp_path/"warm.cube"
    params = replace_cube(path)
    path.write_bytes(b'TITLE "cached"\n'+path.read_bytes())
    warm = lut_source.snapshot(path)
    monkeypatch.setattr(looks,"parse_cube",lambda *_a,**_k:pytest.fail("unexpected reparse"))
    assert lut_source.snapshot(path).cube is warm.cube
    assert not warm.cube.values.flags.writeable
    monkeypatch.setattr(looks,"MAX_CUBE_BYTES",64)
    with pytest.raises(looks.CubeFormatError):
        lut_source.fingerprint(params)
    with pytest.raises(looks.CubeFormatError):
        lut_source.snapshot(path)
    with pytest.raises(ValueError):
        lut_source.snapshot(tmp_path)


@pytest.mark.parametrize("restore_before_publish",[True,False])
def test_delivery_race_renders_pinned_version_or_stops_before_publish(
        tmp_path,scope,output,paths,restore_before_publish):
    path = tmp_path/"race.cube"
    params = replace_cube(path)
    item = batch.Item.from_pair(paths[0],pair=(params,None))
    settings = replace(output,ext=".png")
    delivery = er.Delivery(scope,settings,[item])
    def change_during_render(it,*,cancel,before_publish):
        replace_cube(path,True)
        def changed(temp,*args):
            with Image.open(temp) as raster:
                assert raster.getpixel((0,0))==(20,58,143)
            if restore_before_publish:
                replace_cube(path)
            return before_publish(temp,*args)
        return batch.export_item(it,settings,cancel=cancel,before_publish=changed)
    result = delivery.run(change_during_render)[0]
    ticket = er.recent(scope,paths)[0]
    if restore_before_publish:
        assert result.status=="done",result.message
        assert export(scope,settings,[item],ticket)[0].status=="verified"
    else:
        assert result.status=="failed" and "调色文件" in result.message
        assert ticket.finished==0 and not list(Path(settings.directory).iterdir())
        retry = export(scope,settings,[item],ticket)[0]
        assert retry.status=="done"
        with Image.open(retry.output) as raster:
            assert raster.getpixel((0,0))==(235,58,143)


def test_changed_lut_during_verification_cannot_repair_wrong_sidecar(
        scope,output,paths,tmp_path,monkeypatch):
    path = tmp_path/"verify.cube"
    params = replace_cube(path)
    item = batch.Item.from_pair(paths[0],pair=(params,None))
    original = export(scope,output,[item])[0]
    ticket = er.recent(scope,paths)[0]
    side = Path(original.sidecar)
    side.unlink()
    read = er._fingerprint
    def replace_after_image(target,cancel):
        digest = read(target,cancel)
        if Path(target)==Path(original.output):
            replace_cube(path,True)
        return digest
    monkeypatch.setattr(er,"_fingerprint",replace_after_image)
    failed = export(scope,output,[item],ticket)[0]
    assert failed.status=="failed" and "调色文件" in failed.message and not side.exists()
    retry = export(scope,output,[item],ticket)[0]
    assert retry.status=="done" and retry.output!=original.output and not side.exists()


def test_read_only_ledger_still_rejects_mid_render_colour_change(scope,output,paths,tmp_path):
    scope.folder.parent.mkdir(parents=True)
    scope.folder.write_bytes(b"read only")
    path = tmp_path/"fallback.cube"
    params = replace_cube(path)
    item = batch.Item.from_pair(paths[0],pair=(params,None))
    delivery = er.Delivery(scope,output,[item])
    def change(it,**options):
        replace_cube(path,True)
        return batch.export_item(it,output,**options)
    failure = delivery.run(change)[0]
    assert delivery.warning and delivery.ticket is None
    assert failure.status=="failed" and "调色文件" in failure.message
    assert not list(Path(output.directory).iterdir())
    assert export(scope,output,[item])[0].status=="done"


def test_cancel_inside_cube_parser_does_not_cache_partial_table(tmp_path,monkeypatch):
    path = tmp_path/"large.cube"
    path.write_bytes(b'LUT_3D_SIZE 9\n'+b'+0.00e0 0.000000\t1.0e-2\r\n'*(9**3))
    original = looks.parse_cube
    parsing = False
    def enter(*a,**kw):
        nonlocal parsing
        parsing = True
        return original(*a,**kw)
    monkeypatch.setattr(looks,"parse_cube",enter)
    with pytest.raises(engine.RenderCancelled):
        lut_source.snapshot(path,cancel=lambda:parsing)
    selected = lut_source.snapshot(path)
    assert selected.cube.size==9
    np.testing.assert_allclose(selected.cube.values[0,0,0],[0,0,.01])
