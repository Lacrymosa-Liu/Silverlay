"""Equivalence gates for the optional Win64/Linux pixel library."""
from __future__ import annotations
import os
import numpy as np
import pytest
import cv2
from qingying import engine,detail,regions,pixels,recipe

@pytest.fixture
def compiled(monkeypatch):
    monkeypatch.setenv("QINGYING_GPU","0")
    monkeypatch.setenv("SILVERLAY_NATIVE","1")
    if not pixels.enabled():
        pytest.skip("Optional kernels unavailable. Build with python tools/build_pixels.py.")
    cv2.setNumThreads(3)
    return np.random.default_rng(60994)


def test_unsupported_arrays_and_disabled_fallback_are_clean(monkeypatch):
    a=np.zeros((280,315,3),np.float32)
    par=recipe.validate_params({"highlights":3.})
    for arr in (a[:,::-1],a[:15],np.uint8(a),a[...,0],a[:,:,:1],np.ones((0,0,3),np.float32)):
        assert pixels.color(arr,par,None) is None
    monkeypatch.setenv("SILVERLAY_NATIVE","0")
    assert not pixels.status()["available"]
    assert pixels.color(a,par,None) is None
    assert pixels.protect(a[...,0],a[...,0],[],1,1) is None


@pytest.mark.parametrize("size",[(259,313),(792,1033)])
@pytest.mark.parametrize("values",[
    {"exposure":.147,"tint":-93.4,"temperature":87.2,"highlights":-31.2,"shadows":63.5,
     "whites":57,"blacks":-45,"saturation":-32.2,"vibrance":33},
    {"exposure":1.32,"temperature":5.6,"contrast":32.7,"whites":80.1,"highlight_rolloff":76.5},
    {"exposure":-2.8,"saturation":93.5,"vibrance":52.5,"highlight_rolloff":12.4,
     "curve":[[0,0],[.3,.56],[.68,.5],[.7,.54],[1,1]]},
    {"exposure":.74,"saturation":100,"highlights":-100,"contrast":100,"shadows":100,"vibrance":100},
])
def test_color_matches_reference(compiled,monkeypatch,size,values):
    rgb=compiled.uniform(-.02,1.05,(*size,3)).astype(np.float32)
    rgb[:30]=np.linspace(.0028,.00336,size[1],dtype=np.float32)[None,:,None]
    rgb.flags.writeable=False
    p=recipe.validate_params(values)
    doc=engine.Document("sensor.tif",rgb)
    actual=pixels.color(rgb,p,lambda:None)
    assert actual is not None and not np.shares_memory(actual,rgb)
    monkeypatch.setenv("SILVERLAY_NATIVE","0")
    wanted=engine._render_color(doc,p,None)
    diff=abs(actual-wanted)
    assert diff.max()<1.2e-5 and diff.mean()<2.2e-7,(diff.max(),diff.mean())


@pytest.mark.parametrize("amount",[.2,22.3,100.])
def test_background_and_sharp_match(compiled,monkeypatch,amount):
    rgb=compiled.random((620,1104,3),dtype=np.float32)
    weights=compiled.random(rgb.shape[:2],dtype=np.float32)
    weights[:30]=1
    weights[30:60]=0
    p=dict(bg_exposure=amount*.012,bg_temperature=-amount*.9,bg_saturation=amount*.44,bg_contrast=amount*.3)
    actual=regions.apply_background(rgb,weights,p)
    np.testing.assert_array_equal(actual[:30],rgb[:30])
    sharp=detail.masked_sharpen(rgb,83,amount,.87,lambda:None)
    monkeypatch.setenv("SILVERLAY_NATIVE","0")
    expected=regions.apply_background(rgb,weights,p)
    normal=detail.masked_sharpen(rgb,83,amount,.87,lambda:None)
    assert np.max(abs(actual-expected))<1.7e-5
    assert np.mean(abs(actual-expected))<1.5e-7
    np.testing.assert_allclose(sharp,normal,atol=4e-7,rtol=0.)


@pytest.mark.parametrize("shape",[(79,119),(163,25),(2,1),(711,922)])
def test_facial_protection_mask_center_alignment(compiled,shape):
    size=(722,963)
    soft,base=(compiled.random(size,dtype=np.float32) for i in range(2))
    soft[:5]=0
    base[:5]=0
    struct,spots,broad=(compiled.random(shape,dtype=np.float32) for i in range(3))
    def ref(a,b,gain):
        b=cv2.resize(b,size[::-1],interpolation=cv2.INTER_LINEAR)
        value=a*(1.-gain*b)
        value[value<1e-5]=0.
        return value
    tone,tex=pixels.protect(soft,base,(struct,spots,broad),.78,.61)
    first=ref(soft,broad,.78)
    second=ref(ref(base,struct,.78),spots,.61)
    for x,y in ((tone,first),(tex,second)):
        assert np.max(abs(x-y))<5e-5
        assert np.mean(abs(x-y))<2.0e-6
        assert not np.any(x[:5])


def test_stopping_one_render_does_not_leave_writers(compiled):
    rgb=compiled.random((900,1100,3),dtype=np.float32)
    original=rgb.copy()
    p=recipe.validate_params(dict(tint=46.))
    def halt():
        raise engine.RenderCancelled
    with pytest.raises(engine.RenderCancelled):
        pixels.color(rgb,p,halt)
    assert np.isfinite(pixels.color(rgb,p,None)).all()
    np.testing.assert_array_equal(rgb,original)
