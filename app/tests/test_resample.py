"""Check the portable native inverse sampler against its NumPy reference."""
import cv2
import numpy as np
import pytest
from qingying import pixels,resample


@pytest.mark.parametrize("h,w", [(1,1),(1,300),(92,1),(16,16),(841,501)])
@pytest.mark.parametrize("channels",[1,3])
def test_sampling_reference_and_sparse_grid(h,w,channels,monkeypatch):
    rng=np.random.default_rng(127+channels)
    shape=(h,w) if channels==1 else (h,w,channels)
    src=rng.random(shape,dtype=np.float32)
    y,x=np.mgrid[:h,:w].astype(np.float32)
    mx=np.clip(x+rng.normal(0,2,x.shape).astype(np.float32),0,w-1)
    my=np.clip(y+rng.normal(0,2,y.shape).astype(np.float32),0,h-1)
    mx[:,:w//3]=x[:,:w//3]
    my[:,:w//3]=y[:,:w//3]
    if mx.size>8:
        mx.ravel()[-3:]=(np.nan,-100,np.inf)
    orig=src.copy()
    expected=resample.reference(src,mx,my)
    result=resample.sample(src,mx,my)
    assert np.isfinite(result).all()
    assert np.array_equal(src,orig)
    assert np.array_equal(result[:,:w//3],src[:,:w//3])
    assert result.min()>=0 and result.max()<=1.
    np.testing.assert_allclose(result,expected,atol=5e-7)
    monkeypatch.setenv("SILVERLAY_NATIVE","0")
    assert np.array_equal(result.shape,resample.sample(src,mx,my).shape)
    np.testing.assert_array_equal(resample.sample(src,mx,my),expected)


def test_no_phase_steps_and_no_overshoot_on_line():
    y,x=np.mgrid[:440,:790].astype(np.float32)
    mx=x.copy()
    mx[:,12:-12]+=(.01+.98*y[:,12:-12]/440.)
    maps=resample.sample(np.stack([x,y,x*.1],axis=2),mx,y)
    np.testing.assert_allclose(maps[...,0],mx,rtol=0.,atol=7.e-5)
    assert np.all(np.diff(maps[:,183,0])>0.)
    line=np.where(x==183,.90,.18).astype(np.float32)
    out=resample.sample(line,mx,y)
    assert out.min()==np.float32(.18) and out.max()<=np.float32(.9)
    assert np.all(out[:,181]==np.float32(.18))
    assert np.all(out[:,184]==np.float32(.18))


def test_moderate_frequency_transfer():
    y,x=np.mgrid[:84,:602].astype(np.float32)
    pattern=lambda u:(.5+.2*np.sin(u*1.45)).astype(np.float32)
    mx=x+.46
    ref=pattern(mx)[:,2:-2]
    bilinear=cv2.remap(pattern(x),mx,y,cv2.INTER_LINEAR)[:,2:-2]
    result=resample.sample(pattern(x),mx,y)[:,2:-2]
    assert np.abs(result-ref).mean()<np.abs(bilinear-ref).mean()*.73


def test_on_bad_shape():
    a=np.zeros((45,45),np.float32)
    assert pixels.warp(a,a[:34],a) is None
    with pytest.raises(ValueError):
        resample.sample(a,a[:34],a)
    with pytest.raises(ValueError):
        resample.sample(np.zeros((45,45,2)),a,a)
