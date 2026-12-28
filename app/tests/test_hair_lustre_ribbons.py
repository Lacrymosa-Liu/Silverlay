"""Local specular ribbon tests, including high-gamut and tiled rendering."""
import cv2
import numpy as np
import pytest
from qingying import hair_colour as hair

@pytest.mark.parametrize("scale",[.68,1.,2.,3.7])
def test_ribbon_has_no_tile_discontinuity(scale):
    yy,xx=np.mgrid[:530,:256]
    rng=np.random.default_rng(4)
    y=(22+13*np.sin(yy*.035)+3*np.sin(xx*.8)+rng.normal(0,.3,yy.shape)).astype(np.float32)
    lab=np.stack([y,y*0+4,y*0+6],-1)
    mask=np.ones_like(y);mask[:,:20]=0
    full=lab.copy()
    hair._flow(full,mask,scale,{'hair_lustre':100.})
    pad=round(scale*42)+4
    tiled=lab.copy()
    for row in range(0,len(y),211):
        stop=min(len(y),row+211);start=max(0,row-pad);end=min(len(y),stop+pad)
        crop=lab[start:end].copy()
        hair._flow(crop,mask[start:end],scale,{'hair_lustre':100.})
        tiled[row:stop]=crop[row-start:stop-start]
    np.testing.assert_allclose(full,tiled,atol=.001,rtol=0)

def test_saturated_shine_does_not_introduce_clipping():
    yy,xx=np.mgrid[:200,:220]
    q=np.exp(-.5*((yy-100)/14)**2).astype(np.float32)
    fib=np.sin(xx*.9).astype(np.float32)*.015
    rgb=np.stack([.55+.39*q+fib,.39+.34*q+fib,.24+.25*q+fib],-1).astype(np.float32)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2Lab)
    old=lab.copy()
    hair._flow(lab,np.ones_like(q),1.,{'hair_lustre':100.})
    after=cv2.cvtColor(lab,cv2.COLOR_Lab2RGB)
    assert not np.any((after.max(2)>.995)&(rgb.max(2)<.985))
    np.testing.assert_array_equal(lab[...,1:],old[...,1:])
    assert float(np.max(after-rgb))>.004

def test_isolated_pinpoints_not_boosted_like_a_light_ribbon():
    y=np.full((200,200),28.,np.float32)
    y[100,100]=50.
    lab=np.stack([y,y*0,y*0],-1)
    hair._flow(lab,np.ones_like(y),1.,{'hair_lustre':100.})
    assert abs(float(lab[100,100,0])-50.)<.3
