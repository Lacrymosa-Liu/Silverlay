import numpy as np
from qingying.retouch import apply_retouch

def test_zero_and_outside_identity():
    rgb=np.full((120,160,3),.4,np.float32)
    assert apply_retouch(rgb,{}) is rgb
    state={"local_strokes":[{"mode":"dodge","points":[[.5,.5]],"radius":.05,"strength":1.}]}
    out=apply_retouch(rgb,state)
    assert out[60,80,0]>.4
    np.testing.assert_array_equal(out[:20],rgb[:20])
    np.testing.assert_array_equal(rgb,np.full_like(rgb,.4))

def test_clone_and_heal():
    rgb=np.full((100,100,3),.5,np.float32);rgb[48:53,48:53]=.1
    spot={"mode":"heal","source":[.3,.5],"target":[.5,.5],"radius":.09,"strength":1.}
    out=apply_retouch(rgb,{"spots":[spot]})
    assert out[50,50,0]>.45
    rgb[25:35,25:35]=[.8,.3,.2];spot.update(mode="clone",source=[.3,.3])
    out=apply_retouch(rgb,{"spots":[spot]})
    assert out[50,50,0]>.7 and out[50,50,1]<.4
    assert np.isfinite(out).all()
