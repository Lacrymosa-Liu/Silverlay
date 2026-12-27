import numpy as np
import cv2
import pytest
from qingying.hair_candidates import propose_strokes
from qingying.hair import apply_hair_cleanup

def fixture():
    a=np.ones((256,256,3),np.float32)*.7
    cv2.line(a,(80,60),(92,170),(.1,.1,.1),2)
    return a

def test_proposals_do_not_mutate_and_use_existing_schema():
    a=fixture();before=a.copy();cs=propose_strokes(a,(10,10,240,240));assert cs
    assert np.array_equal(a,before)
    for c in cs:
        s=c['stroke'];assert set(s)=={'points','radius','strength'}
        assert np.isfinite(np.array(s['points'])).all()
        assert (np.array(s['points'])>=0).all() and (np.array(s['points'])<=1).all()
    b=apply_hair_cleanup(a,{'hair_cleanup':[cs[0]['stroke']]})
    assert np.array_equal(a[:40],b[:40]);assert np.array_equal(a[:,150:],b[:,150:])

def test_protected_strand_rejected_whole():
    a=fixture();p=np.zeros(a.shape[:2],np.uint8);p[100:120,:]=1
    assert not propose_strokes(a,(10,10,240,240),protected=p)

def test_transparency_rejected():
    a=fixture();alpha=np.zeros(a.shape[:2],np.float32)
    assert not propose_strokes(a,(10,10,240,240),alpha=alpha)

def test_empty_and_small_roi():
    assert not propose_strokes(np.ones((64,64,3),np.float32),(0,0,64,64))
    assert not propose_strokes(fixture(),(0,0,3,3))

def test_boundary_strand_rejected():
    assert not propose_strokes(fixture(),(80,60,94,171))

def test_large_roi_rejected():
    with pytest.raises(ValueError):propose_strokes(np.zeros((1100,1100,3),np.float32),(0,0,1100,1100))
