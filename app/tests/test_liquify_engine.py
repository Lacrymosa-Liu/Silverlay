import copy
import importlib.util
from pathlib import Path
import time
import cv2
import numpy as np
import pytest
from qingying.geometry import apply_geometry,liquify_displacement,_validate_liquify
from qingying.recipe import validate_portrait_state
from test_geometry import grid,sample_face,stroke

def path(points=None,**kw):
    return dict(mode="push_path",points=points or [[.3,.5],[.5,.5],[.5,.7]],radius=.1,strength=.3,hardness=.6,**kw)

def test_legacy_direct_renderer_is_bit_exact_to_backup():
    backup=Path(__file__).resolve().parents[3]/"liquify_engine_backup_20261117_1940"/"geometry.py"
    import sys
    if not backup.is_file():
        from qingying.geometry import _apply_geometry_legacy
        old=type("LegacyReference",(),{"apply_geometry":staticmethod(_apply_geometry_legacy)})
    else:
        spec=importlib.util.spec_from_file_location("qingying_legacy_liquify_reference",backup)
        old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    src=grid();alpha=src[...,0].copy()
    ops=[stroke(),stroke("grow",strength=.4)]
    params={"face_width":-33,"eye_size":17}
    x,xa=old.apply_geometry(src,sample_face(),params,ops,alpha)
    y,ya=apply_geometry(src,sample_face(),params,ops,alpha)
    np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(xa,ya)

def test_legacy_recipe_coordinates_keep_float_precision():
    op=stroke(start=(.1234567890123,.456789012345))
    assert validate_portrait_state({"liquify":[op]})["liquify"]==[op]

def test_new_zero_is_identity_without_face_and_source_unchanged():
    src=grid();before=src.copy();p=path();p["strength"]=0
    out,_=apply_geometry(src,None,{},[p])
    np.testing.assert_array_equal(out,src);np.testing.assert_array_equal(before,src)

def test_bent_path_not_single_chord_and_both_legs_act():
    p=path();dx,dy=liquify_displacement([p],[],240,200)
    assert dx[100,84]<0 and abs(dy[100,84])<1e-5
    assert dy[120,120]<0
    chord=path(points=[[.3,.5],[.5,.7]])
    cx,cy=liquify_displacement([chord],[],240,200)
    assert np.max(abs(dx-cx))+np.max(abs(dy-cy))>1

def test_collinear_event_density_independent():
    a=path(points=[[.2,.5],[.7,.5]])
    b=path(points=[[.2,.5],[.3,.5],[.4,.5],[.7,.5]])
    x,y=liquify_displacement([a],[],240,200);xx,yy=liquify_displacement([b],[],240,200)
    np.testing.assert_allclose(x,xx,atol=2e-5);np.testing.assert_allclose(y,yy,atol=2e-5)

def test_restore_full_coverage_returns_original():
    p=path(points=[[.45,.5],[.55,.5]]);p["radius"]=.04
    restore={"mode":"restore","points":[[.5,.5]],"radius":.3,"strength":1}
    src=grid()
    out,_=apply_geometry(src,None,{},[p,restore])
    np.testing.assert_array_equal(out,src)

def test_partial_restore_reduces_displacement():
    p=path(points=[[.45,.5],[.55,.5]])
    r={"mode":"restore","points":[[.5,.5]],"radius":.3,"strength":.5}
    x,y=liquify_displacement([p],[],240,200);a,b=liquify_displacement([p,r],[],240,200)
    assert np.sum(abs(a))+np.sum(abs(b))<np.sum(abs(x))+np.sum(abs(y))

def test_restore_is_ordered_and_does_not_disable_future_push():
    p=path(points=[[.45,.5],[.55,.5]]);p["radius"]=.04
    r={"mode":"restore","points":[[.5,.5]],"radius":.3,"strength":1}
    x,y=liquify_displacement([p,r,p],[],240,200);a,b=liquify_displacement([p],[],240,200)
    np.testing.assert_allclose(x,a);np.testing.assert_allclose(y,b)

def test_protection_is_zero_for_manual_and_face_sliders():
    prot=[{"mode":"add","points":[[.5,.5]],"radius":.2}]
    dx,dy=liquify_displacement([path()],prot,240,200)
    assert dx[100,120]==dy[100,120]==0
    src=grid()
    out,_=apply_geometry(src,sample_face(),{"face_width":-50},[path()],protect=prot)
    np.testing.assert_array_equal(out[90:110,110:130],src[90:110,110:130])

def test_protection_erase_restores_editability():
    add={"mode":"add","points":[[.5,.5]],"radius":.2}
    erase={"mode":"erase","points":[[.5,.5]],"radius":.2}
    a,b=liquify_displacement([path()],[add,erase],240,200)
    assert abs(a[100,120])+abs(b[100,120])>0

def test_new_edges_and_alpha_and_replay():
    src=grid();alpha=src[...,0].copy()
    ops=[path(points=[[0,.5],[.2,.5]])]
    out,a=apply_geometry(src,None,{},ops,alpha)
    for key in (0,-1):np.testing.assert_array_equal(out[key],src[key]);np.testing.assert_array_equal(out[:,key],src[:,key])
    assert np.isfinite(out).all() and np.isfinite(a).all()
    replay,aa=apply_geometry(src,None,{},copy.deepcopy(ops),alpha)
    np.testing.assert_array_equal(out,replay);np.testing.assert_array_equal(a,aa)

def test_normalized_preview_export_close():
    p=path();a,b=liquify_displacement([p],[],240,200);x,y=liquify_displacement([p],[],480,400)
    x=cv2.resize(x/2,(240,200));y=cv2.resize(y/2,(240,200))
    assert np.mean(abs(a-x))<.04 and np.mean(abs(b-y))<.04

@pytest.mark.parametrize("op",[
 {"mode":"push_path","points":[[.5,.5]],"radius":.1,"strength":.5},
 {"mode":"restore","points":[[.5,.5]],"radius":.1,"strength":True},
 {"mode":"push_path","points":[[.2,.5],[.5,.5]],"radius":.1,"strength":.5,"hardness":float("nan")},
 {"mode":"grow","points":[[.5,.5]],"radius":.1,"strength":.5,"duration":float("inf")},
 {"mode":"restore","points":[[2,.5]],"radius":.1,"strength":.5},
 {"mode":"restore","points":[[.5,.5]],"radius":.1,"strength":.5,"extra":1},
])
def test_invalid_contract_rejected_both_direct_and_recipe(op):
    with pytest.raises(ValueError):liquify_displacement([op],[],80,80)
    with pytest.raises(ValueError):validate_portrait_state({"liquify":[op]})

def test_caps_and_protection_validation():
    p=path(points=[[.5,.5]]*5001)
    with pytest.raises(ValueError):validate_portrait_state({"liquify":[p]})
    p=path(points=[[.5,.5]]*5000)
    with pytest.raises(ValueError):validate_portrait_state({"liquify":[p]*21})
    with pytest.raises(ValueError):validate_portrait_state({"liquify_protect":[{"mode":"add","points":[],"radius":.1}]})

def test_radial_duration_and_zero():
    p={"mode":"grow","points":[[.5,.5]],"radius":.1,"strength":.5,"duration":0}
    x,y=liquify_displacement([p],[],240,200)
    assert np.count_nonzero(x)==np.count_nonzero(y)==0
    p["duration"]=1
    x,y=liquify_displacement([p],[],240,200)
    assert np.max(abs(x))+np.max(abs(y))>0

def test_protection_state_roundtrip():
    state={"liquify":[path()],"liquify_protect":[{"mode":"add","points":[[.5,.5]],"radius":.1}]}
    a=validate_portrait_state(state);assert validate_portrait_state(a)==a
