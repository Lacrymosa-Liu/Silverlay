"""Regression checks for the optional jaw-to-neck blend."""
from copy import deepcopy

import numpy as np
import pytest

from qingying import (analysis, beauty, contour, engine, face_contact, face_shape,
                      geometry, jaw_edge, people, projection, recipe, sync)
from qingying.portrait_specs import JAW_FLOW
from tests.test_studio_portrait import _photo, _face


def _field(doc, p, s):
    settings=recipe.validate_params(p)
    state=recipe.validate_portrait_state(s)
    return projection.sampling_grid(doc.width,doc.height,projection.projector(doc,settings,state))


@pytest.mark.parametrize("base",[
    {}, {"jaw_width":-35.,"eye_size":21.}, {"v_face":-6.,"eye_tilt":12.},
    {"v_face":35.,"v_face_right":-41.},
])
def test_dormant_transition_does_not_select_another_renderer(base):
    d=_photo()
    state={"face":_face()}
    a=engine.render(d,base,portrait_state=state)
    b=engine.render(d,{**base,"jaw_flow_right":95.},portrait_state=state)
    np.testing.assert_array_equal(a,b)


def test_legacy_groups_and_independent_person_controls(tmp_path):
    assert all(recipe.default_params()[key]==0. for key in JAW_FLOW)
    assert set(JAW_FLOW)<=set(beauty.SHAPE_KEYS)&sync.SHAPE&set(people.PERSON_KEYS)
    old=sync.make_preset("V",{"v_face":33.},["shape"])
    old["values"].pop(JAW_FLOW[0])
    with pytest.raises(ValueError):
        sync.validate_preset(old)
    old["values"].pop(JAW_FLOW[1])
    assert sync.load_preset(sync.save_preset(tmp_path,old))==old
    a,b=_face(.25,.5,.35,2),_face(.75,.5,.35,2)
    p=recipe.validate_params({"v_face":52.,"jaw_flow_left":83.})
    s=recipe.validate_portrait_state({"face":a,"people":[{"face":b,"params":{"v_face":18.,"jaw_flow_right":46.}}]})
    q,t=people.select_person(p,s,b)
    assert q["jaw_flow_left"]==0 and q["jaw_flow_right"]==46.
    restored,st=people.select_person(q,t,a)
    assert restored["jaw_flow_left"]==83. and restored["jaw_flow_right"]==0.
    assert st["people"][0]["params"]["jaw_flow_right"]==46.


def test_one_side_and_switched_off_are_exact():
    d=_photo(490);s={"face":_face()};p={"v_face":58.}
    orig=_field(d,p,s)
    start=_field(d,{**p,"jaw_flow_right":0.},s)
    np.testing.assert_array_equal(start,orig)
    prev=0.
    for power in (15.,40.,73.,100.):
        r=_field(d,{**p,"jaw_flow_right":power},s)
        np.testing.assert_array_equal(orig[:,:240],r[:,:240])
        np.testing.assert_array_equal(orig[:231],r[:231])
        peak=float(np.abs(r-orig).max())
        assert peak>prev
        prev=peak
    left=_field(d,{**p,"jaw_flow_left":100.},s)
    np.testing.assert_array_equal(orig[:,250:],left[:,250:])
    assert np.abs(left-orig).max()>.001


def test_band_bounds_and_strips_use_the_same_inverse_displacement():
    w,h=660,811
    f=_face();p=geometry._checked_values(dict(v_face=58.,jaw_flow_left=100.,jaw_flow_right=100.))
    rows=face_shape.detail_fields(f,p,w,h)
    yy,xx=np.ogrid[:h,:w]
    for band in rows:
        assert band.transition is not None
        ax,ay,bx,by=contour.bounds(band,w,h)
        x=xx.astype(np.float32)-band.center[0]
        y=yy.astype(np.float32)-band.center[1]
        u=x*band.axes[0,0]+y*band.axes[0,1]
        v=x*band.axes[1,0]+y*band.axes[1,1]
        a,b=contour.displacement(band,u,v)
        for start in range(0,h,47):
            l,r=contour.displacement(band,u[start:start+47],v[start:start+47])
            np.testing.assert_array_equal(l,a[start:start+47])
            np.testing.assert_array_equal(r,b[start:start+47])
        a[ay:by,ax:bx]=b[ay:by,ax:bx]=0.
        assert not a.any() and not b.any()


@pytest.mark.parametrize("tool",["dodge","burn","heal","clone","smart"])
def test_source_brush_and_patch_follow_the_canvas_inverse(tool):
    d=_photo(440)
    s={"face":_face()};p=dict(v_face=50.,jaw_flow_right=100.)
    grid=_field(d,p,s)
    old=_field(d,{"v_face":50.},s)
    change=np.linalg.norm(grid-old,axis=2)
    v,u=np.unravel_index(change.argmax(),change.shape)
    assert change[v,u]>.002
    target=grid[v,u,:2].tolist()
    if tool in ("dodge","burn"):
        s["local_strokes"]=[dict(points=[target],radius=.021,strength=1.,mode=tool)]
    else:
        s["spots"]=[dict(source=[.48,.4],target=target,radius=.021,strength=1.,mode=tool)]
    expected,_=geometry.apply_geometry(engine.render(d,{},portrait_state=s),s["face"],p)
    actual=engine.render(d,p,portrait_state=s)
    np.testing.assert_array_equal(actual,expected)
    untouched=engine.render(d,p,portrait_state={"face":s["face"]})
    assert np.max(abs(actual[v-2:v+3,u-2:u+3]-untouched[v-2:v+3,u-2:u+3]))>.001
    protected=deepcopy(s)
    protected["liquify_protect"]=[dict(mode="add",points=[[float(u)/439,float(v)/439]],radius=.03)]
    mapped=_field(d,p,protected)
    np.testing.assert_allclose(mapped[v,u,:2],[u/439,v/439],atol=1.e-6)


def test_unsupported_or_obscured_source_never_recommends_a_continuation():
    stats=dict(jaw_edge_left=1.,jaw_edge_right=.2,yaw_proxy=.05)
    assert jaw_edge.recommend(stats,40.)["jaw_flow_left"]==100.
    for rejected in (dict(hand_jaw=.9),dict(contour_contact=.6),dict(hand_unavailable=True),
                     dict(yaw_proxy=.55),dict(cut_face=True),dict(occluded_features=True),dict(multiple_faces=True)):
        assert not any(jaw_edge.recommend({**stats,**rejected},40.).values())
    assert not jaw_edge.recommend(stats,-35.)
    blank=np.zeros((330,330,3),np.float32)
    packet=dict(width_proxy=200.,yaw_proxy=.03,roll_proxy=.02,eye_geometry_ok=True)
    assert not any(jaw_edge.observe(blank,_face(),packet).values())
    assert not jaw_edge.observe(blank,_face(),dict(packet,cut_face=True))


@pytest.mark.parametrize("other",["metadata","people"])
def test_group_warning_is_set_before_the_fit(monkeypatch,other):
    doc=_photo(420)
    first=_face(.5,.48,.48,2 if other=="metadata"else 1)
    state={"face":first}
    if other=="people":
        state["people"]=[dict(face=_face(.18,.28,.16,2),params={})]
    monkeypatch.setattr(face_contact,"inspect",lambda *_:{})
    seen=[]
    from qingying import fit_face
    def fit(face,w,h,form,stats,amount,policy):
        seen.append(stats.get("multiple_faces"))
        return {k:0. for k in beauty.SHAPE_KEYS},{"applied":True}
    original=analysis._measure
    def capture(*args):
        result=original(*args)
        result[0].update(occlusion_hint=0.,eye_geometry_ok=True,occluded_features=False,
                         cut_face=False,cut_eyes=False,cut_mouth=False,yaw_proxy=.05)
        return result
    monkeypatch.setattr(analysis,"_measure",capture)
    monkeypatch.setattr(fit_face,"fit",fit)
    analysis.analyze_document(doc,state,intent="cover",scope="shape",look="signature",shape=74.)
    assert seen==[True]
