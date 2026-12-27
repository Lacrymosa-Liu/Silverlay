"""Production-path regressions for persisted hair protection and wide-frame fill."""
import copy
import os
import numpy as np
from PIL import Image
import pytest
from qingying import engine, recipe
from qingying.hair_fill import apply_hair_fill
from qingying.hair_masks import face_protect_mask, hair_edit_guard, remember_faces
from test_hair_masks import _face
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

def faces():
    return [dict(_face(x,.5,.20,i),bbox=[x-.1,.4,.2,.2],face_count=2)
            for i,x in enumerate((.25,.75))]
def line(y=.48):
    return {'points':[[.12,y],[.24,y]],'radius':.003,'strength':1.}
def test_legacy_multiple_faces_cannot_become_silently_complete():
    a,b=faces(); st=recipe.validate_portrait_state({'face':b,'hair_cleanup':[line()]})
    m,status,allow=hair_edit_guard((400,800),st)
    assert m is not None and (status,allow)==('partial',False)
    st['hair_protect']=remember_faces(st,[b]);st['face']=None
    re=recipe.validate_portrait_state(st)
    assert hair_edit_guard((400,800),re)[1:]==('partial',False)
    re['hair_protect']=remember_faces(re,[a,b])
    g,status,allow=hair_edit_guard((400,800),re)
    assert status=='ok' and allow and np.all(g[face_protect_mask(g.shape,a)[0]>0])
    for v in (True,0,101,1.5):
        with pytest.raises(ValueError):recipe.validate_portrait_state({'hair_protect':{'expected_faces':v}})
def test_old_recipe_migrates_before_first_render_and_candidate_uses_saved_faces(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication,QDialog
    from qingying.ui import MainWindow
    from qingying import portrait, hair_candidate_dialog
    from test_hair_protect_persist import _settle
    app=QApplication.instance() or QApplication([]);a,b=faces()
    src=tmp_path/'synthetic.png';Image.new('RGB',(800,400),(145,137,130)).save(src)
    rp=tmp_path/'recipe.json';recipe.save_recipe(rp,engine.load_document(src),recipe.default_params(),
                                                 {'face':b,'hair_cleanup':[line()]})
    before=rp.read_bytes()
    monkeypatch.setattr(portrait,'detect_faces',lambda rgb:copy.deepcopy([a,b]))
    window=MainWindow();window.error=lambda m:pytest.fail(m);window.show()
    try:
        window.open_recipe(str(rp));_settle(app,window)
        assert len(window.portrait['hair_protect']['faces'])==2 and rp.read_bytes()==before
        # A detector may miss A next time: the current preview still owes A protection.
        window.faces=[b]
        seen=[]
        class Probe:
            def __init__(self,rgb,alpha,parent,protected=None):seen.append(protected)
            def exec(self):return QDialog.DialogCode.Rejected
        monkeypatch.setattr(hair_candidate_dialog,'HairCandidateDialog',Probe)
        window._hair_candidates()
        assert len(seen)==1 and np.all(seen[0][face_protect_mask((400,800),a)[0]>0])
    finally:
        window.saved_signature=window.signature();window.close()
def test_wide_fill_subpixel_donors_block_exactly_and_positive_control_changes():
    h,w=30,40000; yy,xx=np.indices((h,w))
    src=np.stack([.3+.05*(xx%4),.2+.02*(yy%9),.4+.025*(xx%7)],-1).astype(np.float32)
    rec={'points':[[35000/(w-1),15/(h-1)]],'source':[100.5/(w-1),13.5/(h-1)],'radius':.0001,'strength':1.};st={'hair_fill':[rec]}
    alpha=np.ones((h,w),np.float32);alpha[15,35001]=.5
    guard=np.zeros((h,w),bool);guard[13,100]=True;guard[17,35000]=True
    alt=src.copy();alt[guard]=[.99,0,.99]
    old=apply_hair_fill(src,st,alpha);out=apply_hair_fill(src,st,alpha,guard);new=apply_hair_fill(alt,st,alpha,guard)
    assert not np.array_equal(old[15,35000],src[15,35000])
    np.testing.assert_array_equal(out[15,35000],src[15,35000])
    np.testing.assert_array_equal(out[guard],src[guard]);np.testing.assert_array_equal(out[~guard],new[~guard])
    np.testing.assert_array_equal(out[alpha<1],src[alpha<1]);assert np.any(out[~guard]!=src[~guard])
def test_large_frame_remap_tiles_match_small_reference():
    import cv2
    from qingying.hair_fill import _remap_translated
    rng=np.random.default_rng(64);patch=rng.random((13,2800,3),dtype=np.float32)
    yy,xx=np.mgrid[0:13,0:2700].astype(np.float32)
    wide=np.zeros((13,41000,3),np.float32);wide[:,35000:37800]=patch
    expected=cv2.remap(patch,xx+.375,yy+.625,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    actual=_remap_translated(wide,xx+35000.375,yy+.625)
    np.testing.assert_array_equal(actual,expected)
def test_headless_array_replace_keeps_old_face_on_freshly_reopened_recipe(tmp_path):
    # Actual SDK tool dispatch with a fresh EditorSession, not a method-body stub.
    import asyncio
    from qingying.mcp_server import EditorSession,create_server
    session=EditorSession();sv=create_server(session);a,b=faces()
    src=tmp_path/'s.png';Image.new('RGB',(800,400),(97,137,111)).save(src)
    state={'face':b,'hair_cleanup':[line()],'hair_protect':remember_faces({},[a,b],True)}
    session.replace_document(engine.load_document(src),recipe.default_params(),state)
    assert session.faces==[]
    result=asyncio.run(sv.call_tool('set_retouch_state',{'patch':{'hair_cleanup':[line()]},'expected_revision':session.revision,'replace':True}))
    assert not result.is_error
    record=session.retouch['hair_protect']
    assert len(record['faces'])==2 and record['allow_unprotected'] is False
    m=hair_edit_guard((400,800),session.retouch)[0]
    assert np.all(m[face_protect_mask(m.shape,a)[0]>0])
