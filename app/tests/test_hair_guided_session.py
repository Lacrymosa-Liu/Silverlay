"""Safety, persistence, and full-original preview parity; no Qt and no models."""
import copy, json
import numpy as np
import pytest
from PIL import Image
from qingying import engine, recipe
from qingying.hair_guided_session import GuidedHairSession
from qingying.hair_masks import remember_faces
from test_hair_masks import _face

@pytest.fixture
def data(tmp_path):
    h,w=230,368;y,x=np.mgrid[:h,:w];curve=120+6*np.sin((x-60)/65)
    src=np.broadcast_to(np.float32(.68-.29*np.exp(-.5*((y-curve)/1.15)**2))[...,None],(h,w,3)).copy()
    original=tmp_path/'input.png';Image.fromarray(np.rint(src*255).astype('uint8')).save(original)
    d=engine.load_document(original);p=recipe.default_params();p['exposure']=.23;p['hair_cleanup_amount']=38.
    s=recipe.validate_portrait_state(None);f=_face(.76,.79,.24);f.update(bbox=[.6,.61,.32,.36],face_count=1)
    s['face']=f
    return d,p,s,[f],np.array([[63,124],[104,127],[146,129],[185,128],[211,127.]]),2.6

def test_native_png_and_saved_recipe_match_review_exactly(tmp_path,data):
    d,p,s,fs,q,r=data;before=copy.deepcopy((p,s));original=engine.hash_file(d.path);g=GuidedHairSession(d,p,s,fs)
    with pytest.raises(ValueError):g.take(d,p,s,fs)
    aft=g.preview(q,r);assert g.changed_pixels>100 and not aft.flags.writeable; assert not g.before.flags.writeable
    assert (p,s)==before;assert not g.before.flags.writeable
    candidate=g.take(d,p,s,fs);assert len(candidate['hair_cleanup'])==1 and candidate['hair_protect']['allow_unprotected'] is False
    with pytest.raises(ValueError):g.take(d,p,s,fs)
    recipe.save_recipe(tmp_path/'saved.qy',d,p,candidate);loaded=recipe.load_recipe(tmp_path/'saved.qy')
    engine.export_document(d,loaded['params'],tmp_path/'proof.png',portrait_state=loaded['portrait_state'])
    assert np.array_equal(np.asarray(Image.open(tmp_path/'proof.png')),np.rint(aft*255).astype('uint8'))
    assert (p,s)==before and engine.hash_file(d.path)==original and np.array_equal(aft[g.guard],g.before[g.guard])

@pytest.mark.parametrize('bad',['source_rgb','alpha','doc','faces','recipe','meta'])
def test_change_after_review_consumes_entire_permit(data,bad):
    d,p,s,fs,q,r=data;g=GuidedHairSession(d,p,s,fs);g.preview(q,r)
    if bad=='source_rgb':d.rgb=d.rgb.copy();d.rgb[0,0,0]=.12345
    elif bad=='alpha':d.alpha=np.ones(d.rgb.shape[:2],np.float32)
    elif bad=='doc':d=copy.copy(d)
    elif bad=='faces':fs=fs+[_face(.2,.8,.19)]
    elif bad=='recipe':p['contrast']=2.
    else:d.metadata['date_stamp']='altered'
    with pytest.raises(ValueError):g.take(d,p,s,fs)
    assert g.stroke is None

@pytest.mark.parametrize('case',['old_override','empty','invalid_new','partial_new','geometry','style_geometry','filter','zero','proxy','near_opaque','illegal_rough'])
def test_known_hazards_cannot_grant_permit(data,case):
    d,p,s,fs,q,r=data
    if case=='old_override':
        s['hair_protect']={'faces':[],'expected_faces':2,'allow_unprotected':True}
    elif case=='empty':s['face']=None;fs=[]
    elif case=='invalid_new':fs=fs+[{'invalid':True}]
    elif case=='partial_new':s['face']['face_count']=2
    elif case=='geometry':p['face_width']=3
    elif case=='style_geometry':p.update(portrait_style='natural_clear',portrait_style_amount=80)
    elif case=='filter':p.update(filter_style='fresh_mint',filter_amount=50)
    elif case=='zero':p['hair_cleanup_amount']=0
    elif case=='proxy':d=engine.prepare_preview(d,96)
    elif case=='near_opaque':d.alpha=np.ones(d.rgb.shape[:2],np.float32);d.alpha[115:135,115:129]=.9999997
    elif case=='illegal_rough':q=np.array([[-3,23],[20,10]])
    with pytest.raises(ValueError):
        g=GuidedHairSession(d,p,s,fs);g.preview(q,r)

def test_no_change_if_old_strokes_are_reinterpreted(data):
    d,p,s,fs,q,r=data
    # Previously unprotected stroke rendered; newly recorded second face guards it.
    f2=_face(.3,.32,.26);f2.update(bbox=[.15,.16,.3,.32],face_count=1)
    xy=np.asarray(f2['landmarks'])[33]*[d.width-1,d.height-1]
    p['hair_cleanup_amount']=100
    s['hair_cleanup']=[{'points':((xy+np.array([[-4,0],[4,0]]))/[d.width-1,d.height-1]).tolist(),'radius':2.5/d.width,'strength':1.}]
    s['hair_protect']=remember_faces(s,fs)
    xx,yy=np.rint(xy).astype(int);d.rgb=d.rgb.copy();d.rgb[yy-1:yy+2,xx-12:xx+13]=.02
    g=GuidedHairSession(d,p,s,fs+[f2])
    with pytest.raises(ValueError,match='超出|不同'):g.preview(q,r)
    assert g.stroke is None

def test_new_failed_gesture_clears_prior_confirmation(data):
    d,p,s,fs,q,r=data;g=GuidedHairSession(d,p,s,fs);g.preview(q,r)
    with pytest.raises(ValueError):g.preview([[10.,10.],[11.,10.]],r)
    with pytest.raises(ValueError):g.take(d,p,s,fs)
