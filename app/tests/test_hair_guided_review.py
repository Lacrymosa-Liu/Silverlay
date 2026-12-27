import cv2,numpy as np,pytest
from qingying.hair_guided_review import review_candidate
from qingying.hair import apply_hair_cleanup
@pytest.fixture()
def case():
 h,w=230,368;y,x=np.mgrid[:h,:w];bend=120+6*np.sin((x-60)/65)
 f=np.broadcast_to(np.float32(.68-.29*np.exp(-.5*((y-bend)/1.15)**2))[:,:,None],(h,w,3)).copy()
 p=np.array([[63,124],[104,127],[146,129],[185,128],[211,127.]])
 return f,p,2.6,(40,78,245,167),np.zeros((h,w),bool)
def test_only_offers(case):
 ref=case[0].copy();v=review_candidate(*case,guard_status='ok');assert v['status']=='preview_only' and not v['applied'] and v['requires_user_review'] and v['suggestion']
 assert np.array_equal(ref,case[0]) and np.any(apply_hair_cleanup(ref,{'hair_cleanup':[v['suggestion']]},None,case[-1])!=ref)
@pytest.mark.parametrize('st',['no_face','partial','invalid','unset'])
def test_missing_guard_fails(case,st):
 assert review_candidate(*case,guard_status=st)['suggestion'] is None
def test_no_guard(case):
 assert review_candidate(*case[:-1],None,guard_status='ok')['suggestion'] is None
@pytest.mark.parametrize('offset',[0,1])
def test_reject_unsafe_or_no_alpha_donor(case,offset):
 f,p,r,bb,g=case;g[:,136:159]=True;ff=f.copy();ff[g]=[1.,0.,1.];a=np.where(g,0.,1.).astype('float32')
 if offset:g[:]=False
 v=review_candidate(f,p,r,bb,g,guard_status='ok',alpha=a if offset else None);w=review_candidate(ff,p,r,bb,g,guard_status='ok',alpha=a if offset else None)
 assert v==w and v['suggestion'] is None
def test_adjacent_protected_rgb_not_used(case):
 f,p,r,bb,g=case;g[78:105,100:175]=True;z=f.copy();z[g]=[0,1,0]
 v=review_candidate(f,p,r,bb,g,guard_status='ok');w=review_candidate(z,p,r,bb,g,guard_status='ok')
 assert v==w and v['suggestion'] is not None
def test_flat_yields_no_suggestion(case):
 f,p,r,box,g=case;assert review_candidate(np.full_like(f,.5),p,r,box,g,guard_status='ok')['suggestion'] is None
def test_outside_box(case):
 f,p,r,bb,g=case;assert review_candidate(f,p,r,(100,90,134,151),g,guard_status='ok')['suggestion'] is None
