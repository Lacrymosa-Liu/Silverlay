"""Research only: guided strand proposal, never applies an edit. RGB float 0..1; coords in source pixels."""
import cv2,numpy as np
from .hair_candidates import footprint_is_clear
def sample_curve(pts,step=1.5):
 p=np.asarray(pts,float);p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>.05]]
 if len(p)<2:return np.empty((0,2))
 s=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()];u=np.linspace(0,s[-1],int(np.ceil(s[-1]/step))+1)
 return np.stack([np.interp(u,s,p[:,i]) for i in (0,1)],axis=1)
def norm(q):
 v=np.gradient(q,axis=0);return np.stack([-v[:,1],v[:,0]],axis=1)/np.maximum(np.linalg.norm(v,axis=1),1e-8)[:,None]
def stroke(sh,q,r):
 h,w=sh;return {'points':(np.asarray(q)/[w-1,h-1]).tolist(),'radius':float(r/w),'strength':1.}
def guided(rgb,guide,r,blocked,box,confidence=True):
 h,w=rgb.shape[:2];q=sample_curve(guide,1.8)
 if len(q)<12 or np.linalg.norm(np.diff(q,axis=0),axis=1).sum()>600:return None,{'reason':'bad_length'}
 bx,by,BX,BY=box
 if np.any(q[:,0]<bx) or np.any(q[:,0]>=BX) or np.any(q[:,1]<by) or np.any(q[:,1]>=BY):return None,{'reason':'outside_box'}
 nx=norm(q);offs=np.arange(-6,6.01,.5);base=q[:,None,:]+nx[:,None,:]*offs[None,:,None]
 # Neutralise protected RGB and exclude footprint; reject ambiguous crossing instead of bridging.
 g=np.asarray(blocked,bool);raw=np.asarray(rgb,np.float32).copy();raw[g]=0
 gray=cv2.GaussianBlur(cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY),(5,5),.72)
 valid=~(cv2.dilate(g.astype('uint8'),np.ones((7,7),'uint8'))>0)
 valid[:3]=False;valid[-3:]=False;valid[:,:3]=False;valid[:,-3:]=False
 def pull(a,offset):
  loc=base+nx[:,None,:]*offset;return cv2.remap(a,loc[:,:,0].astype('float32'),loc[:,:,1].astype('float32'),cv2.INTER_LINEAR)
 v=valid.astype('float32');center=(2*pull(gray,0)+pull(gray,.45)+pull(gray,-.45))*.25
 def solve(score,mask):
  # Continuity penalty in display-linear response units (data itself display sRGB); no solving far outside the corridor.
  local=score-.0009*np.abs(offs)[None,:]-.00016*(offs**2)[None,:]
  local=np.where(mask,local,-1e5);jump=np.abs(offs[:,None]-offs[None,:]);transition=.009*jump+.0025*jump**2;dp=local[0].copy();bk=[]
  for row in local[1:]:
   z=dp[:,None]-transition;ind=np.argmax(z,axis=0);dp=row+z[ind,np.arange(len(offs))];bk.append(ind)
  j=int(dp.argmax());path=[j]
  for b in bk[::-1]:j=int(b[j]);path.append(j)
  path=np.array(path[::-1]);a=np.arange(len(q));return path,float(np.mean(local[a,path])),float(np.median(score[a,path]))
 scores=[];a=np.arange(len(q))
 for sign in (1,-1):
  responses=[];masks=[]
  for rad in (2.25,3.8,5.8):
   l=sign*(pull(gray,-rad)-center);rr=sign*(pull(gray,rad)-center);ok=(pull(v,-rad)>.9999)&(pull(v,rad)>.9999)&(pull(v,0)>.9999)
   # Favour a local extremum over a one-sided edge, either consistently light or dark.
   rows=.85*np.minimum(l,rr)+.15*(l+rr)/2
   responses.append(np.where(ok,rows,-1));masks.append(ok)
  resp=np.max(responses,axis=0);ok=np.any(masks,axis=0);path,cost,med=solve(resp,ok);scores.append((cost,path,med,resp,ok,sign))
 cost,path,med,resp,ok,sgn=max(scores,key=lambda z:z[0]);support=float(np.mean(resp[a,path]>.009));pol_diff=abs(scores[0][0]-scores[1][0]);sep=np.abs(offs[None,:]-offs[path,None])>=3.0;alt,altcost,_=solve(resp,ok&sep)
 detail={'reason':'ok','sign':'dark' if sgn==1 else 'bright','median_ridge_strength':med,'support':support,'polarity_margin':float(pol_diff),'runner_margin':float(cost-altcost)}
 if confidence and (support<.62 or med<.014 or cost<.0075):return None,detail|{'reason':'weak_or_unsteady'}
 if confidence and (pol_diff<.0035 or cost-altcost<.003):return None,detail|{'reason':'ambiguous'}
 if not np.all(ok[a,path]):return None,detail|{'reason':'protected_search'}
 qq=q+nx*offs[path,None];s=stroke((h,w),qq,r)
 if not footprint_is_clear((h,w),s,g,box):return None,detail|{'reason':'unsafe_footprint'}
 return s,detail
