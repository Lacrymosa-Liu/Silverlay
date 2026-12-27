"""Standalone opt-in guided preview. No UI binding, recipe mutation, implicit fallback, or file writes."""
import cv2,numpy as np
from .hair_guided import guided
def review_candidate(rgb, guide_xy, radius_px, box_xyxy, guard, *, guard_status, alpha=None):
 def no(why):return {'status':why,'suggestion':None,'requires_user_review':True,'applied':False}
 if guard_status!='ok' or guard is None:return no('incomplete_face_protection')
 if not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3:return no('invalid_rgb')
 h,w=rgb.shape[:2]
 try:
  face=np.asarray(guard);q=np.asarray(guide_xy,dtype=float);r=float(radius_px);rawbox=np.asarray(box_xyxy,float)
  if (face.shape!=(h,w) or not (np.issubdtype(face.dtype,np.number) or face.dtype==bool) or not np.isfinite(face).all() or
      q.ndim!=2 or q.shape[1]!=2 or not 2<=len(q)<=256 or not np.isfinite(q).all() or
      not np.isfinite(r) or not 1<=r<=15 or not .0001<=r/w<=.02 or rawbox.shape!=(4,) or not np.isfinite(rawbox).all()):return no('invalid_geometry')
  if not np.equal(rawbox,np.rint(rawbox)).all():return no('noninteger_box')
  x,y,X,Y=map(int,rawbox)
  if not (0<=x<X<=w and 0<=y<Y<=h) or (X-x)*(Y-y)>1_000_000:return no('invalid_box')
  if np.any(q[:,0]<x) or np.any(q[:,0]>=X) or np.any(q[:,1]<y) or np.any(q[:,1]>=Y):return no('guide_outside_box')
  if alpha is not None and (not isinstance(alpha,np.ndarray) or alpha.shape!=(h,w)):return no('invalid_alpha')
  # Extra margins support finite filtering. Tiled geometry must also be precisely
  # representable as the product radius; choose at least radius/.02 local width.
  pad=int(max(15,np.ceil(r/.02/2)));u=max(0,x-pad);v=max(0,y-pad);U=min(w,X+pad);V=min(h,Y+pad)
  if U-u<np.ceil(r/.02) or not np.isfinite(rgb[v:V,u:U]).all():return no('invalid_local_data')
  block=(face[v:V,u:U]!=0).copy()
  if alpha is not None:
   a=alpha[v:V,u:U]
   if not np.isfinite(a).all():return no('invalid_alpha')
   block|=(a<.999999)
  s,meta=guided(rgb[v:V,u:U],q-[u,v],r,block,(x-u,y-v,X-u,Y-v))
  if s is None:return no(meta['reason'])|{'diagnostic':meta}
  pts=np.asarray(s['points'])*[U-u-1,V-v-1]+[u,v]
  out={'points':(pts/[w-1,h-1]).tolist(),'radius':r/w,'strength':1.0}
  # Recheck the actually serialized global capsule. Build its blocked ROI only,
  # rather than a full-resolution intermediate mask on a 20+ MP portrait.
  from .hair import _stroke_coverage
  (a0,b0,A,B),c,search=_stroke_coverage((h,w),np.asarray(out['points'],np.float32),out['radius'])
  if not (u<=a0<A<=U and v<=b0<B<=V):return no('footprint_outside_validation_tile')
  touched=cv2.dilate((c>0).astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*(int(np.ceil(search))+1)+1,)*2))>0
  by,bx=np.nonzero(touched)
  if not len(bx) or np.any(block[b0-v:B-v,a0-u:A-u]&touched) or bx.min()+a0<x or bx.max()+a0>=X or by.min()+b0<y or by.max()+b0>=Y:return no('unsafe_global_footprint')
  return {'status':'preview_only','suggestion':out,'requires_user_review':True,'applied':False,'diagnostic':meta}
 except (ValueError,TypeError,IndexError,OverflowError,cv2.error):return no('invalid_input')
