"""Local cleanup of single hairs crossing visible skin.

Match narrow ridges with similar flanks at multiple widths. Length, tangent,
anchor and skin checks reject spots, face creases, makeup and broad locks.
The source analysis has a bounded working set, independent of the output size.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import hair_view as view
from .portrait import _LEFT_BROW,_RIGHT_BROW,_LEFT_EYE,_RIGHT_EYE,_LIPS,_LOWER_NOSE,_OVAL


def _allowed(source,fr,face,others):
    stack=view.segmentation_map(source)
    hair=fr.sample(stack,1)
    skin=fr.sample(stack,3)
    body=fr.sample(stack,2)
    avoid=view.avoid(fr,source,face,others)
    xy=fr.local(face["landmarks"])
    size=fr.unit
    guard=np.zeros_like(avoid)
    oval=np.zeros_like(avoid)
    cv2.fillPoly(oval,[np.rint(xy[_OVAL]).astype(np.int32)],1)
    for ids,r in ((_LEFT_EYE,.056),(_RIGHT_EYE,.056),(_LEFT_BROW,.024),
                  (_RIGHT_BROW,.024),(_LIPS,.054),(_LOWER_NOSE,.053)):
        hull=cv2.convexHull(np.rint(xy[ids]).astype(np.int32))
        if cv2.contourArea(hull)<size**2*.0001:
            return None
        cv2.fillConvexPoly(guard,hull,255)
        cv2.polylines(guard,[hull],True,255,max(3,round(2*r*size)))
    guard |= avoid
    xx,yy=fr.grid()
    ax=np.abs(xx)
    # A detected face can be substantially rolled. The forehead bounds follow
    # the eye line. Protect eye sockets, nostrils and lower-face expression.
    top=((yy<-.066)|((ax<.091)&(yy<.012)))&(yy>-.73)&(ax<.46)
    cheek=(oval>0)&(yy>.075)&(yy<.56)&(ax>.145+np.maximum(0.,yy-.23)*.43)
    # Neck and uncovered shoulders only. Exclude fabric, stray collars and
    # accessories even when the body classifier is confident on both sides.
    neck=(oval==0)&(body>187)&(yy>.58)&(ax<1.02)
    ok=(((skin>145)&(cheek|top))|neck)&(hair<68)&(fr.sample(stack,5)<30)&(guard==0)
    ok&=(fr.sample(stack,4)<16)
    ok[:5]=False
    ok[-5:]=False
    ok[:,:5]=False
    ok[:,-5:]=False
    nearby=np.where(hair>113,0,1).astype(np.uint8)
    dist=cv2.distanceTransform(nearby,cv2.DIST_L2,3)/size
    return ok,xx,yy,dist


def _ridges(luma,ok,size,polarity=1):
    """Thin, locally symmetric line evidence, and the best physical width."""
    h,w=ok.shape
    best=np.zeros((h,w),np.float32)
    width=np.zeros((h,w),np.uint8)
    # Compare along the Hessian normal of each possible hair. Checking
    # opposite flanks rejects step edges even at a sharp lighting boundary.
    for sigma in (.58,1.05,1.8,2.85):
        if sigma>max(1.08,size*.00395):
            continue
        base=cv2.GaussianBlur(luma,(0,0),sigma)
        xx=cv2.Sobel(base,cv2.CV_32F,2,0,scale=.25*polarity)
        xy=cv2.Sobel(base,cv2.CV_32F,1,1,scale=.25*polarity)
        yy=cv2.Sobel(base,cv2.CV_32F,0,2,scale=.25*polarity)
        mag=cv2.magnitude(xx-yy,xy*2)
        trace=xx+yy
        response=(trace+mag)*.5*(sigma*sigma+.29)
        candidates=ok&(response>1.08)&(np.abs(trace-mag)<.53*(trace+mag))
        if not candidates.any():
            continue
        y,x=np.nonzero(candidates)
        diff=(xx[y,x]-yy[y,x])/np.maximum(.0001,mag[y,x])
        dx=np.sqrt(np.clip(.5+.5*diff,0.,1.))
        dy=np.copysign(np.sqrt(np.clip(.5-.5*diff,0.,1.)),xy[y,x])
        step=max(2.45,sigma*3.45)
        sx,sy=np.rint(dx*step).astype(np.int32),np.rint(dy*step).astype(np.int32)
        ax,ay=np.clip(x+sx,0,w-1),np.clip(y+sy,0,h-1)
        bx,by=np.clip(x-sx,0,w-1),np.clip(y-sy,0,h-1)
        a,b,m=base[ay,ax],base[by,bx],base[y,x]
        lo=np.minimum((a-m)*polarity,(b-m)*polarity)
        spread=np.abs(a-b)
        score=lo-.21*spread
        candidates=(lo>2.75)&(score>2.3)&(spread<lo*1.23+4.)&(score>best[y,x])
        candidates&=(ok[ay,ax]&ok[by,bx])
        # Reject a thick lock. Its centre remains too close to the flanks of
        # a wider filter or has an asymmetric slope at the narrower scale.
        nx,ny=np.rint(dx).astype(np.int32),np.rint(dy).astype(np.int32)
        candidates&=((2*m-base[y-ny,x-nx]-base[y+ny,x+nx])*polarity<=0.)
        y,x=y[candidates],x[candidates]
        best[y,x]=score[candidates]
        width[y,x]=round(sigma*1.5+.55)
    return _follow(luma*polarity,ok,best,width,size)


def _follow(luma,ok,best,width,size):
    # Compare integrated responses along each plausible local tangent to
    # suppress pore-scale noise, without assuming a straight end-to-end hair.
    h,w=ok.shape
    y,x=np.nonzero(best>0)
    if not len(y):
        return best,width
    # A small bank of sparse, bilinearly sampled lines. End-to-end lengths
    # are limited so the kernel fits into the direct convolution path.
    gain=np.zeros(len(y),np.float32)
    base=cv2.GaussianBlur(luma,(3,3),.54)
    step=np.minimum(width[y,x]+1,6).astype(np.int32)
    step=np.maximum(step,3)
    for theta in np.arange(12)*np.pi/12.:
        c,s=float(np.cos(theta)),float(np.sin(theta))
        k=np.zeros((11,11),np.float32)
        for t in range(-5,6):
            tx,ty=5+t*c,5+t*s
            u,v=int(tx+1.e-6),int(ty+1.e-6)
            fx,fy=tx-u,ty-v
            k[v,u]+=(1.-fx)*(1.-fy)
            if v<10:
                k[v+1,u]+=(1.-fx)*fy
            if u<10:
                k[v,u+1]+=fx*(1.-fy)
            if u<10 and v<10:
                k[v+1,u+1]+=fx*fy
        avg=cv2.filter2D(base,-1,k/11.)
        dx,dy=np.rint(step*s).astype(np.int32),np.rint(step*c).astype(np.int32)
        a=avg[np.clip(y-dy,0,h-1),np.clip(x+dx,0,w-1)]
        b=avg[np.clip(y+dy,0,h-1),np.clip(x-dx,0,w-1)]
        m=avg[y,x]
        support=np.minimum(a,b)-m-.16*np.abs(a-b)
        # One neighbouring pixel can straddle the hair on a diagonal.
        # Suppress large homogeneous valleys and false parallel responses.
        i,j=round(s*1.75),round(c*1.75)
        near=.5*(avg[y-j,x+i]+avg[y+j,x-i])-m
        score=np.minimum(support,near*2.2)
        better=score>gain
        gain[better]=score[better]
    filtered=np.zeros(ok.shape,np.float32)
    valid=(gain>4.05)&(best[y,x]>2.7)
    filtered[y[valid],x[valid]]=gain[valid]
    return filtered,width


def _isolated(luma,x,y,along,span,radius,yy,size):
    """Compare the full visible run with surrounding skin, including both tips."""
    order=np.argsort(along)
    u=along[order]
    length=max(5.,min(size*.017,span*.18))
    backward=np.searchsorted(u,along-length,side="left")
    forward=np.searchsorted(u,along+length,side="right")-1
    a,b=order[backward],order[forward]
    tx,ty=x[b]-x[a],y[b]-y[a]
    step=np.maximum(np.hypot(tx,ty),1.)
    nx,ny=ty/step,-tx/step
    def sample(offset):
        yy0=np.clip(np.rint(y+offset*ny).astype(int),0,luma.shape[0]-1)
        xx0=np.clip(np.rint(x+offset*nx).astype(int),0,luma.shape[1]-1)
        return luma[yy0,xx0]
    r=max(2.3,radius*1.4)
    base=sample(0)
    left,right=sample(-r),sample(r)
    far,near=sample(-2.5*r),sample(2.5*r)
    excess=np.minimum(left,right)-base
    cross=np.maximum(abs(far-left),abs(near-right))
    level=np.maximum(33.,(left+right)*.5)
    change=np.maximum(abs(left-right),.63*cross)
    rel=excess/level
    skin=change<.11*level+6.
    v=np.mean(skin)
    w=np.percentile(rel,[25,50,85])
    edge=np.mean((change/level)>.30)
    coverage=np.mean((excess>2.)&skin)
    quiet=np.mean((np.minimum(left,right)>.48*level)&(cross<.18*level+6))
    high=yy[y,x].mean()<-.09
    if high:
        return (v>.86 and edge<.052 and coverage>.61 and quiet>.90
                and w[2]<.39 and w[1]<.24 and radius<=2.5)
    if yy[y,x].mean()>.57 and (v<.94 or quiet<.975):
        return False
    return (v>.8 and edge<.06 and coverage>.7 and quiet>.85 and w[1]<.21
            and (w[2]<.40 or (span>size*.138 and w[2]<.61)) and radius<=2.)


def _follow_tips(x,y,along,length,radius,ok,smoothed,size):
    """Extend only a confident run, with subpixel tangent prediction.

    Sample a fan of nearby positions on either side. The new tip has to be
    darker than both flanks on clean skin, with limited bend and curvature.
    """
    v=int(max(5,min(16,length*.23,size*.019)))
    extent=min(round(size*.098),int(length*.55),86)
    r=max(2.8,min(4.65,1.8*radius))
    if extent<6:
        return []
    h,w=smoothed.shape
    pieces=[]
    for sign in (1,-1):
        u=sign*along
        end=u.max()
        edge=(u>end-2.2)
        inner=(u>end-v-3)&(u<end-v+1.5)
        if not inner.any():
            continue
        origin=np.float32([x[edge].mean(),y[edge].mean()])
        tangent=origin-np.float32([x[inner].mean(),y[inner].mean()])
        tangent/=max(1.,np.linalg.norm(tangent))
        if abs(tangent).sum()<.85:
            continue
        p=origin.copy()
        arc=0.
        chain=[]
        for offset in range(0,extent,4):
            normal=np.float32([tangent[1],-tangent[0]])
            step=np.float32([1.,2.,3.,4.])
            lateral=np.float32([-1.5,-.75,0.,.75,1.5])
            path=p+step[:,None]*tangent
            test=lateral[:,None,None]*(step/4.)+np.float32([0.,-r,r])[None,:,None]
            checks=path[None,None,:,:]+test[...,None]*normal
            a,b=np.rint(checks).astype(int).transpose(3,0,1,2)
            if a.min()<0 or b.min()<0 or a.max()>=w or b.max()>=h:
                break
            samples=smoothed[b,a]
            valid=ok[b,a].all((1,2))
            left,right=samples[:,1],samples[:,2]
            mid=samples[:,0]
            dark=np.minimum(left,right)-mid
            variation=np.abs(left-right)
            support=(dark-.17*variation).mean(1)-np.abs(lateral)*1.1
            support[(dark>1.75).sum(1)<2]=-1.
            support[(variation>18.+.08*mid).sum(1)>1]=-1.
            support[~valid]=-1.
            ix=int(np.argmax(support))
            if support[ix]<2.65 or (mid[ix].mean()<.6*min(left[ix].mean(),right[ix].mean())):
                break
            change=float(lateral[ix])*.11
            arc=arc*.8+change
            if abs(arc)>.34:
                break
            p=checks[ix,0,-1]
            tangent+=change*normal
            tangent/=max(.8,np.linalg.norm(tangent))
            chain.extend(zip(a[ix,0].tolist(),b[ix,0].tolist()))
        if chain:
            pieces.append(np.array(chain,dtype=np.int32).T)
    return pieces


def _traces(response,width,ok,xx,yy,dist,size,luma):
    value=np.zeros(ok.shape,np.uint8)
    transparency=np.zeros_like(value)
    smoothed=cv2.GaussianBlur(luma,(5,5),.77)
    fine_detail=cv2.absdiff(cv2.GaussianBlur(luma,(0,0),1.15),luma)
    r=max(3,round(.012*size))
    noise=cv2.boxFilter(fine_detail,-1,(2*r+1,)*2)
    local=cv2.boxFilter(luma,-1,(2*r+1,)*2)
    # Dark locks, earrings and dense fabric are bad candidates for borrowing
    # skin texture. Check luma relative to the local area, never complexion.
    coarse=cv2.boxFilter(luma,-1,(6*r+1,)*2)
    # Join only very small gaps. Long wires crossing the jaw or the glasses
    # region cannot grow back through a protected region.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    hits=(response>0).astype(np.uint8)
    links=cv2.dilate(hits,kernel,iterations=1)
    links[~ok]=0
    count,label,stats,centres=cv2.connectedComponentsWithStats(links,8)
    minimum=max(16.,size*.065)
    keep=0
    seeds=np.zeros_like(value)
    for idx in np.flatnonzero((stats[:,cv2.CC_STAT_AREA]>=minimum*2.4)&
                              (np.maximum(stats[:,2],stats[:,3])>=minimum*.74)):
        if idx==0:
            continue
        x0,y0,w,h,_=stats[idx]
        sl=np.s_[y0:y0+h,x0:x0+w]
        y,x=np.nonzero((label[sl]==idx)&(hits[sl]>0))
        if len(y)<minimum*.62:
            continue
        y,x=y+y0,x+x0
        px,py=xx[y,x],yy[y,x]
        centre_x,centre_y=px.mean(),py.mean()
        # A single coherent direction should dominate a loose tip.
        pts=np.stack([px-centre_x,py-centre_y],axis=1)*size
        val,vec=np.linalg.eigh(pts.T@pts/len(pts))
        along=pts@vec[:,1]
        length=float(np.ptp(along))+1.
        if length<minimum or val[0]>.057*val[1] or len(x)>length*3.9:
            continue
        vertical=abs(float(vec[1,1]))
        nearest=dist[y,x].min()
        brow=centre_y<-.09
        shoulder=centre_y>.57
        if brow:
            if (vertical<.52 or (nearest>.19 and length<size*.116)
                    or (nearest<.024 and length<size*.098)):
                continue
            if vertical<.74 and abs(centre_x)>.32 and length<size*.10:
                continue
        elif shoulder:
            if nearest>.075 or length<.119*size or vertical<.61:
                continue
        else:
            if nearest>.16 or length<size*.081 or (nearest<.035 and length<size*.105):
                continue
            if abs(centre_x)<.32 and vertical>.74 and nearest>.058:
                continue
            if centre_y<.156 or abs(centre_x)>.438 or (centre_y<.255 and vertical<.58):
                continue
        median=float(np.median(response[y,x]))
        radius=float(np.median(width[y,x]))
        if median<3.35 or (radius>=4 and length<size*.078):
            continue
        if (not brow and radius>4.) or (radius>=4. and length/radius<16.):
            continue
        # Require evidence across the extent, not a few dark clumps.
        positions=np.unique(np.rint(along).astype(int))
        if len(positions)<.47*length or np.diff(positions).max(initial=0)>6:
            continue
        if not _isolated(luma,x,y,along,length,radius,yy,size):
            continue
        # A repetitive mesh (a veil) has similar responses in many
        # directions, even when one rope measures as a straight line.
        busy=noise[y,x]
        if np.median(busy)>6.8 or np.mean(busy>10.)>.16:
            continue
        if np.mean(local[y,x]<coarse[y,x]*.74)>.12:
            continue
        if not brow and not shoulder and (abs(centre_x)>.395 and vertical>.85):
            continue
        extra=[]
        if length>size*.108 and not shoulder and nearest<.19:
            extra=_follow_tips(x,y,along,length,radius,ok,smoothed,size)
        fade=min(length*.22,max(5.,size*.028))
        t=view.smooth((np.minimum(along.max()-along,along-along.min())+1.5)/fade)
        # At bundle contacts taper back into the photographed hair instead
        # of clipping a dark lock at a hard semantic mask boundary.
        t*=view.smooth((local[y,x]/np.maximum(coarse[y,x],20.)-.68)/.22)
        t*=view.smooth((13.-busy)/6.5)
        # If there are many competing directions, only soften the run.
        power=np.clip(.5+(length/size-.07)*5.9,.42,1.)
        for tx,ty in extra:
            dist0=np.hypot(x-tx[0],y-ty[0])
            distance=len(tx)+1.-np.arange(len(tx),dtype=np.float32)
            value0=view.smooth((len(tx)+dist0)/fade)
            t=np.where(dist0<fade*1.45,np.maximum(t,value0),t)
            ink=np.rint(255*power*view.smooth(distance/fade)).astype(np.uint8)
            transparency[ty,tx]=np.maximum(transparency[ty,tx],ink)
            seeds[ty,tx]=round(radius)+1
        t*=power
        transparency[y,x]=np.maximum(1,np.rint(255*t)).astype(np.uint8)
        seeds[y,x]=np.clip(width[y,x]+1,2,min(4,round(radius)+2))
        keep+=1
    for radius in range(1,int(seeds.max())+1):
        active=seeds==radius
        if active.any():
            k=radius*2+1
            blob=cv2.dilate(active*transparency,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
            np.maximum(value,blob,out=value)
    value=cv2.morphologyEx(value,cv2.MORPH_CLOSE,kernel)
    value[~ok]=0
    value=cv2.GaussianBlur(value,(3,3),.55)
    value[~ok]=0
    return value,(keep if value.max()>15 else 0)


@view.memo()
def _measure(source,face,others):
    fr=view.frame(source,face,extent=(-.88,-.76,.88,1.22),limit=1540,minwidth=135)
    if not fr:
        return None
    masks=_allowed(source,fr,face,others)
    if masks is None:
        return None
    ok,xx,yy,dist=masks
    if not np.any(ok) or dist.min()>.04:
        return None
    rgb=fr.photo(source)
    luma=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)*255.
    response,width=_ridges(luma,ok,fr.unit)
    mask,keep=_traces(response,width,ok,xx,yy,dist,fr.unit,luma)
    if not keep:
        return None
    mask.flags.writeable=False
    return fr,mask,keep


def inspect(doc,face,others=()):
    plan=_measure(doc,face,others)
    if not plan:
        return {"status":"skip","message":"未找到能安全分离的皮肤碎发"}
    return {"status":"ok","message":"已找到跨过皮肤的细丝","traces":plan[2]}


def _repair(tile,seed,scale):
    """Estimate exposed skin from clean flanks and carry nearby pore detail.

    Mask-normalised low frequencies avoid spreading a dark strand from a tip
    to a clean cheek. Sample high frequencies at a short, coherent offset.
    This keeps real texture in sharp images without inventing random grain.
    """
    h,w=seed.shape
    scale=max(.7,scale)
    r=max(1,round(.92*scale))
    valid=(1.-cv2.dilate(seed,np.ones((2*r+1,)*2,np.uint8))).astype(np.float32)
    sigma=max(2.25,scale*3.25)
    def blur(a,s):
        if s<7.:
            return cv2.GaussianBlur(a,(0,0),s)
        # Approximate a wide Gaussian by three local box convolutions.
        n=2*round(s)+1
        for i in range(3):
            a=cv2.boxFilter(a,-1,(n,n))
        return a
    mass=blur(valid,sigma)
    est=blur(tile*valid[...,None],sigma)/np.maximum(mass[...,None],.02)
    low=mass<.16
    if np.any(low & (seed>0)):
        wider=blur(valid,sigma*2.45)
        alt=blur(tile*valid[...,None],sigma*2.45)/np.maximum(wider[...,None],.02)
        t=view.smooth((.16-mass)/.11)[...,None]
        est+=(alt-est)*t
        # Dense bundles without clean context retain their own pixels.
        est[wider<.22]=tile[wider<.22]
    # Prefer continuous offsets on one side over per-pixel nearest matches.
    # Only a thin set of positions is sampled, even in a 50MP photograph.
    y,x=np.nonzero(seed)
    level=est[y,x]
    reference=blur(tile,min(sigma*.5,max(1.,1.15*scale)))
    texture=np.zeros_like(level)
    k=max(5,round(sigma*2.6))
    cost=np.full(len(y),.087,np.float32)
    for order,(i,j) in enumerate(((k,0),(-k,0),(0,k),(0,-k),(k,k),(-k,-k),(k,-k),(-k,k))):
        a,b=np.clip(y+i,0,h-1),np.clip(x+j,0,w-1)
        gap=np.max(np.abs(reference[a,b]-level),axis=1)+order*.004
        high=tile[a,b]-reference[a,b]
        pick=(gap<cost)&(mass[a,b]>.77)&(np.max(np.abs(high),axis=1)<.078)
        cost[pick]=gap[pick]
        texture[pick]=high[pick]
    # Do not pull broad eye or hair shadows into the repair.
    delta=(level-tile[y,x])@np.float32([.26,.62,.12])
    strength=view.smooth((delta+.008)/.024)
    strength*=view.smooth((np.maximum(.33,level[:,1]*.935)-delta)/.11)
    target=np.clip(level+.88*texture,0.,1.)
    patch=tile.copy()
    patch[y,x]+=(target-tile[y,x])*strength[:,None]
    return patch


def apply(doc,rgb,face,strength,others=(),checkpoint=lambda:None):
    if not 0.<=strength<=100. or isinstance(strength,bool):
        raise ValueError("人物区域去碎发需在 0 到 100 之间")
    if not strength or not face:
        return rgb
    checkpoint()
    plan=_measure(doc,face,others)
    checkpoint()
    if not plan:
        return rgb
    fr,mask,count=plan
    h,w=rgb.shape[:2]
    scale=w/fr.w*(fr.bounds[2]-fr.bounds[0])/fr.width
    result=None
    # Work only inside small boxes around the actual hairs. A large lower
    # density photograph should not require full-frame masks and three solvers.
    margin=max(7,int(np.ceil(8./max(scale,.08))))
    boxes=cv2.dilate(mask,np.ones((margin,margin),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(boxes)
    for i in range(1,n):
        checkpoint()
        x,y,r,s,_=stats[i]
        rect=(max(0,x-margin),max(0,y-margin),min(fr.width,x+r+margin),min(fr.height,y+s+margin))
        a,b,c,d=map(int,rect)
        target=fr.slices(rgb.shape,rect)
        tile=rgb[target]
        local=mask[b:d,a:c]*(labels[b:d,a:c]==i)
        mode=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR
        coverage=cv2.resize(local.astype(np.float32)/255.,(tile.shape[1],tile.shape[0]),interpolation=mode)
        seed=(coverage>.054).astype(np.uint8)
        if doc.alpha is not None:
            opaque=doc.alpha[target]>.99999
            if np.any((cv2.dilate(seed,np.ones((11,11),np.uint8))>0)&~opaque):
                continue
        if min(seed.shape)<7 or not seed.any() or seed.mean()>.6:
            continue
        # Recheck coverage at output size. A clamped source mask must not
        # grow into transparent pixels during a preview downsample.
        patched=_repair(tile,seed,scale)
        if result is None:
            result=rgb.copy()
        weight=coverage[...,None]*(strength*.01)
        result[target]+=(patched-tile)*weight
    return rgb if result is None else result
