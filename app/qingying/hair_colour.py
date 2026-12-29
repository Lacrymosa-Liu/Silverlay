"""Photographic hair colour, directional sheen and fibre grooming.

Estimate ownership, hair endpoints and approximate material on the untouched
source. Apply independent, band-limited edits to the user's current pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from . import hair_specs as spec,hair_view as view
from .portrait import _LEFT_BROW,_RIGHT_BROW,_LEFT_EYE,_RIGHT_EYE,_LIPS,_LOWER_NOSE,_OVAL


@dataclass(frozen=True)
class Support:
    frame:view.Frame
    rect:tuple
    matte:np.ndarray
    progress:np.ndarray
    centre:np.ndarray
    ends:np.ndarray|None
    amount:int


def _guide(image,prior,size):
    """Resolve hair/skin transitions against material on each side.

    In an uncertain band the local, reliable foreground and background are
    two colour endpoints. Only trust this estimate for distinct materials.
    The prior still controls similar-colour fabric and dark backdrops.
    """
    radius=max(5,round(.065*size))
    def local(a):
        return cv2.boxFilter(a,-1,(radius*2+1,)*2)
    def ends(weight):
        mass=local(weight)
        mat=local(image*weight[...,None])/np.maximum(mass[...,None],.005)
        return mat,view.smooth((mass-.035)/.17)
    fg,wf=ends(view.smooth((prior-.65)/.26))
    bg,wb=ends(view.smooth((.33-prior)/.245))
    line=fg-bg
    gap=(line*line).sum(2)
    fitted=np.clip(((image-bg)*line).sum(2)/np.maximum(.0001,gap),0.,1.)
    trust=wf*wb*view.smooth((gap-.006)/.058)
    trust*=view.smooth((prior-.014)/.17)*view.smooth((.991-prior)/.154)
    ref=prior+.89*trust*(fitted-prior)
    radius=max(2,round(.018*size))
    if hasattr(cv2,"ximgproc"):
        alpha=cv2.ximgproc.guidedFilter(image,ref,radius,.00062)
    else:
        y=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        mid=local(y)
        p=local(ref)
        a=(local(ref*y)-mid*p)/(local(y*y)-mid*mid+.00062)
        alpha=local(a)*y+local(p-a*mid)
    return view.smooth((alpha*.67+ref*.33-.085)/.84)


def _combined(fr,source,image):
    data=view.segmentation_map(source)
    hair=fr.sample(data,1).astype(np.float32)/255.
    skin=fr.sample(data,3).astype(np.float32)/255.
    fabric=fr.sample(data,4).astype(np.float32)/255.
    ornament=fr.sample(data,5).astype(np.float32)/255.
    if fr.span<max(source.width,source.height)*.205:
        # The full-frame segmentation on a group often has just a handful
        # of samples across a head. Re-segment an exact sitter-centred crop.
        from .body_skin import _segment
        ch,cw=image.shape[:2]
        scale=min(1.,672/max(ch,cw))
        small=cv2.resize(image,(round(cw*scale),round(ch*scale)),interpolation=cv2.INTER_AREA)
        conf=_segment(np.uint8(np.rint(small*255)))
        local=cv2.resize(conf[...,1:6],(cw,ch))
        mix=np.clip((.205-fr.span/max(source.width,source.height))*5.8+.24,.24,.83)
        hair+=(local[...,0]-hair)*mix
        skin+=(local[...,2]-skin)*mix
        fabric+=(local[...,3]-fabric)*mix
        ornament+=(local[...,4]-ornament)*mix
    return hair,skin,fabric,ornament


def _ownership(fr,source,face,others,image):
    unit=fr.unit
    xx,yy=fr.grid()
    from . import hair_matte
    maps=hair_matte.fuse(image,fr,_combined(fr,source,image),xx,yy)
    prob,skin,fabric,ornament=hair_matte.highlight_view(source,face,fr,image,maps,xx,yy)
    hard=view.avoid(fr,source,face,others,hands=False)
    from .hand_masks import probability
    hand=fr.sample(probability(source))
    hard[hand>.75]=255
    pts=fr.local(face["landmarks"])
    oval=np.zeros_like(hard)
    cv2.fillPoly(oval,[np.rint(pts[_OVAL]).astype(np.int32)],1)
    # A rigid eye/brow guard punches a visible hole when hair crosses
    # in front. Preserve actual features and soften lower-confidence edges.
    core=np.zeros_like(hard)
    for ids in (_LEFT_EYE,_RIGHT_EYE,_LEFT_BROW,_RIGHT_BROW,_LIPS,_LOWER_NOSE):
        hull=cv2.convexHull(np.rint(pts[ids]).astype(np.int32))
        cv2.fillConvexPoly(core,hull,255)
    blocked=(hard!=0)|(skin>.92)|(ornament>.71)|(fabric>.91)
    guard=cv2.distanceTransform(255-core,cv2.DIST_L2,3)/unit
    face_safe=1.-(1.-view.smooth((guard-.003)/.048))*view.smooth((.95-prob)/.33)
    skin_safe=1.-view.smooth((skin-.55)/.34)
    skin_safe*=(1.-(oval>0)*.75*view.smooth((skin-.37)/.38))
    confident=np.uint8((prob>.33)&~blocked)
    radius=max(2,round(unit*.044))
    # Include separate wisps only when connected to a plausible upper head.
    closed=cv2.morphologyEx(confident,cv2.MORPH_CLOSE,np.ones((2*radius+1,)*2,np.uint8))
    closed[hard!=0]=0
    n,labels,stats,_=cv2.connectedComponentsWithStats(closed)
    upper=(np.abs(xx)<.82)&(yy<.14)&(yy>-.925)&(prob>.57)&~blocked
    counts=np.bincount(labels[upper],minlength=n)
    selected=(counts>max(9.,.002*unit*unit))&(stats[:,cv2.CC_STAT_AREA]>.006*unit*unit)
    selected[0]=False
    if not selected.any():
        return
    # A hand or hair band can interrupt one strand mass. A disconnected
    # section below a selected head still belongs to this sitter if it is
    # plausible hair and within the same horizontal range. Keep group
    # guard bands and never allow an unrelated second head.
    for idx in np.flatnonzero((counts<=max(9.,.002*unit*unit))&
                               (stats[:,cv2.CC_STAT_AREA]>.012*unit*unit)):
        if idx==0:
            continue
        x,y,w,h,_=stats[idx]
        sl=np.s_[y:y+h,x:x+w]
        good=(labels[sl]==idx)&(prob[sl]>.64)
        if not np.any(good):
            continue
        nx,ny=xx[sl][good],yy[sl][good]
        if np.median(ny)>.05 and np.median(ny)<3.66 and np.median(abs(nx))<1.33 and ny.min()<1.53:
            selected[idx]=True
    connected=selected[labels].astype(np.uint8)
    rim=cv2.distanceTransform(1-connected,cv2.DIST_L2,3)
    near=view.smooth(1.-rim/max(5.,unit*.09))
    conf=near*prob
    conf[blocked]=0.
    mask=_guide(image,conf,unit)
    mask*=hair_matte.forehead(image,pts,oval,prob,skin,unit)
    mask*=face_safe*skin_safe*view.smooth((.60-ornament)/.43)*view.smooth((.76-fabric)/.48)
    mask*=view.smooth((.72-hand)/.68)*near
    mask*=view.smooth((3.16-np.abs(xx))/.35)*view.smooth((5.71-yy)/.42)
    mask[blocked]=0.
    mask[mask<.003]=0.
    return mask,xx,yy


def _estimate(image,best,progress):
    """Use the central 80% of samples to avoid reflections and dark rims."""
    raw=image[best]
    if len(raw)<16:
        return
    stride=max(1,len(raw)//45000)
    lab=cv2.cvtColor(raw[::stride].reshape(-1,1,3),cv2.COLOR_RGB2Lab)[:,0]
    coord=progress[best][::stride]
    low,high=np.percentile(coord,(5,95))
    position=np.clip((progress-low)/max(.01,high-low),0.,1.)
    median=np.median(lab,axis=0)
    ends=None
    if high-low>.41 and len(lab)>80:
        root,tip=np.percentile(coord,[22,78])
        trim,shine=np.percentile(lab[:,0],[6,94])
        usable=(lab[:,0]>=trim)&(lab[:,0]<=shine)
        first=lab[usable&(coord<=root)]
        last=lab[usable&(coord>=tip)]
        if min(len(first),len(last))>=18:
            a,b=np.median(first,axis=0),np.median(last,axis=0)
            ends=np.clip(a-b,[-27,-20,-25],[27,20,25]).astype(np.float32)
            # Do not flatten a pure side light into a dye transition.
            tint=np.linalg.norm(ends[1:])
            ends[0]*=.30+.48*min(1.,tint/8.)
    return median,ends,position


@view.memo(capacity=8)
def _support(source,face,others):
    fr=view.frame(source,face,extent=(-3.2,-1.67,3.2,5.8),limit=1330,minwidth=56)
    if not fr:
        return
    image=fr.photo(source)
    result=_ownership(fr,source,face,others,image)
    if not result:
        return
    mask,xx,yy=result
    usable=mask>.65
    if usable.sum()<max(75,.017*fr.unit**2):
        return
    progress=np.hypot(.57*xx,yy+.52)
    data=_estimate(image,usable,progress)
    if data is None:
        return
    med,ends,t=data
    alpha=np.uint8(np.rint(mask*255))
    x,y,w,h=map(int,cv2.boundingRect(alpha))
    buf=8
    rect=(max(0,x-buf),max(0,y-buf),min(fr.width,x+w+buf),min(fr.height,y+h+buf))
    sl=np.s_[rect[1]:rect[3],rect[0]:rect[2]]
    a=alpha[sl].copy()
    prog=np.uint8(np.rint(t[sl]*255))
    a.flags.writeable=prog.flags.writeable=False
    return Support(fr,rect,a,prog,med,ends,int(usable.sum()))


def inspect(doc,face,others=()):
    d=_support(doc,face,others)
    if d is None:
        return {"status":"skip","message":"未定位到足够清晰的发区"}
    keys=list(spec.FINISH)
    reasons={}
    if d.ends is None:
        keys.remove("hair_root_balance")
        reasons["hair_root_balance"]="发根或发尾可见范围不足"
    return {"status":"ok","message":"已定位当前人物的头发","available":keys,"reasons":reasons}


def _recolour(lab,progress,d,values):
    """Maintain a strictly increasing tonal scale, including very dark hair."""
    amount=values.get("hair_root_balance",0.)*.01
    if amount and d.ends is not None:
        follow=progress if amount>0 else 1.-progress
        lab+=d.ends*(amount*view.smooth(follow))[...,None]
        np.clip(lab[...,0],0.,100.,out=lab[...,0])
    key=values.get("hair_dye","none")
    mix=values.get("hair_dye_amount",0.)*.01
    if not mix or key=="none":
        return
    _,_,a,b,target=spec.SWATCHES[key]
    centre,ca,cb=d.centre
    mid=float(np.clip(centre,9.,75.))
    change=float(np.clip(target-mid,-33.,15.5))
    aim=np.clip(mid+.86*change,8.,80.)
    power=float(np.clip(np.log(aim/100.)/np.log(mid/100.),.52,1.98))
    l=lab[...,0]
    mapped=np.power(np.maximum(l*.01,0.),power)*100.
    # Keep the original rolloff around dense dark roots and textured tips.
    mapped=mapped*.84+l*.16
    l+=(mapped-l)*mix
    # Blacks retain depth, bright specular reflections remain nearly white.
    dye=(.08+.89*view.smooth((mapped-1.)/29.))*(1.-.92*view.smooth((mapped-53.)/42.))
    for plane,goal,origin in ((lab[...,1],a,ca),(lab[...,2],b,cb)):
        target_ab=goal*dye+np.clip(plane-origin,-18.,18.)*.33
        plane+=(target_ab-plane)*mix


def _luma_guide(y,unit):
    g=cv2.GaussianBlur(y,(0,0),max(.56,.51*unit))
    x=cv2.Sobel(g,-1,1,0)
    z=cv2.Sobel(g,-1,0,1)
    r=max(2,int(np.ceil(4.15*unit)))
    def avg(a):
        return cv2.boxFilter(a,-1,(2*r+1,)*2)
    a=avg(x*x-z*z)
    b=avg(2*x*z)
    delta=cv2.magnitude(a,b)
    coherence=delta/(avg(x*x+z*z)+.045)
    phi=cv2.phase(a,b)*.5
    return -np.sin(phi),np.cos(phi),coherence


def _cross_flow(y,mask,scale,tx,ty,local):
    """Recover a strand crossing a coherent bundle, not the bundle itself.

    A bright flyaway can dominate the fine-scale structure tensor and turn
    the estimated tangent across the surrounding hair. A robust wider
    tensor reduces the influence of this outlier, then independent donors
    in both directions must agree before a local repair is permitted.
    """
    g=cv2.GaussianBlur(y,(0,0),max(.60,.85*scale))
    gx=cv2.Sobel(g,-1,1,0)
    gy=cv2.Sobel(g,-1,0,1)
    e=gx*gx+gy*gy
    radius=max(5,int(np.ceil(15.5*scale)))
    def avg(a):
        return cv2.boxFilter(a,-1,(radius*2+1,)*2)
    weight=mask*mask
    # Winsorise high-energy pixels so one transverse filament cannot
    # outvote a wide area of real, lower-contrast, parallel hair.
    cap=avg(e*weight)/np.maximum(avg(weight),.05)
    robust=weight*np.minimum(1.,(cap*.72+3.)/np.maximum(e,.01))
    a=avg((gx*gx-gy*gy)*robust)
    b=avg(2.*gx*gy*robust)
    coherence=cv2.magnitude(a,b)/np.maximum(avg(e*robust),.12)
    theta=cv2.phase(a,b)*.5
    u,v=-np.sin(theta),np.cos(theta)
    turn=1.-np.abs(u*tx+v*ty)
    direction=view.smooth((coherence-.22)/.44)
    direction*=np.maximum(view.smooth((turn-.045)/.36)*view.smooth((local-.02)/.24),
                          .36*view.smooth((.39-local)/.30))
    # Uncertain fine-scale direction can also be caused by intersecting
    # fibres; it is weaker evidence than a distinct perpendicular strand.
    direction*=view.smooth((avg(weight)-.77)/.20)
    if np.max(direction)<.001:
        return np.zeros_like(y),np.zeros_like(y)
    h,w=y.shape
    xx=np.arange(w,dtype=np.float32)
    yy=np.arange(h,dtype=np.float32)[:,None]
    data=np.dstack((y*mask,mask))
    def sample(sign,r):
        return cv2.remap(data,xx+u*(sign*r*scale),yy+v*(sign*r*scale),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    def donor(sign):
        probes=[sample(sign,r) for r in (2.7,4.8,7.2)]
        mass=np.minimum.reduce([p[...,1] for p in probes])
        values=[p[...,0]/np.maximum(p[...,1],.12) for p in probes]
        # Median of three without allocating and partitioning a tile stack.
        a, b, c = values
        low, high = np.minimum(a, b), np.maximum(a, b)
        median = np.clip(c, low, high)
        spread = np.maximum(high, c) - np.minimum(low, c)
        return median-y,mass,spread
    l,ml,sl=donor(-1)
    r,mr,sr=donor(1)
    both=view.smooth((np.minimum(abs(l),abs(r))-1.0)/4.3)*(l*r>0.)
    both*=view.smooth((np.minimum(ml,mr)-.70)/.27)
    both*=direction/(1.+np.square((l-r)/6.0)+np.square((sl+sr)/13.))
    target=(l+r)*.5
    return np.clip(target,-22.,22.),np.clip(both,0.,1.)


def _lustre_delta(lab,mask,scale,strength,previous_delta):
    """Enhance coherent existing light ribbons, keeping saturated highlights in gamut."""
    y=lab[...,0]
    # A low-frequency luminous ridge consistent over multiple neighbouring
    # fibres signals existing specular reflection; isolated high frequency
    # peaks are not allowed to create new scattered highlights.
    def smooth(y,m,s):
        sigma=max(.65,s); r=max(2,min(round(39*scale),int(np.ceil(3*sigma))))
        ks=(2*r+1,)*2
        p=cv2.GaussianBlur(m,ks,sigma)
        return cv2.GaussianBlur(y*m,ks,sigma)/np.maximum(p,.035),p
    fine,mf=smooth(y,mask,2.1*scale)
    ribbon,ms=smooth(y,mask,7.5*scale)
    ambient,ma=smooth(y,mask,23.*scale)
    ridge=np.maximum(0.,ribbon-ambient)
    detail=np.maximum(0.,fine-ribbon)
    # Amplify an existing broad light band, retaining tonal rank and root
    # depth. Require hair support at the scale of the light band.
    gate=view.smooth((ridge-1.1)/6.8)*view.smooth((ms-.38)/.49)
    gate*=view.smooth((mf-.55)/.40)*view.smooth((y-6.)/16.)
    gain=(8.5+np.minimum(7.,ridge*.75))*gate
    gain+=2.0*gate*view.smooth((detail-.4)/4.0)
    gain*=view.smooth((96.-y)/27.)
    # Preserve headroom in saturated colours (warm light and coloured hair).
    base=np.clip(y+previous_delta,0.,100.)
    adjusted=lab.copy()
    adjusted[...,0]=base
    rgb=cv2.cvtColor(adjusted,cv2.COLOR_Lab2RGB)
    peak=rgb.max(axis=2)
    gain*=view.smooth((.975-peak)/.16)
    gain*=view.smooth((mask-.62)/.30)
    # A tiny recess only in existing darker ribbon material.
    valley=np.maximum(0.,ambient-ribbon)
    recess=.8*view.smooth((valley-2.)/8.)*view.smooth((ms-.55)/.35)*view.smooth((y-5.)/14.)
    desired=np.clip(base+strength*(gain-recess),0,100)
    # Positive light gain must not clip any colour channel. Use the actual
    # Lab->RGB conversion, only for pixels potentially near clipping.
    hot=(desired>base)&(peak>.62)
    candidate=adjusted[hot].copy()
    if len(candidate):
        candidate[:,0]=desired[hot]
        cap=np.maximum(.93,peak[hot])
        # Reserve headroom for later colour transformations.
        actual=cv2.cvtColor(candidate.reshape(-1,1,3),cv2.COLOR_Lab2RGB)[:,0].max(axis=1)
        unsafe=actual>cap+1e-5
        if unsafe.any():
            old=candidate[unsafe].copy();lo=base[hot][unsafe];hi=desired[hot][unsafe]
            threshold=cap[unsafe]
            for _ in range(7):
                mid=(hi+lo)*.5;old[:,0]=mid
                peakmid=cv2.cvtColor(old.reshape(-1,1,3),cv2.COLOR_Lab2RGB)[:,0].max(axis=1)
                good=peakmid<=threshold+1e-5
                lo=np.where(good,mid,lo);hi=np.where(good,hi,mid)
            v=desired[hot];v[unsafe]=lo;desired[hot]=v
    return desired-y


def _along_bundle(y, mask, scale, tx, ty, coherence, silk, strand):
    """Trace the two sides of a curved lock, keeping its photographed fine band."""
    h, w = y.shape
    xx = np.arange(w, dtype=np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    data = np.dstack((y * mask, mask))

    def blur(sigma):
        if sigma < 6.:
            radius = int(np.ceil(3.2 * sigma))
            band = cv2.GaussianBlur(data, (2 * radius + 1,) * 2, sigma)
        else:
            # Three boxes approximate only the wide surround. A box of
            # radius r has variance r(r + 1)/3. Mix neighbouring radii
            # to match the target variance at bounded cost on large files.
            r = int(sigma - .5)
            wide = round(1.5 * (sigma**2 - r * (r + 1)) / (r + 1))
            band = data
            for i in range(3):
                size = 2 * (r + (i < wide)) + 1
                band = cv2.boxFilter(band, -1, (size, size))
        mass = band[..., 1]
        return band[..., 0] / np.maximum(mass, .01), mass

    base = blur(max(.95, 1.18 * scale))[0] if silk else y
    # Tangents are unoriented. Interpolate the projector t t^T, not the
    # signed vector, or the two representations of a vertical line cancel.
    guide = np.dstack((tx * tx, tx * ty))
    samples = np.dstack((data, base * mask)) if silk else data

    # Fine strands can stay one pixel wide even in a full-size export.
    # Limit the tracing step separately from the physical size of the lock.
    step_size = min(3.35, 2.05 * scale)

    def follow(sign):
        step = sign * step_size
        mx, my = xx + step * tx, yy + step * ty
        axes = cv2.remap(guide, mx, my, cv2.INTER_LINEAR)
        a, b = axes[..., 0], axes[..., 1]
        u, v = a * tx + b * ty, b * tx + (1. - a) * ty
        length = cv2.magnitude(u, v)
        # Midpoint integration bends around curls. Require support at both
        # the midpoint and endpoint before trusting the longer step.
        stride = (2. * step) / np.maximum(.5, length)
        mid = cv2.remap(samples, mx, my, cv2.INTER_LINEAR)
        end = cv2.remap(samples, xx + stride * u, yy + stride * v, cv2.INTER_LINEAR)
        trust = view.smooth((length - .68) / .29) * view.smooth((end[..., 1] - .6) / .35)
        weight = .7 * trust
        norm = 1. / np.maximum(mid[..., 1] + weight * end[..., 1], .13)
        luma = (mid[..., 0] + weight * end[..., 0]) * norm
        body = (mid[..., 2] + weight * end[..., 2]) * norm if silk else None
        return luma, body, view.smooth((mid[..., 1] - .55) / .4) * (.35 + .65 * trust)

    left, lo, wl = follow(-1.)
    right, hi, wr = follow(1.)
    stable = view.smooth((coherence - .08) / .64)
    reliable = wl * wr * view.smooth((mask - .58) / .38)
    direction = reliable * (.22 + .78 * stable)
    predicted = .5 * (left + right)
    delta = np.zeros_like(y)
    radius = max(3, round(2. * step_size))

    def local(a):
        return cv2.boxFilter(a, -1, (2 * radius + 1,) * 2)

    if silk:
        # Separate the lock from the fast variation. Averaging even along a
        # perfect tangent costs contrast through bilinear interpolation. Use
        # local RMS matching of the *same* fibres, never synthetic grain.
        guided = .5 * (lo + hi)
        high = y - base
        along = predicted - guided
        rms = local(high * high * mask)
        # Grain cannot predict a neighbour on the same curve. Avoid turning
        # it into false, directional streaks on weakly textured short hair.
        shared = local(high * along * mask) / (rms + .36)
        continuity = view.smooth(shared / .48)
        estimate = high + (.38 + .34 * continuity) * direction * (along - high)
        energy = local(estimate * estimate * mask)
        gain = np.clip(np.sqrt((rms + .36) / (energy + .36)) - 1., 0., .62)
        micro = estimate * gain * reliable * .72 + (estimate - high)
        tone = (guided - base) / (1. + np.square((lo - hi) / 9.))
        tone *= .64 + .36 * continuity
        # Reinforce the volume of existing bundles, without lifting the
        # whole head or sharpening individual noisy pixels.
        body, _ = blur(max(1.8, 2.42 * scale))
        surround, mass = blur(max(5., 7.8 * scale))
        lock = body - surround
        relief = lock / (1. + np.square(lock / 14.))
        relief *= view.smooth((mass - .62) / .32)
        relief *= view.smooth((base - 1.) / 8.) * view.smooth((90. - base) / 25.)
        delta += silk * (micro + direction * (.80 * tone + .56 * relief))
    if strand:
        # A solitary defect must disagree with both sides by more than
        # ordinary texture does at the same scale.
        l, r = left - y, right - y
        typical = local(abs(predicted - y) * mask)
        both = view.smooth((np.minimum(abs(l), abs(r)) - 1. - 1.45 * typical)
                           / (3. + .55 * typical)) * (l * r > 0.)
        both *= direction / (1. + np.square((left - right) / 8.))
        delta += strand * both * (predicted - y - delta)
    return delta


def _flow(lab,mask,scale,values):
    """Treat a strand along the local structure tensor's tangent, never across it."""
    y=lab[...,0].copy()
    gloss=values.get("hair_lustre",0.)*.01
    silk=values.get("hair_silk",0.)*.01
    stray=values.get("hair_strand",0.)*.01
    if not (gloss or silk or stray):
        return
    delta=np.zeros_like(y)
    if silk or stray:
        clean = np.where(mask > 0., y, 0.)
        tx, ty, coherence = _luma_guide(clean, min(1.65, scale))
        delta = _along_bundle(clean, mask, scale, tx, ty, coherence, silk, stray)
        if stray:
            cross, trust = _cross_flow(clean, mask, scale, tx, ty, coherence)
            delta += min(1., stray * (1.38 + silk * .16)) * trust * (cross - delta)
            delta[mask <= 0.] = 0.
    if gloss:
        delta=_lustre_delta(lab,mask,scale,gloss,delta)
    lab[...,0]=np.clip(y+delta,0.,100.)


def _tile(img,mask,t,d,p,scale):
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2Lab)
    # A pure grooming pass should add its own lightness change only.
    # Cancel OpenCV's RGB -> Lab lattice rounding in flat or protected areas.
    groom_only = not spec.active(p, ("hair_lustre", "hair_root_balance", "hair_dye_amount"))
    reference = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) if groom_only else img
    _flow(lab,mask,scale,p)
    _recolour(lab,t,d,p)
    converted=cv2.cvtColor(lab,cv2.COLOR_Lab2RGB)
    if groom_only:
        converted = np.clip(img + (converted - reference), 0., 1.)
    return img+(converted-img)*mask[...,None]


def _maps(d,shape):
    h,w=shape[:2]
    m=cv2.resize(d.matte,(w,h),interpolation=cv2.INTER_LINEAR)
    t=cv2.resize(d.progress,(w,h),interpolation=cv2.INTER_LINEAR)
    return m,t


def finish(doc,rgb,face,values,others=(),checkpoint=lambda:None):
    checkpoint()
    if not spec.active(values,spec.FINISH):
        return rgb
    d=_support(doc,face,others)
    if d is None:
        return rgb
    if d.ends is None and not spec.active(values,tuple(k for k in spec.FINISH if k!="hair_root_balance")):
        return rgb
    checkpoint()
    area=d.frame.slices(rgb.shape,d.rect)
    src=rgb[area]
    scale=float(np.clip(d.frame.span*rgb.shape[1]/d.frame.w/485.,.68,3.7))
    m,t=_maps(d,src.shape)
    checkpoint()
    if doc.alpha is not None:
        m[doc.alpha[area]<.999999]=0
    h,w=m.shape
    if not m.any():
        return rgb
    out=rgb.copy()
    groom = bool(values.get("hair_silk") or values.get("hair_strand"))
    # The robust tensor uses two nested 15.5-unit boxes plus its fine guide.
    radius = 26
    if values.get("hair_strand"):
        radius = 35
    if values.get("hair_lustre"):
        radius = 42
    pad = round(scale * radius) + 4
    for row in range(0, h, 416):
        checkpoint()
        stop = min(h, row + 416)
        use = np.flatnonzero(np.any(m[row:stop], axis=0))
        if not len(use):
            continue
        # Long locks on opposite sides of a face can be far apart. Split
        # at gaps wider than both halos, leaving empty pixels untouched.
        if groom:
            cuts = np.flatnonzero(np.diff(use) > 2 * pad) + 1
            spans = [(run[0], run[-1] + 1) for run in np.split(use, cuts)]
        else:
            spans = [(max(0, use[0] - pad), min(w, use[-1] + 1 + pad))]
        for left, right in spans:
            for col in range(left, right, 1152):
                checkpoint()
                last = min(col + 1152, right)
                x0, y0, x1, y1 = col, row, last, stop
                if groom:
                    x, y, dx, dy = cv2.boundingRect(m[row:stop, col:last])
                    if not dx:
                        continue
                    x0, y0 = col + x, row + y
                    x1, y1 = x0 + dx, y0 + dy
                a, b = max(0, x0 - pad), max(0, y0 - pad)
                sl = np.s_[b:min(h, y1 + pad), a:min(w, x1 + pad)]
                edited = _tile(src[sl], m[sl].astype(np.float32) / 255.,
                               t[sl].astype(np.float32) / 255., d, values, scale)
                out[area][y0:y1, x0:x1] = edited[y0-b:y1-b, x0-a:x1-a]
    return out


def swatches(doc,face,others=()):
    """Render the photograph at the initial dye strength using the same curve."""
    source=view.original(doc)
    d=_support(doc,face,others)
    if d is None:
        return {}
    image=d.frame.photo(source)
    a,b,c,e=d.rect
    w0,h0=image.shape[1],image.shape[0]
    fx,fy=d.frame.local(face["landmarks"])[[33,263]].mean(0)
    span=d.frame.unit
    ratio=1.67
    w=min(w0,int(1.98*span))
    h=min(h0,int(w/ratio))
    x=max(0,min(w0-w,round(fx-w*.5)))
    y=max(0,min(h0-h,round(fy-h*.71)))
    img=cv2.resize(image[y:y+h,x:x+w],(142,86),interpolation=cv2.INTER_AREA)
    def crop(mask):
        buf=np.zeros((h0,w0),np.uint8)
        buf[b:e,a:c]=mask
        return cv2.resize(buf[y:y+h,x:x+w],(142,86),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    matte=crop(d.matte)
    progress=crop(d.progress)
    out={"none":img}
    for key in spec.SWATCHES:
        out[key]=_tile(img,matte,progress,d,{"hair_dye":key,"hair_dye_amount":78.},.8)
    return out
