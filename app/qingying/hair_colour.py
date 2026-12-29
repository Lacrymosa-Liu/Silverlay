"""Photographic hair colour, directional sheen and fibre grooming.

Estimate ownership, hair endpoints and approximate material on the untouched
source. Apply independent, band-limited edits to the user's current pixels.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
import hashlib

import cv2
import numpy as np

from . import hair_specs as spec,hair_view as view,model_runtime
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
    luminance:tuple[float,float]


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
    from .vision import brightness
    samples=raw[::stride].reshape(-1,1,3)
    luminance=brightness(cv2.cvtColor(samples,cv2.COLOR_RGB2GRAY))
    lab=cv2.cvtColor(samples,cv2.COLOR_RGB2Lab)[:,0]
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
    return median,ends,position,luminance


def _texture(image, matte, unit):
    """Measure mild fibre disorder separately from strong transverse lines.

    Two local structure tensors give *axes*, so a 180 degree reversal counts
    as the same direction. Smooth curls bend together at both scales. Flat
    shadows and isotropic grain provide little evidence for either setting.
    """
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    shrink = min(1., 320. / unit, 760. / max(y.shape))
    valid = np.float32(matte >= 166)
    if shrink < 1.:
        size = tuple(max(1, round(n * shrink)) for n in y.shape[::-1])
        # Reject mixed downsampled pixels instead of creating a false edge.
        y = cv2.resize(y * valid, size, interpolation=cv2.INTER_AREA)
        valid = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
    # 17-pixel field plus the gradient and prefilter support on both sides.
    use = cv2.erode(valid, np.ones((23, 23), np.uint8)) >= .99999
    if np.count_nonzero(use) < 120:
        return None
    y = cv2.GaussianBlur(y, (5, 5), .72)
    gx, gy = cv2.Sobel(y, -1, 1, 0), cv2.Sobel(y, -1, 0, 1)
    xx, yy = gx * gx, gy * gy
    tensor = xx - yy, 2. * gx * gy, xx + yy

    def field(k):
        a, b, energy = (cv2.boxFilter(v, -1, (k, k))[use] for v in tensor)
        magnitude = cv2.magnitude(a, b).ravel()
        return a / (magnitude + 1.e-8), b / (magnitude + 1.e-8), magnitude / (energy + .0025)

    x, z, fine = field(5)
    bx, bz, wide = field(17)
    transverse = .5 * (1. - np.clip(x * bx + z * bz, -1., 1.))
    transverse *= np.clip((fine - .2) / .5, 0., 1.) * np.clip((wide - .12) / .48, 0., 1.)
    # Cap the contribution of a single crossing to the overall softness.
    return float(np.minimum(.04, transverse).mean()), float(np.maximum(0., transverse - .04).mean())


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
    med,ends,t,luminance=data
    alpha=np.uint8(np.rint(mask*255))
    x,y,w,h=map(int,cv2.boundingRect(alpha))
    buf=8
    rect=(max(0,x-buf),max(0,y-buf),min(fr.width,x+w+buf),min(fr.height,y+h+buf))
    sl=np.s_[rect[1]:rect[3],rect[0]:rect[2]]
    a=alpha[sl].copy()
    prog=np.uint8(np.rint(t[sl]*255))
    a.flags.writeable=prog.flags.writeable=False
    return Support(fr,rect,a,prog,med,ends,int(usable.sum()),luminance)


def inspect(doc,face,others=()):
    from .hair_structure import source_map
    data=source_map(doc,face,others)
    if data is None:
        return {"status":"skip","message":"未定位到足够清晰的发区"}
    levels,texture=data.levels,data.texture
    has_ends,detached=data.has_ends,data.detached
    keys=list(spec.FINISH)
    reasons={}
    if not has_ends:
        keys.remove("hair_root_balance")
        reasons["hair_root_balance"]="发根或发尾可见范围不足"
    report={"status":"ok","message":"已定位当前人物的头发","available":keys,"reasons":reasons,
            "person_hair_median":levels[0],"person_hair_p90":levels[1],
            "detached_hair":detached}
    report.update(data.coverage())
    if texture is not None:
        report.update(person_hair_disorder=texture[0],person_hair_crossings=texture[1])
    return report


def _recolour(lab,progress,d,values,material=None):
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
    if material is not None:
        # Let the colour of the illuminant show through the specular crest.
        mix = mix*(1.-.32*view.smooth((material[2]-1.5)/8.))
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


def _shift(image, dx, dy, method=cv2.INTER_LINEAR):
    """Quantize offsets before the tile origin can affect interpolation."""
    return cv2.remap(image, dx, dy, method | cv2.WARP_RELATIVE_MAP,
                     borderMode=cv2.BORDER_REPLICATE)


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
    data=np.dstack((y*mask,mask))
    def sample(sign,r):
        return _shift(data, u * (sign * r * scale), v * (sign * r * scale))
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


def _lustre_delta(lab,mask,scale,strength,previous_delta,relief=None):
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
    if relief is not None:
        # Roll off extra relief as the native crest approaches its peak.
        gain += np.maximum(relief, 0.)*(1.-.71*view.smooth((gain-5.)/11.))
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
    if relief is not None:
        recess += np.maximum(-relief, 0.)*view.smooth((y-5.)/12.)
    desired=np.clip(base+strength*(gain-recess),0,100)
    # Positive light gain must not clip any colour channel. Use the actual
    # Lab->RGB conversion, only for pixels potentially near clipping.
    hot=(desired>base)&(peak>.50)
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


def _bundle_field(y, mask, scale):
    """Estimate the underlying lock even where a fine strand hides it."""
    radius = max(5, round(4.2 * scale))
    g = cv2.GaussianBlur(y, (0, 0), max(.72, .83 * scale))
    gx = cv2.Sobel(g, -1, 1, 0, scale=.125)
    gy = cv2.Sobel(g, -1, 0, 1, scale=.125)
    energy = gx * gx + gy * gy
    # Bound each gradient's vote before pooling. A bright crossing can
    # otherwise turn every overlapping cell through a right angle in a
    # small preview. Very faint gradients still have little influence.
    weight = mask * mask / (energy + .085)
    tensor = np.dstack(((gx * gx - gy * gy) * weight, 2. * gx * gy * weight, energy * weight))

    def average(image, r):
        return cv2.boxFilter(image, -1, (2 * r + 1,) * 2)

    local = average(tensor, radius)
    cells = local[..., :2] / (local[..., 2:] + .006)
    # Omit the centre from the wider vote. An obstruction often turns the
    # local tensor nearly 90 degrees. Let the inner cell steer through a
    # curl when its axis also agrees with the surrounding hair.
    inner, outer = round(.76 * radius), round(2.28 * radius)
    fraction = ((2 * inner + 1.) / (2 * outer + 1.)) ** 2
    ring = (average(cells, outer) - fraction * average(cells, inner)) / (1. - fraction)
    u, v = cv2.split(cells)
    a, b = cv2.split(ring)
    follow = .12 + .50 * view.smooth((u * a + v * b - .05) / .35)
    x, z = a + follow * (u-a), b + follow * (v-b)
    # A broad reflection can turn the low-frequency gradient across an
    # entire lock. Vote independently with the finest resolved texture.
    fine = y - cv2.GaussianBlur(y, (0, 0), 1.76)
    sx = cv2.Sobel(fine, -1, 1, 0, scale=.125)
    sy = cv2.Sobel(fine, -1, 0, 1, scale=.125)
    power = sx * sx + sy * sy
    mass = mask * mask / (power + .12)
    feature = np.dstack(((sx * sx - sy * sy) * mass, 2. * sx * sy * mass, power * mass))
    fx, fy, energy = cv2.split(average(feature, round(1.47 * radius)))
    agreement = cv2.magnitude(fx, fy)
    level = agreement / (energy + .05)
    mix = .70 * view.smooth((level - .35) / .28)
    x += mix * (fx / (agreement + .035) - x)
    z += mix * (fy / (agreement + .035) - z)
    angle = .5 * cv2.phase(x, z)
    return -np.sin(angle), np.cos(angle), cv2.magnitude(x, z)


def _line_support(residual, tx, ty):
    """Find thin, transverse runs of a consistent sign on both sides."""
    from . import hair_gpu
    response = hair_gpu.line_support(residual, tx, ty)
    if response is not None:
        return response
    response = np.zeros_like(residual)
    for dx, dy, row, col in hair_gpu.directions():
        kernel = np.zeros((9, 9), np.float32)
        kernel[row, col] = .2
        left = cv2.filter2D(residual, -1, kernel)
        right = cv2.filter2D(residual, -1, cv2.flip(kernel, -1))
        along = .5 * (left + right)
        crossing = abs(tx * dy - ty * dx)
        score = along * view.smooth((crossing - .20) / .40)
        score *= view.smooth((abs(along) - .33 * abs(left - right)) / .40)
        response = np.where(abs(score) > abs(response), score, response)
    return response


def _crossing_delta(y, mask, scale, field):
    """Reconnect a displaced fibre using the two ends in this photograph."""
    tx, ty, coherence = field

    def sample(d):
        return _shift(y, d * tx, d * ty)

    # A single strand remains a few sensor pixels wide in a large export.
    step = max(2.05, min(3., 1.05 * scale))
    left = .73 * sample(-step) + .27 * sample(-1.66 * step)
    right = .73 * sample(step) + .27 * sample(1.66 * step)
    residual = y - .5 * (left + right)
    level = cv2.boxFilter(abs(residual), -1, (17, 17))
    relative = residual / (level + .48 * abs(residual) + .35)
    # A bright crossing produces false dark echoes at the sampling offset.
    # Both ends must disagree with the centre to suppress those echoes.
    agreement = view.smooth((abs(residual) - .35 * abs(left - right)) / (.65 * abs(residual) + .25))
    support = _line_support(relative * agreement, tx, ty)
    confidence = view.smooth((abs(support) - .33) / .43) * view.smooth((coherence - .065) / .235)
    confidence *= view.smooth((abs(relative) - .18) / .56) * (support * residual > 0.)
    # A high mean coverage alone can hide a narrow hole over a donor.
    radius = int(np.ceil(step * 1.66))
    coverage = cv2.erode(mask, np.ones((radius * 2 + 1,) * 2, np.uint8))
    confidence *= view.smooth((coverage - .04) / .50)
    confidence *= view.smooth((cv2.boxFilter(mask, -1, (13, 13)) - .82) / .17)
    mix = agreement * confidence * view.smooth((mask - .65) / .30)
    return -residual * mix, mix, 1.66 * step, abs(support)


def _ridge_links(shape, indices, tangent, value, score, offset):
    """Find one continuation on each side of a subpixel crest."""
    h, w = shape
    n = len(indices) - 1
    labels = np.zeros(shape, np.int32)
    labels.flat[indices[1:]] = np.arange(1, n + 1, dtype=np.int32)
    x, y = tangent
    col, row = indices % w, indices // w
    u, v = -offset * y, offset * x
    across = (abs(x) < abs(y)).astype(np.int32)
    den = np.maximum(np.maximum(abs(x), abs(y)), .6)

    def step(sign):
        # A short hop can clear an interruption. Reject polarity changes,
        # sharp turns, and sideways jumps onto a neighbouring fibre.
        best, node = np.zeros_like(x), np.zeros_like(col)
        for distance, weight in ((2., 1.), (3., .9)):
            i = col + np.rint(sign * distance * x / den).astype(np.int32)
            j = row + np.rint(sign * distance * y / den).astype(np.int32)
            for delta in (0, -1, 1):
                ii = np.clip(i + delta * across, 0, w - 1)
                jj = np.clip(j + delta * (1 - across), 0, h - 1)
                nxt = labels[jj, ii]
                dx = (col[nxt] - col).astype(np.float32) + (u[nxt] - u)
                dy = (row[nxt] - row).astype(np.float32) + (v[nxt] - v)
                dot = x * x[nxt] + y * y[nxt]
                sense = np.sign(dot)
                lateral = dx * (y + sense * y[nxt]) - dy * (x + sense * x[nxt])
                same = (nxt > 0) & (value * value[nxt] > 0.) & (sign * (x * dx + y * dy) > .41)
                quality = (.39 + .61 * score[nxt]) * view.smooth((abs(dot) - .72) / .23)
                quality *= view.smooth((1.27 - .5 * abs(lateral)) / .97) * same * weight
                node = np.where(quality > best, nxt, node)
                best = np.maximum(quality, best)
        # Store both travel directions. The eigenvector can flip sign
        # between the two endpoints. Index 0 terminates either path.
        forward = sign * (x * x[node] + y * y[node]) > 0.
        return (node + n * (forward & (node > 0)))[1:], best[1:]

    left, p = step(-1.)
    right, q = step(1.)
    link = np.r_[np.int32(0), left, right]
    gain = .978 * view.smooth((np.r_[np.float32(0.), p, q] - .08) / .64)
    return link, gain


def _behind_crest(y, mask, indices, tangent):
    """Estimate the underlying double-angle axis outside the ridge footprint."""
    g = cv2.GaussianBlur(y, (0, 0), 1.18)
    gx = cv2.Sobel(g, -1, 1, 0, scale=.125)
    gy = cv2.Sobel(g, -1, 0, 1, scale=.125)
    energy = gx * gx + gy * gy
    w = mask * mask / (energy + .15)
    tensor = np.dstack(((gy * gy - gx * gx) * w, -2. * gx * gy * w, energy * w))
    tensor = cv2.boxFilter(tensor, -1, (11, 11))
    tx, ty = tangent
    row, col = np.divmod(indices, y.shape[1])

    def packed(a):
        # Both dimensions of OpenCV's remap must be below 32767.
        return np.pad(a, (0, -len(a) % 256)).reshape(-1, 256)

    def side(distance):
        # The packed samples use absolute coordinates. Snap offsets
        # to OpenCV's interpolation grid before adding the origin.
        x = packed(col.astype(np.float32) - np.rint(32. * distance * ty) / 32.)
        z = packed(row.astype(np.float32) + np.rint(32. * distance * tx) / 32.)
        result = cv2.remap(tensor, x, z, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a, b, c = result.reshape(-1, 3)[:len(indices)].T
        return a / (c + .043), b / (c + .043)

    a, b = side(-7.9)
    c, d = side(7.9)
    r, s = .5 * (a + c), .5 * (b + d)
    mag = np.hypot(r, s)
    m1, m2 = np.hypot(a, b), np.hypot(c, d)
    agreement = (a * c + b * d) / np.maximum(m1 * m2, .012)
    reliable = view.smooth((np.minimum(m1, m2) - .03) / .15) * view.smooth((mag - .10) / .2)
    reliable *= view.smooth((agreement + .12) / .71)
    return r / np.maximum(.005, mag), s / np.maximum(.005, mag), reliable


def _trace_locks(y, mask, field, axes, ridge, sharp, texture):
    """Trace narrow outliers through turns where they bias the local field."""
    ax, ay, local = axes
    tx, ty, _ = field
    plus, minus = _shift(ridge, -ay, ax), _shift(ridge, ay, -ax)
    on = (mask > .55) & (local > .37) & (abs(ridge) > .82) & (sharp > 1.45 + .94 * texture)
    on &= (ridge * ridge >= ridge * plus) & (ridge * ridge >= ridge * minus)
    on &= (sharp > 2.6 * texture + 1.) | (abs(tx * ay - ty * ax) > .10)
    points = np.flatnonzero(on).astype(np.int32)
    dest = np.zeros((*y.shape, 4), np.float32)
    if not len(points):
        return dest
    indices = np.r_[np.int32(0), points]

    def take(a):
        return np.take(a, indices)

    x, z = take(ax), take(ay)
    value, a, b = take(ridge), take(plus), take(minus)
    score = view.smooth((abs(value) - .49) / .75) * view.smooth((take(local) - .30) / .34)
    # Fit a parabola to the signed normal samples on the original.
    offset = np.clip((a - b) * np.sign(value) / np.maximum(.15, 2. * abs(2. * value - a - b)), -.5, .5)
    link, gain = _ridge_links(y.shape, indices, (x, z), value, score, offset)
    u, v, trust = _behind_crest(y, mask, indices, (x, z))
    h, k = x * x - z * z, 2. * x * z
    sine = np.sqrt(np.maximum(0., .5 - .5 * (h * u + k * v)))
    peak, tex = take(sharp), take(texture)
    isolated = view.smooth((peak - 1.9 * tex) / (1.95 * tex + 1.2))
    oblique = view.smooth((abs(x * take(ty) - z * take(tx)) - .15) / .26)
    seed = trust * view.smooth((sine - .17) / .31) * np.maximum(oblique, .53 * isolated) * score

    # Each pass doubles the arc length. Accumulate the background axes
    # and their weights in both directions, counting the centre only once.
    obs = np.stack((np.ones_like(x), seed, seed * u, seed * v, isolated, h, k, oblique, peak), axis=1)
    obs[0] = 0.
    carry = np.concatenate((obs, obs[1:]))
    for _ in range(4):
        carry += gain[:, None] * carry[link]
        gain *= gain[link]
        link = link[link]
    pooled = carry[:len(obs)] - obs
    pooled[1:] += carry[len(obs):]
    count, vote, u, v, single, cos2, sin2, errors, light = pooled.T
    confidence = np.hypot(u, v)
    u /= np.maximum(.01, confidence)
    v /= np.maximum(.01, confidence)
    sine = np.sqrt(np.maximum(0., .5 - .5 * (h * u + k * v)))
    inv = 1. / (count + .01)
    straight = np.hypot(cos2, sin2) * inv
    stable = view.smooth((straight - .62) / .24) * view.smooth((count - 5.) / 5.)
    stable *= view.smooth((confidence / (vote + .05) - .34) / .44)
    distinct = view.smooth((single * inv - .25) / .43)
    crossing = view.smooth((errors * inv - .075) / .25) * view.smooth((vote - .85) / 1.8)
    # A long isolated crest can pull even the neighbouring axes towards
    # itself. Still require evidence that the enclosing locks agree.
    sustained = view.smooth((light * inv - 11.) / 9.) * view.smooth((count - 9.) / 5.)
    sustained *= view.smooth((single * inv - .52) / .33) * view.smooth((vote - .32) / .71)
    amount = stable * distinct * np.maximum(crossing, sustained) * view.smooth((sine - .22) / .30)
    amount *= .25 + .75 * score
    signals = np.stack((np.ones_like(x), .5 + .5 * u, .5 * v, sine), axis=-1)
    dest.reshape(-1, 4)[points] = (signals * (1.47 * amount[:, None]))[1:]
    return dest


def _slant_support(y, mask, scale, field):
    """Isolate coherent oblique crests between similarly oriented locks."""
    tx, ty, coh = field
    ax, ay, local = _luma_guide(y, .48)

    # Look for an extremum across the local fibre, with the same sign
    # sustained in both directions. This rejects the two false echoes.
    left = _shift(y, -2.5 * ay, 2.5 * ax)
    right = _shift(y, 2.5 * ay, -2.5 * ax)
    residual = y - .5 * (left + right)
    texture = cv2.boxFilter(abs(y - cv2.GaussianBlur(y, (0, 0), 1.32)), -1, (17, 17))
    sharp = abs(residual) - .5 * abs(left - right)
    ridge = residual / (texture + .30 * abs(residual) + .38)
    ridge *= .2 + .8 * view.smooth((sharp + .15 * abs(residual)) / (.56 * abs(residual) + .42))
    a = _shift(ridge, -3.6 * ax, -3.6 * ay)
    b = _shift(ridge, 3.6 * ax, 3.6 * ay)
    vote = .4 * (a + b) + .2 * ridge
    strength = view.smooth((abs(vote) - .75 - .25 * abs(a - b)) / .54)
    strength *= view.smooth((sharp - .34 * texture) / (.74 * texture + .39))
    strength *= view.smooth((local - .50) / .32) * (ridge * vote > 0.) * mask

    # The slant pulls the centre tangent towards itself. Inspect the
    # enclosing tangent on both sides. A bend or fork has no such pair.
    distance = max(5., 4.4 * scale)
    axes = np.dstack((tx * tx, tx * ty, coh))
    u, r, c = cv2.split(_shift(axes, -distance * ay, distance * ax))
    z, t, d = cv2.split(_shift(axes, distance * ay, -distance * ax))
    p = ay * ay * u - 2. * ax * ay * r + ax * ax * (1. - u)
    q = ay * ay * z - 2. * ax * ay * t + ax * ax * (1. - z)
    separation = np.sqrt(np.maximum(0., np.minimum(p, q)))
    strength *= view.smooth((separation - .15) / .16) * view.smooth((.87 - abs(ax * ty - ay * tx)) / .22)
    strength *= view.smooth((np.minimum(c, d) - .19) / .22)
    strength *= view.smooth((.30 - (u - z)**2 - (r - t)**2) / .24)
    # Pool axial projections. A change of tangent sign is not a bend.
    u, r = .5 * (u + z), .5 * (r + t)
    vx, vy = u * tx + r * ty, r * tx + (1. - u) * ty
    # Round both squares before adding. Fused magnitude kernels can
    # change the remap bin at a half step when alignment changes.
    norm = np.maximum(np.sqrt(vx * vx + vy * vy), .7)
    vx /= norm
    vy /= norm
    sine = abs(ax * vy - ay * vx)
    paths = _trace_locks(y, mask, field, (ax, ay, local), ridge, sharp, texture)
    strength = np.maximum(0., strength - paths[..., 0])
    info = paths + np.dstack((strength, strength * vx * vx, strength * vx * vy, strength * sine))
    # Width along the normal distinguishes a broad illuminated strand
    # from a fine outlier on the same path. On a thin line the contrast
    # at 2.5 px is already close to the contrast at 4.2 px. Measure both
    # before blurring and pool only the detected crest samples.
    a = _shift(y, -4.2 * ay, 4.2 * ax)
    b = _shift(y, 4.2 * ay, -4.2 * ax)
    outer = np.maximum(0., np.sign(residual) * (y - .5 * (a + b)))
    broad = view.smooth((outer - 3.7 * texture - 1.6) / (3.3 + 1.55 * texture))
    broad *= view.smooth((.715 * outer - abs(residual)) / (.18 * outer + .5))
    # Estimate the obstruction and the underlying lock separately.
    # Both axes are unsigned. The third foreground channel tracks the
    # polarity of the obstruction.
    weight = info[..., 0]
    crest = np.dstack((weight * (ax * ax - ay * ay), 2. * weight * ax * ay,
                       weight * np.sign(residual), weight * broad))
    background = cv2.split(cv2.GaussianBlur(info, (11, 11), 1.62))
    foreground = cv2.split(cv2.GaussianBlur(crest, (11, 11), 1.62))
    wide = foreground[3] / (background[0] + .006)
    protect = view.smooth((wide - .08) / .58)
    return background, foreground[:3], local * abs(ax * ty - ay * tx), local, protect


def _turn_guard(y, transverse, local, support, rate, sine):
    """A shallow crossing in busy hair can be a turn within the lock."""
    # Count competing local directions in a ring surrounding the crest.
    strength = abs(y - cv2.GaussianBlur(y, (0, 0), 1.12))
    energy = view.smooth((strength - 1.2) / 4.3) * local * local * view.smooth((transverse - .05) / .27)
    ring = cv2.boxFilter(energy, -1, (33, 33)) - (9. / 33.)**2 * cv2.boxFilter(energy, -1, (9, 9))
    uncertain = view.smooth((ring - .045) / .065) * view.smooth((.64 - sine) / .30)
    # Accept an extended path or one that also crosses at steeper angles.
    evidence = .77 * support + 1.82 * np.maximum(0., rate - .34 * support)
    extent = cv2.boxFilter(evidence, -1, (29, 29))
    return 1. - uncertain * view.smooth((.085 - extent) / .05)


def _shared_residual(crest, support, guard, y, a, b, delta, blend):
    """Subtract the interruption common to consecutive crest samples.

    Interpolating the whole gap can remove a real fibre that is still
    visible under the crossing. Average only the proposed *change* along
    the foreground crest. Preserve the centre's own texture in the rest.
    """
    u, v, signed = crest
    angle = .5 * cv2.phase(u, v)
    tx, ty = np.cos(angle), np.sin(angle)
    coherence = cv2.magnitude(u, v) / (support + .001)
    coverage = view.smooth((support - .01) / .09) * guard
    weight = coverage * view.smooth((coherence - .37) / .38)
    if not np.any(weight):
        return delta, blend
    data = np.dstack((delta * weight, weight))
    total = data.copy()
    for step in (1.48, 3.14):
        dx, dy = step * tx, step * ty
        total += _shift(data, dx, dy, cv2.INTER_CUBIC) + _shift(data, -dx, -dy, cv2.INTER_CUBIC)
    value, mass = cv2.split(total)
    change = value / np.maximum(.35, mass)
    # Prefer a correction opposing the measured sign of the obstruction.
    valid = view.smooth((mass - .91) / 2.41) * view.smooth((coherence - .26) / .46)
    valid *= view.smooth((.62 - change * signed / (support + .008)) / 2.7)
    # Bound the result by the two observed donor tones, with limited
    # leeway for a highlight between samples.
    cap = np.minimum(.18 + .16 * abs(delta), 3.)
    proposal = np.clip(change, np.minimum(a, b) - y - cap, np.maximum(a, b) - y + cap)
    correction = delta + .83 * valid * (proposal - delta)
    extra = np.maximum(0., coverage - blend) * view.smooth((support - .055) / .16)
    return correction, blend + .79 * valid * extra


def _bridge_crossings(lab, y, mask, scale, field, base, opacity, step, vote):
    """Connect the two ends of a hidden fibre, including its colour."""
    (support, u, r, rate), crest, transverse, local, protect = _slant_support(y, mask, scale, field)
    # A real crossing changes the measured orientation or has strong
    # signed support over consecutive pixels. A noisy highlight can be
    # a local extremum yet agree with its parent lock.
    picked = np.maximum(view.smooth((transverse - .085) / .28), view.smooth((vote - .54) / .33))
    base = base * picked
    opacity = opacity * picked
    tx, ty, _ = field
    # Along a near-perpendicular crossing a short fixed span suffices.
    # Move the endpoints of a shallow crossing past its two shoulders.
    # The log-gradient of Gaussian density estimates the offset to the crest.
    dx = cv2.Sobel(support, -1, 1, 0, scale=1.62**2 / 8.)
    dy = cv2.Sobel(support, -1, 0, 1, scale=1.62**2 / 8.)
    vx, vy = u * tx + r * ty, r * tx + (support - u) * ty
    sine = np.clip(rate / (support + .0001), .23, 1.)
    # A short bridge can approach a rim more closely than a slanted
    # one. Bound the longest sample before steering to avoid crossing
    # any holes, including alpha cutouts and other people's hair.
    reach = 3.4 / sine + cv2.magnitude(dx, dy) / ((support + .002) * sine * sine)
    reach = np.clip(reach, step, 17.)
    distance = cv2.distanceTransform(np.uint8(mask > .28), cv2.DIST_C, 3)
    guard = view.smooth((distance - reach) / 3.5) * view.smooth((mask - .51) / .36)
    confirmed = _turn_guard(y, transverse, local, support, rate, sine)
    confirmed *= 1. - protect
    keep = 1. - .8 * (1. - confirmed) * view.smooth((support - .01) / .032)
    base *= keep
    opacity *= keep
    guard *= confirmed
    blend = view.smooth((support - .035) / .12) * guard
    steer = view.smooth(blend * 4.)
    norm = np.maximum(np.sqrt(vx * vx + vy * vy), .001)
    tx = tx + steer * (vx / norm - tx)
    ty = ty + steer * (vy / norm - ty)
    offset = (dx * tx + dy * ty) / ((support + .002) * sine * sine)
    span = 3.4 / sine
    left = step + steer * (np.clip(span - offset, 1.55, 17.) - step)
    right = step + steer * (np.clip(span + offset, 1.55, 17.) - step)

    def sample(s):
        return _shift(lab, s * tx, s * ty)

    a, b = sample(-left), sample(right)
    delta = (a - lab) + (b - a) * (left / (left + right))[..., None]
    blend /= 1. + np.square((a[..., 0] - b[..., 0]) / 24.)
    change, blend = _shared_residual(crest, support, guard, y, a[..., 0], b[..., 0], delta[..., 0], blend)
    change = base + blend * (change - base)
    amount = opacity + blend * (1. - opacity)

    def spread(p, q):
        return np.square(p[..., 1] - q[..., 1]) + np.square(p[..., 2] - q[..., 2])

    # A bright interruption can have wider, offset colour fringes.
    # Follow the same lock beyond both shoulders. Recede to the near
    # pair if the two outer colours disagree or a mask boundary intervenes.
    margin = np.minimum(2.2 / sine, np.maximum(0., distance - np.maximum(left, right) - 1.5))
    outer_a, outer_b = sample(-left - margin), sample(right + margin)
    near, far = spread(a, b), spread(outer_a, outer_b)
    ratio = ((left + margin) / (left + right + 2. * margin))[..., None]
    extra = outer_a[..., 1:] - lab[..., 1:] + (outer_b[..., 1:] - outer_a[..., 1:]) * ratio
    sure = view.smooth((amount - .16) / .50)
    confidence = sure * view.smooth((abs(change) - 2.) / 10.)
    variation = spread(a, outer_a) + spread(b, outer_b)
    cost = .20 * near + np.minimum(1., margin) * (.73 * far + .16 * variation)
    use = sure * view.smooth((margin - .25) / 1.2) / (1. + far / 31.)
    # Both predictions should point toward the same colour. A real
    # dye boundary can give conflicting changes on adjacent fibres.
    agreement = delta[..., 1] * extra[..., 0] + delta[..., 2] * extra[..., 1]
    use *= view.smooth((agreement + .25) / 4.8)
    colour = delta[..., 1:] + use[..., None] * (extra - delta[..., 1:])
    # Use the surrounding crossings to guard narrow stripes of dye.
    group = cv2.boxFilter(cost * sure, -1, (5, 5)) / (.12 + cv2.boxFilter(sure, -1, (5, 5)))
    cost += .86 * np.maximum(0., group - .45 * cost - 19.)
    cost *= .37 + 2.3 * view.smooth((cost - 35.) / 68.)
    cost += 75. * view.smooth((11. - agreement) / 11.)
    limit = (12. + 18. * confidence / (1. + cost / 38.))[..., None]
    chroma = (amount / (1. + cost / 64.))[..., None] * np.clip(colour, -limit, limit)
    return change, chroma, protect


def _fibre_delta(y, mask, scale, field):
    """Repair short discontinuities only where local fibres predict them."""
    tx, ty, coherence = _luma_guide(y, min(1.15, scale))
    # Intersect whole sensor rows or columns, so only the other axis needs
    # interpolation. The local regression compensates lost fibre contrast.
    den = np.maximum(abs(tx), abs(ty))
    ax, ay = tx / den, ty / den

    def sample(r):
        return _shift(y, r * ax, r * ay, cv2.INTER_CUBIC)

    def local(a):
        return cv2.boxFilter(a, -1, (9, 9))

    left = .52 * sample(-1.) + .48 * sample(-2.)
    right = .52 * sample(1.) + .48 * sample(2.)
    prediction = .5 * (left + right)
    residual = y - prediction
    fine = prediction - cv2.GaussianBlur(y, (0, 0), 1.22)
    error = np.maximum(local(residual * residual), 0.)
    ratio = (local(fine * residual) + .18 * error) / (local(fine * fine) + .48)
    correction = np.clip(ratio, 0., .42) * fine - residual
    # Compare prediction error with the variation between both ends. A
    # natural turn or specular transition also varies along the strand.
    deviation = np.sqrt(error)
    side = abs(left - right)
    variation = local(side * side)
    evidence = view.smooth((error - .25 * variation) / (.55 * variation + .38))
    significant = view.smooth((abs(correction) - .36 * deviation) / (.94 * deviation + .35))
    isolated = view.smooth((abs(correction) - .56 * side - 1.35 * deviation) / (deviation + .35))
    gain = significant * (.16 + .72 * evidence) + .36 * isolated
    gain *= (.10 + .88 * view.smooth((coherence - .08) / .52)) / (1. + np.square(side / 7.))
    gain *= view.smooth((cv2.boxFilter(mask, -1, (11, 11)) - .78) / .20)

    gain = np.minimum(gain * view.smooth((mask - .58) / .40), .86)
    bx, by, coarse = field
    oblique = abs(bx * ty - by * tx)
    side_energy = np.square(coherence * oblique)
    # A curl can rotate the whole field. Compare axes at the same
    # position before pooling to avoid treating that turn as disorder.
    span = max(8, round(10. * scale))

    def avg(a):
        return cv2.boxFilter(a, -1, (2 * span + 1,) * 2)

    spread = avg(mask * side_energy) / (avg(mask * coherence * coherence) + .025)
    reliable = view.smooth((coarse - .06) / .23)
    conflict = view.smooth((oblique * coherence - .08) / .28)
    outlier = view.smooth((abs(correction) - 1.42 * deviation - .41 * side) / (.92 * deviation + .33))
    picked = np.maximum(conflict, outlier)
    disorder = view.smooth((spread - .011) / .024) * reliable
    # An uncorrelated fluctuation on a well resolved fibre recurs in
    # the prediction error. It need not be a transverse hair.
    grain = view.smooth((local(evidence) - .5) / .33)
    grain *= view.smooth((local(coarse + coherence) - 1.14) / .26)
    gain *= np.maximum(grain, .06 + .94 * np.maximum(.72 * picked, disorder))
    # In unresolved shadow, sensor grain alone can suggest both a ridge
    # and a crossing. Require evidence of fibres around that ridge. Pool
    # the confidence separately from the tangent so bends still qualify.
    resolved = avg(mask * coherence) / np.maximum(.05, avg(mask))
    # A soft lock can have a clear broad axis with no resolved fibres at
    # the sensor scale. In that case a prediction error may just be
    # photographed grain. Test direction in the band being repaired.
    narrow = y - cv2.GaussianBlur(y, (0, 0), .76)
    gx = cv2.Sobel(narrow, -1, 1, 0, scale=.125)
    gy = cv2.Sobel(narrow, -1, 0, 1, scale=.125)
    across = cv2.boxFilter(np.square(ty * gx - tx * gy), -1, (13, 13))
    along = cv2.boxFilter(np.square(tx * gx + ty * gy), -1, (13, 13))
    direction = (across - along) / (across + along + .014)
    # Even an isolated error needs some support from the finer axes.
    gain *= view.smooth((direction - .25 + .11 * picked) / .37)
    return gain * correction, disorder, view.smooth((resolved - .21) / .26)


def _lock_relief(y, mask, scale, field, repaired=None, disorder=1.):
    """Close a gap if two ends agree on a departure from the local light."""
    tx, ty, coherence = field

    def blur(lightness, sigma):
        # Three box filters approximate a wide surround. A box of radius
        # r has variance r(r + 1)/3. Mix neighbouring radii to match σ².
        r = int(sigma - .5)
        wide = round(1.5 * (sigma**2 - r * (r + 1)) / (r + 1))
        band = np.dstack((lightness * mask, mask))
        for i in range(3):
            size = 2 * (r + (i < wide)) + 1
            band = cv2.boxFilter(band, -1, (size, size))
        return band[..., 0] / np.maximum(band[..., 1], .01), band[..., 1]

    # Avoid measuring the removed strand as a bright crest.
    body, coverage = blur(y if repaired is None else repaired, max(2.15, 2.55 * scale))
    # Measure the crest relative to nearby hair on both sides.
    # A wide specular band may interrupt many locks at once.
    radius = max(6., 6. * scale)
    band = np.dstack((body, coverage))
    a, p = cv2.split(_shift(band, -ty * radius, tx * radius))
    b, q = cv2.split(_shift(band, ty * radius, -tx * radius))
    mass = np.minimum(coverage, np.minimum(p, q))
    centre = body - .5 * (a + b)
    from . import hair_gpu
    relief = hair_gpu.relief(field, centre, mass, mask, y, disorder, scale)
    if relief is not None:
        return relief
    axes = np.dstack((tx * tx, tx * ty, coherence))
    donors = np.dstack((centre, mass))

    def follow(step):
        # Integrate to the midpoint using t t^T. Interpolating signed
        # tangent vectors directly would cancel at a sign reversal.
        a, b, c = cv2.split(_shift(axes, tx * step, ty * step))
        u, v = a * tx + b * ty, b * tx + (1. - a) * ty
        bend = cv2.magnitude(u, v)
        distance = (2. * step) / np.maximum(.45, bend)
        value, support = cv2.split(_shift(donors, distance * u, distance * v))
        weight = view.smooth((bend - .58) / .34) * view.smooth((c - .02) / .35)
        return value, weight * view.smooth((support - .56) / .37)

    first, p = follow(-3.80 * scale)
    last, q = follow(3.80 * scale)
    steady = view.smooth((coherence - .05) / .36) * np.sqrt(p * q)
    # Preserve the original base illumination. Match signed departures
    # from that base on the two ends of the same lock.
    middle = .5 * (first + last)
    delta = middle - centre
    side = abs(first - last)
    consistent = 1. / (1. + np.square(side / (2.4 + .65 * abs(middle))))
    valid = view.smooth((mass - .66) / .30) * view.smooth((mask - .65) / .32)
    stable = steady * valid * consistent * view.smooth((abs(middle) - .15) / .85)
    intent = view.smooth((abs(delta) - .24 * side - .11) / (.39 * abs(middle) + .7))
    gap = np.clip(delta * stable * intent, -.32 * y, .35 * y + .4)
    return gap * (.14 + .78 * disorder)


def _profile_step(scale):
    """Keep the profile grid near one cell per lock sample."""
    if scale >= 3.24:
        return 4
    return 2 if scale >= 1.62 else 1


def _profile_intent(field, mask, unit, disorder, texture, envelope):
    """Require visible disarray inside a stable, resolved family of locks."""
    tx, ty, confidence = field
    radius = round(13. * unit)

    def mean(a):
        return cv2.boxFilter(a, -1, (2 * radius + 1,) * 2)

    # Compare axes using double angles. A large turn is legitimate even
    # when individual strands disagree locally. A near-constant direction
    # rarely needs any work beyond the repair of individual crossings.
    level = mean(confidence)
    agreement = cv2.magnitude(mean(confidence * (tx * tx - ty * ty)),
                              mean(2. * confidence * tx * ty)) / (level + .002)
    steady = view.smooth((agreement - .70) / .20) * view.smooth((level - .18) / .22)
    spread = view.smooth((.999 - agreement) / .049)
    spread = np.maximum(.13 + .87 * spread, .85 * view.smooth((level - .49) / .24))
    busy = view.smooth((mean(disorder) - .06) / .27)
    # A few highlights cannot establish a whole patch of frizz.
    detail = mean(np.minimum(abs(texture), 4.5))
    body = mean(abs(envelope))
    resolved = view.smooth((detail - .59) / 1.22)
    resolved *= view.smooth((detail - .31 * body) / (.41 * body + .14))
    active = steady * resolved * np.sqrt(busy * spread) * view.smooth((confidence - .06) / .19)
    active = cv2.GaussianBlur(active, (0, 0), 1.68 * unit)
    return active * view.smooth((mean(mask) - .62) / .34) * view.smooth((mask - .58) / .39)


def _profile_samples(tx, ty, axes, sample, room, unit):
    from . import hair_gpu
    distances = (2.56, 5.6, 9.8, 15.45)
    accelerated = hair_gpu.profiles(tx, ty, axes, sample, room, unit, distances)
    if accelerated is not None:
        return accelerated
    sums = [.56 * b for b in (sample[..., 0], sample[..., 1])]
    totals = [.56, .56]
    near = []
    for distance in distances:
        span = distance * unit
        inside = view.smooth((room - span - .5) / 2.)
        for sign in (-1., 1.):
            # Project the incoming tangent onto the axis at the midpoint.
            # Interpolating signed directions can cancel at a sign flip.
            step = sign * span
            u, r, c, cover = cv2.split(_shift(axes, .5 * step * tx, .5 * step * ty))
            a, b = u * tx + r * ty, r * tx + (1. - u) * ty
            norm = cv2.magnitude(a, b)
            reach = step / np.maximum(.46, norm)
            first, second, m, k = cv2.split(_shift(sample, reach * a, reach * b))
            if len(near) < 2:
                near.append((first, second))
            valid = inside * view.smooth((norm - .69) / .28)
            valid *= view.smooth((np.minimum(cover, m) - .62) / .33)
            valid *= .20 + .80 * view.smooth((np.minimum(c, k) - .07) / .29)
            for i, value in enumerate((first, second)):
                # The narrower profile has a shorter predictable span.
                if i == 0 and distance > 11.:
                    continue
                weight = valid * (1. - distance / (17., 31.)[i])
                sums[i] += weight * value
                totals[i] = totals[i] + weight
    return sums, totals, near


def _follow_profile(field, mask, unit, bands, room):
    """Borrow two spatial bands from within the same curved lock."""
    tx, ty, coherence = field
    axes = np.dstack((tx * tx, tx * ty, coherence, mask))
    sample = np.dstack((*bands, mask, coherence))
    sums, totals, near = _profile_samples(tx, ty, axes, sample, room, unit)
    result = np.zeros_like(mask)
    for i, band in enumerate(bands):
        radius = round((6.1, 9.)[i] * unit)

        def mean(x):
            return cv2.boxFilter(x, -1, (2 * radius + 1,) * 2)

        prediction = sums[i] / totals[i]
        power, fitted = mean(band * band), mean(prediction * prediction)
        # Stay close to the actual local amplitude and phase. An existing
        # crest sustained on both sides gets priority over a long estimate.
        corr = mean(band * prediction) / np.sqrt((power + .15) * (fitted + .15))
        trust = view.smooth((totals[i] - .82) / 2.) * (.30 + .70 * view.smooth((corr - .05) / .57))
        rms = np.sqrt(power + .23)
        scale = rms / np.sqrt(fitted + .23)
        gain = 1. + np.clip(scale - 1., -.08, .42) * corr * corr
        lower = np.minimum(band * near[0][i], band * near[1][i])
        intact = view.smooth((lower - .13 * power) / (.72 * power + .3))
        aligned = view.smooth((band * prediction - .08 * power) / (.59 * power + .3))
        delta = np.clip(gain * prediction - band, -1.68 * rms, 1.68 * rms)
        delta *= 1. - .82 * intact * (.64 + .36 * aligned)
        result += trust * (delta - mean(delta))
    return result


def _profile_delta(y, mask, scale, field, bridge, disorder):
    """Rejoin interrupted groups without replacing individual fibres or light."""
    if not np.any(disorder > .06):
        return np.zeros_like(mask)
    detail = abs(y - cv2.GaussianBlur(y, (0, 0), max(.82, .945 * scale)))
    step = _profile_step(scale)
    unit = max(.83, scale / step)
    tx, ty, coherence = field
    footprint = cv2.GaussianBlur(abs(bridge), (0, 0), 2.15)
    levels = []
    if step > 1:
        light = np.dstack((y * mask, bridge * mask, mask, disorder))
        axes = np.dstack((coherence * (tx * tx - ty * ty), 2. * coherence * tx * ty))
        for _ in range(step.bit_length() - 1):
            levels.append(light.shape[:2][::-1])
            detail = cv2.pyrDown(detail)
            light = cv2.pyrDown(light)
            axes = cv2.pyrDown(axes)
        y, bridge, coverage, disorder = cv2.split(light)
        denom = np.maximum(.02, coverage)
        y /= denom
        bridge /= denom
        u, v = cv2.split(axes)
    else:
        coverage = mask
        u, v = coherence * (tx * tx - ty * ty), 2. * coherence * tx * ty
    width = 2 * round(2.34 * unit) + 1
    u, v = (cv2.boxFilter(z, -1, (width, width)) for z in (u, v))
    angle = .5 * cv2.phase(u, v)
    field = np.cos(angle), np.sin(angle), cv2.magnitude(u, v)

    # Keep the native fibres and broad illumination outside the two
    # predicted bands. Normalize by hair coverage near a part or edge.
    work = np.dstack((y * coverage, bridge * coverage, coverage))

    def smooth(sigma):
        data = cv2.GaussianBlur(work, (0, 0), sigma * unit)
        return data[..., :2] / np.maximum(data[..., 2:], .02)

    fine, middle, broad = (smooth(s) for s in (.925, 2.36, 4.90))
    whole, correction = cv2.split(fine - broad)
    active = _profile_intent(field, coverage, unit, disorder, detail, whole)
    active = np.maximum(active - .004, 0.)
    left, top, w, h = cv2.boundingRect(np.uint8(active > 0.))
    if not w:
        return np.zeros_like(mask)
    # Include the longest chord and both local statistics windows.
    halo = round(34. * unit) + 3
    region = np.s_[max(0, top - halo):top + h + halo, max(0, left - halo):left + w + halo]
    # A narrow alpha hole may be smaller than a pyramid cell. Measure
    # available room in the full matte before taking a coarser sample.
    room = cv2.distanceTransform(np.uint8(mask > .28), cv2.DIST_C, 3)[::step, ::step] / step
    first = (fine[..., 0] - middle[..., 0])[region]
    bands = first, whole[region] - first
    axes = tuple(axis[region] for axis in field)
    delta = np.zeros_like(coverage)
    delta[region] = _follow_profile(axes, coverage[region], unit, bands, room[region])
    # A just-repaired crossing must not be corrected twice. Only count
    # the part of the adjustment with the same sign as the prediction.
    shared = np.clip(correction, np.minimum(delta, 0.), np.maximum(delta, 0.))
    delta = 1.25 * active * (delta - shared)
    for size in reversed(levels):
        delta = cv2.pyrUp(delta, dstsize=size)
    guard = view.smooth((mask - .59) / .38) / (1. + np.square(footprint / 1.17))
    return delta * guard


def _detached_heads(matte, frame, rect, landmarks):
    """Exclude large, disconnected hair masses away from this sitter.

    A second face may be turned away or too soft to detect. Its hair can
    still be quite confidently segmented. Keep the selected person's low
    locks even when the cheek, a scarf or a hand interrupts their outline.
    """
    unit = frame.unit
    radius = max(1, round(.011 * unit))
    dense = cv2.morphologyEx(np.uint8(matte > 149), cv2.MORPH_OPEN,
                             np.ones((2 * radius + 1,) * 2, np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dense)
    large = stats[:, cv2.CC_STAT_AREA] > max(32., .022 * unit**2)
    large[0] = False
    if np.count_nonzero(large) < 2:
        return
    x0, y0, x1, y1 = rect
    xx, yy = (p[y0:y1, x0:x1] for p in frame.grid())
    outline = np.rint(frame.local(landmarks)[_OVAL] - (x0, y0)).astype(np.int32)
    face = np.zeros_like(matte)
    cv2.fillPoly(face, [outline], 1)
    close = cv2.distanceTransform(1 - face, cv2.DIST_L2, 5) < .075 * unit
    contact = np.bincount(labels[close & (yy < .17) & (abs(xx) < .73)], minlength=n)
    rooted = large & (contact > max(4., .002 * unit**2))
    candidates = large & ~rooted & (stats[:, cv2.CC_STAT_AREA] > .08 * unit**2)
    if not rooted.any() or not candidates.any():
        return
    distance = cv2.distanceTransform(np.uint8(~rooted[labels]), cv2.DIST_L2, 5)
    outside = np.zeros(n, bool)
    for idx in np.flatnonzero(candidates):
        x, y, w, h, _ = stats[idx]
        area = np.s_[y:y+h, x:x+w]
        region = labels[area] == idx
        if distance[area][region].min() < .065 * unit:
            continue
        side = np.median(abs(xx[area][region]))
        outside[idx] = side > 1.15 or (side > .52 and np.median(yy[area][region]) < -.36)
    if not outside.any():
        return
    # Include the uncertain rim of the other head up to the midway point.
    other = cv2.distanceTransform(np.uint8(~outside[labels]), cv2.DIST_L2, 5)
    return np.uint8((other < distance) & (other < max(5., .33 * unit)))


@view.memo(capacity=8)
def _groom_exclusion(source, face, others):
    if not face or "landmarks" not in face:
        return
    d = _support(source, face, others)
    if d is not None:
        return _detached_heads(d.matte, d.frame, d.rect, face["landmarks"])


# Slider changes share the same direction and donor search. Bound these
# fields separately from the analysis masks. Never keep a document or RGB.
_SILK_BYTES = 48 * 1024 * 1024
_silk_plans = OrderedDict()
_silk_lock = RLock()


def _clear_silk():
    # In-flight renders may still hold the old dictionary.
    global _silk_plans
    with _silk_lock:
        _silk_plans = OrderedDict()


model_runtime.register_close(_clear_silk)


def _silk_search(lab, clean, target, scale):
    field = _bundle_field(clean, target, scale)
    crossing, opacity, stride, vote = _crossing_delta(clean, target, scale, field)
    bridge, chroma, protect = _bridge_crossings(
        lab, clean, target, scale, field, crossing, opacity, stride, vote)
    repaired = clean + bridge
    fine, disorder, resolved = _fibre_delta(repaired, target, scale, field)
    lock = _lock_relief(clean, target, scale, field, repaired, disorder)
    profile = _profile_delta(clean, target, scale, field, bridge, disorder)
    available = np.maximum(0., repaired + fine + lock)
    profile *= view.smooth((clean - .8) / 5.)
    profile = np.clip(profile, -.33 * available, .36 * available + .4)
    # Do not cut through a protected turn in a coarser band.
    response = bridge + fine + (1. - protect) * (lock + profile)
    return crossing, resolved, response, chroma


def _strand_search(clean, target, scale):
    fine = _luma_guide(clean, min(1.65, scale))
    return _cross_flow(clean, target, scale, *fine)


def _silk_plan(lab, clean, target, scale, reuse, strand):
    if not reuse:
        return slice(None), _silk_search(lab, clean, target, scale)

    # Earlier edits (including a scalp fill), the exact active mask
    # and the sampling scale all affect the search. Source identity
    # alone cannot distinguish two versions of an upstream edit.
    stamp = hashlib.sha256(np.ascontiguousarray(lab))
    stamp.update(np.ascontiguousarray(target))
    from . import gpu
    key = (clean.shape, scale, gpu.enabled(), stamp.digest())
    use = target > 0.
    with _silk_lock:
        cache = _silk_plans
        compact = cache.get(key)
        if compact is not None:
            cache.move_to_end(key)
            if not strand or len(compact) == 6:
                return use, compact

    if compact is None:
        compact = tuple(a[use] for a in _silk_search(lab, clean, target, scale))
    # Add the two strand fields lazily when this slider first becomes
    # active. Keep the same budget and never retain a full-resolution field.
    if strand:
        compact += tuple(a[use] for a in _strand_search(clean, target, scale))
    for a in compact:
        a.flags.writeable = False
    with _silk_lock:
        cache[key] = compact
        cache.move_to_end(key)
        while len(cache) > 24 or sum(a.nbytes for p in cache.values() for a in p) > _SILK_BYTES:
            cache.popitem(last=False)
    return use, compact


def _flow(lab,mask,scale,values,exclude=None,reuse=False,material=None,proof=False):
    """Treat a strand along the local structure tensor's tangent, never across it."""
    y=lab[...,0].copy()
    gloss=values.get("hair_lustre",0.)*.01
    silk=values.get("hair_silk",0.)*.01
    stray=values.get("hair_strand",0.)*.01
    if not (gloss or silk or stray):
        return
    delta=np.zeros_like(y)
    target = mask if exclude is None else np.where(exclude, 0., mask)
    # At fit size the temporary overlay can use the shared source profile.
    # The editable preview and export still resolve native strand detail.
    if (silk or stray) and not (proof and material is not None):
        clean = np.where(target > 0., y, 0.)
        if silk:
            use, plan = _silk_plan(lab, clean, target, scale, reuse, stray)
            crossing, resolved, response, chroma = plan[:4]
            # Both settings can clear an interruption. Reconstruct it once.
            factor = silk * resolved
            delta[use] = (1. - silk) * stray * crossing + factor * response
            lab[..., 1:][use] += factor[..., None] * chroma
        else:
            field = _bundle_field(clean, target, scale)
            crossing, _, _, _ = _crossing_delta(clean, target, scale, field)
            delta = stray * crossing
        if stray:
            amount = min(1., stray * (1.38 + silk * .16))
            if silk and reuse:
                cross, trust = plan[4:]
                delta[use] += amount * trust * (cross - delta[use])
            else:
                cross, trust = _strand_search(clean, target, scale)
                delta += amount * trust * (cross - delta)
        delta[target <= 0.] = 0.
    relief = None
    if material is not None:
        # Do not paint the source over a changed upstream exposure or
        # retouched strand. Spend only the as-yet unresolved correction.
        locks, repair, shine, source = material
        match = 1.-view.smooth((np.abs(y-source)-13.)/25.)
        if silk or stray:
            # Both estimates can describe the very same strand. Spend the
            # stronger correction once, even with both sliders at maximum.
            strand = max(stray, .35*silk)*repair
            proposed = np.where(np.abs(strand) > np.abs(silk*locks), strand, silk*locks)
            # A previous face/global pass can already have removed the
            # strand. Subtract its local residual, separating slow exposure
            # changes by a support-normalized low pass on the same grid.
            radius = max(5, round(7.*scale))
            window = (2*radius+1,)*2
            changed = y-source
            shift = cv2.blur(changed*target,window)/np.maximum(cv2.blur(target,window), .1)
            prior = 1.25*(changed-shift)
            paid = np.clip(delta+prior, np.minimum(proposed, 0.), np.maximum(proposed, 0.))
            safe = match*view.smooth((target-.52)/.40)
            safe *= view.smooth((y-1.)/7.)*view.smooth((99.-y)/12.)
            delta += safe*(proposed-paid)
        if gloss:
            relief = shine*match
    if gloss:
        delta=_lustre_delta(lab,mask,scale,gloss,delta,relief)
    lab[...,0]=np.clip(y+delta,0.,100.)


def _tile(img,mask,t,d,p,scale,exclude=None,reuse=False,material=None,proof=False):
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2Lab)
    # A pure grooming pass should add its own lightness change only.
    # Cancel OpenCV's RGB -> Lab lattice rounding in flat or protected areas.
    groom_only = not spec.active(p, ("hair_lustre", "hair_root_balance", "hair_dye_amount"))
    reference = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) if groom_only else img
    _flow(lab,mask,scale,p,exclude,reuse,material,proof)
    _recolour(lab,t,d,p,material)
    converted=cv2.cvtColor(lab,cv2.COLOR_Lab2RGB)
    if groom_only:
        converted = np.clip(img + (converted - reference), 0., 1.)
    return img+(converted-img)*mask[...,None]


def _maps(d,shape):
    h,w=shape[:2]
    m=cv2.resize(d.matte,(w,h),interpolation=cv2.INTER_LINEAR)
    t=cv2.resize(d.progress,(w,h),interpolation=cv2.INTER_LINEAR)
    return m,t


def _tile_extent(size, limit):
    """Spread the work evenly instead of trailing a narrow last strip."""
    count = (size + limit - 1) // limit
    return (size + count - 1) // count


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
    if not m.any():
        return rgb
    from .hair_structure import source_map
    needs_map = spec.active(values, ("hair_silk", "hair_strand", "hair_lustre", "hair_dye_amount"))
    shared = source_map(doc, face, others) if needs_map and hasattr(doc, "rgb") else None
    checkpoint()
    out=rgb.copy()
    groom = bool(values.get("hair_silk") or values.get("hair_strand"))
    exclude = _groom_exclusion(doc, face, others) if groom or shared is not None else None
    if exclude is not None:
        exclude = cv2.resize(exclude, m.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        if shared is not None or not spec.active(values, ("hair_lustre", "hair_root_balance", "hair_dye_amount")):
            m[exclude] = 0
            exclude = None
    # Allow for the field, ridge detector, side samples and both ends
    # of the repaired lock.
    pad = round(scale * (42 if values.get("hair_lustre") else 26)) + 4
    if groom:
        pad = max(pad, 32, round(35 * scale) + 4)
    rim = pad
    if values.get("hair_silk"):
        # Fifteen links on each side, up to four pixels per hop, plus
        # the field, crossing and lock predictors. Beyond the boundary
        # of all hair the shorter support of the local filters suffices.
        rim = max(pad, 55, round(44 * scale) + 10)
        pad = max(110, round(40 * scale) + 76)
    # Balance both dimensions for the longer tracing halo. Bound the
    # largest padded tile by the old 416 by 1152 tile at maximum scale.
    silk = bool(values.get("hair_silk"))
    reuse = silk and max(rgb.shape[:2]) <= 1800
    snap = _profile_step(scale) if silk else 1
    proof = getattr(doc, "_hair_proof", False)
    def apply(bounds):
        a, b, end_x, end_y, x0, y0, x1, y1 = bounds
        sl = np.s_[b:end_y, a:end_x]
        material = shared.tile(m.shape,(a,b,end_x,end_y)) if shared is not None else None
        edited = _tile(src[sl], m[sl].astype(np.float32) / 255.,
                       t[sl].astype(np.float32) / 255., d, values, scale,
                       None if exclude is None else exclude[sl], reuse, material, proof)
        # Only halos overlap. Workers read src and own disjoint output cores.
        out[area][y0:y1, x0:x1] = edited[y0-b:y1-b, x0-a:x1-a]

    pending = None
    for tile in _tiles(m, groom, silk, pad, rim, snap, checkpoint):
        pixels = (tile[2] - tile[0]) * (tile[3] - tile[1])
        # Two live tiles must fit the previous single padded tile budget.
        if silk and 128_000 <= pixels <= 691_200:
            if pending is None:
                pending = tile
                continue
            view.paired(lambda: apply(pending), lambda: apply(tile))
            pending = None
        else:
            apply(tile)
    if pending is not None:
        checkpoint()
        apply(pending)
    return out


def _tiles(m, groom, silk, pad, rim, snap, checkpoint):
    h, w = m.shape
    rows = _tile_extent(h, 816) if silk else 416
    for row in range(0, h, rows):
        checkpoint()
        stop = min(h, row + rows)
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
            cols = 1152
            if silk:
                extra = 2 * pad + snap - 1
                padded = min(h, stop - row + extra)
                limit = min(cols, 1_382_400 // padded - extra)
                cols = _tile_extent(right - left, limit)
            for col in range(left, right, cols):
                checkpoint()
                last = min(col + cols, right)
                x0, y0, x1, y1 = col, row, last, stop
                if groom:
                    x, y, dx, dy = cv2.boundingRect(m[row:stop, col:last])
                    if not dx:
                        continue
                    x0, y0 = col + x, row + y
                    x1, y1 = x0 + dx, y0 + dy
                a, b = max(0, x0 - pad), max(0, y0 - pad)
                end_x, end_y = min(w, x1 + pad), min(h, y1 + pad)
                if pad > rim:
                    x, y, dx, dy = cv2.boundingRect(m[b:end_y, a:end_x])
                    end_x = min(end_x, a + x + dx + rim)
                    end_y = min(end_y, b + y + dy + rim)
                    a += max(0, x - rim)
                    b += max(0, y - rim)
                # Keep the same sampling grid as a single full render.
                a -= a % snap
                b -= b % snap
                yield a, b, end_x, end_y, x0, y0, x1, y1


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
