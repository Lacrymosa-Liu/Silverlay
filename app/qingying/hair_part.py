"""Recover hair texture along a visible scalp part, without moving the hairline.

The clean source fixes a compact two-sided transfer field. Replaying that
field reads native-resolution hair from the *current* image, including any
prior lighting or colour edits. The legacy manual clone is independent.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np

from . import hair_view, model_runtime
from .hairline_auto import _frame
from .hair_view import smooth

# Eye-aligned source patch in units of the measured span of the cheeks.
_UNIT = 400.
_CX, _CY = 240, 421
_W, _H = 481, 361
_EDGE = 1280


@dataclass(frozen=True)
class _Part:
    status: str
    message: str
    field: np.ndarray | None = None
    x: int = 0
    y: int = 0
    shift: int = 0
    width: float = 0.


def _blur(a, sigma):
    return cv2.GaussianBlur(np.asarray(a, np.float32), (0, 0), sigma,
                            borderType=cv2.BORDER_REPLICATE)


def _sample(doc, frame, rgb):
    origin, axes, span, _ = frame
    u = (np.arange(_W)-_CX)/_UNIT
    v = (np.arange(_H)-_CY)/_UNIT
    coords = np.float32(origin+span*(u[None, :, None]*axes[0]+v[:, None, None]*axes[1]))
    src = cv2.remap(rgb, coords, None, cv2.INTER_LINEAR)
    sem = hair_view.segmentation_map(doc)
    sh, sw = sem.shape[:2]
    h, w = rgb.shape[:2]
    uv = coords*np.float32([(sw-1)/(w-1), (sh-1)/(h-1)])
    mask = cv2.remap(sem[..., [1, 3, 5, 0]], uv, None, cv2.INTER_LINEAR)
    return np.uint8(np.clip(np.rint(src*255.), 0., 255.)), mask


def _ridge(gray, warm, sem):
    """A narrow strip must be brighter than hair on *both* sides."""
    hair, skin, accessory, bg = cv2.split(sem)
    valid = (hair > 124) & (skin < 82) & (accessory < 67) & (bg < 63)
    valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    y, x = np.ogrid[:_H, :_W]
    valid &= (y < 275) & (y >= 16) & (np.abs(x-_CX) < 141)
    ridge = np.zeros_like(gray)
    for radius in (9, 16, 25, 36):
        band = _blur(gray, radius*.20)
        left, right = np.roll(band, radius, 1), np.roll(band, -radius, 1)
        d = (band-np.maximum(left, right))/(np.minimum(left, right)+52.)**.42
        d *= (np.roll(hair, radius, 1) > 120) & (np.roll(hair, -radius, 1) > 120)
        np.maximum(ridge, d, out=ridge)
    return np.clip(ridge/2.8, 0., 1.34)*np.clip((warm+5.)/11., .12, 1.)*valid


def _path(data, skin):
    """A monotone track ending at exposed forehead, allowing curved parts.

    Each two-row step can move up to two columns in either direction. The
    cheek-normalized scale limits this to a roughly longitudinal division.
    """
    h, w = data.shape
    energy = np.empty_like(data)
    link = np.empty((h, w), np.int16)
    penalty = np.float32([.12, .043, 0., .043, .12])[:, None]
    x = np.arange(w)
    previous = np.zeros(w+4, np.float32)
    for i in range(h):
        costs = np.stack([previous[k:k+w] for k in range(5)])-penalty
        idx = costs.argmax(0)
        energy[i] = np.maximum(0., costs[idx, x]+data[i]-.26)
        previous[2:-2] = energy[i]
        link[i] = np.clip(x+idx-2, 0, w-1)
    # An isolated specular stripe higher up the head is insufficient.
    average = cv2.boxFilter(skin.astype(np.float32)/255., -1, (21, 26), anchor=(10, 0),
                            borderType=cv2.BORDER_REPLICATE)
    below = average[np.minimum(_H-1, np.arange(0, _H, 2)+9)]
    score = energy*np.clip((below-.16)*2.25, 0., 1.)*np.clip((120-np.abs(x-_CX))/20., 0., 1.)
    score *= data > .21
    if np.max(score) < 5.:
        return None
    i, j = np.unravel_index(score.argmax(), score.shape)
    peak = float(energy[i, j])
    rows = []
    while i >= 0 and energy[i, j] > 0.:
        if data[i, j] > .23:
            rows.append((j, i*2))
        j = link[i, j]
        i -= 1
    if len(rows) < 12:
        return None
    return (*np.asarray(rows[::-1], np.int32).T, peak)


def _separated(gray, x, y, *, minimum=.12):
    """Test fine fibre direction in the moving frame of the proposed slit.

    A lit lock can have the same colour and brightness as scalp. Look for
    fibres turning away on the flanks or crossing the division. Remove the
    wider ridge first, so its own edges cannot vote for a hair direction.
    """
    profile = _blur(np.interp(np.arange(_H), y, x)[:, None], 6.5)[:, 0]
    slope = np.gradient(profile)[y, None]
    gy, gx = np.gradient(gray - _blur(gray, 2.4))

    def tensor(start, stop):
        cols = x[:, None] + np.arange(start, stop)
        a, b = gx[y[:, None], cols], gy[y[:, None], cols]
        along, across = b + slope * a, a - slope * b
        energy = a * a + b * b
        # Cap individual gradients so a single crossing strand does not
        # determine the orientation of an entire donor band.
        strength = np.sqrt(energy)
        weight = np.minimum(2., strength / (np.median(strength) + .2))
        norm = weight / ((energy + .1) * (1. + slope * slope))
        norm /= np.maximum(weight.sum(axis=1, keepdims=True), .1)
        return np.array([np.sum((along * along - across * across) * norm),
                         np.sum(2. * along * across * norm)]) / len(y)

    left, right = tensor(-42, -14), tensor(15, 43)
    middle = tensor(-9, 10)
    transverse = .5 * (left[0] + right[0])
    if middle[0] < -.25 and transverse < .1:
        return False
    if transverse < .25 and min(left @ middle, right @ middle) > .07:
        return False
    # A fringe hides the forehead anchor. Require stronger independent
    # support on either side of a candidate in the crown.
    support = np.linalg.norm(left - right) + max(0., transverse)
    if support < minimum:
        return False
    # Include the rows skipped by the dynamic path. A dark intervening
    # lock should break the transfer even if isolated ridges line up.
    rows = np.arange(y[0], y[-1] + 1)
    cols = np.rint(np.interp(rows, y, x)).astype(int)
    centre = gray[rows[:, None], cols[:, None] + np.arange(-5, 6)].mean(axis=1)
    # A row of alternating specular beads can follow an otherwise
    # plausible path. Check curvature in the along-part light profile,
    # including the skipped rows and allowing a steady light gradient.
    median = np.median(centre)
    if len(centre) >= 9:
        steps = centre[:-4] - 2. * centre[2:-2] + centre[4:]
        if np.mean(abs(steps)) > .085 * (median + 8.):
            return False
    return bool(np.percentile(centre, 5) > .50 * median)


def _validate(x, y, peak, gray, warm, red, sem):
    """Reject unpaired streaks, highlights, silver hair and uncertain strips."""
    last = int(x[-1])
    if not (90 < y[-1] < 267 and abs(last-_CX) < 110):
        return False
    if np.max(np.median(sem[y[-1]:y[-1]+25, last-12:last+13, 1], axis=1)) < 108:
        return False
    # Compare against two nearby ribbons, not a single dark sample.
    cols = x[:, None]+np.r_[np.arange(-39, -19), np.arange(20, 40)]
    rows = y[:, None]
    if np.mean(sem[rows, cols, 0] > 128) < .84:
        return False
    bands = gray[rows, cols]
    left = np.mean(bands[:, :20], axis=1)
    right = np.mean(bands[:, 20:], axis=1)
    high = np.maximum(left, right)
    center = gray[y, x]
    contrast = np.median(center-.5*(gray[y, x-30]+gray[y, x+30]))
    if np.median(high) >= 112 or contrast < 13:
        return False
    tint = np.median(warm[y, x])
    d_col = np.median(warm[y, x]-np.median(warm[rows, cols], axis=1))
    d_red = np.median(red[y, x]-np.median(red[rows, cols], axis=1))
    # A warm scalp may be red relative to both neighbouring hair masses
    # without being much warmer in R-B (for example tinted violet hair).
    # Never extend this exemption to brightly illuminated or grey fibres.
    strong = np.mean(center-high > np.maximum(6., .11*center))
    asymmetry = np.median(np.abs(left-right))
    k = np.polyfit(y, x, 1)[0]
    scatter = np.std(x-y*k)
    strict_colour = (2. < tint < 55. and 4.5 < d_col < 34. and d_red > 2.
                     and np.median(red[y, x]) > 2.)
    red_scalp = (peak > 35. and len(y) >= 30 and contrast > 28.
                 and strong > .80 and scatter < 7. and np.median(high) < 97.
                 and 3. < tint < 45. and 1.0 < d_col < 34. and d_red > 4.5
                 and np.median(red[y, x]) > 7.)
    side_light = (peak > 32. and len(y) >= 30 and contrast > 28. and strong > .76
                  and scatter < 6.5 and np.median(high) < 97.
                  and 4. < tint < 43. and 6. < d_col < 34. and d_red > 3.
                  and np.median(red[y,x]) > .5 and abs(last-_CX) > 56.)
    # Compare to the nearby visible forehead, rather than assuming a
    # fixed white balance for scalp. Amber window light can make both
    # scalp and skin exceed the absolute warm-colour threshold.
    root=np.s_[y[-1]:min(_H,y[-1]+40),max(0,last-25):min(_W,last+26)]
    reference=sem[root][...,1]>140
    warm_light=muted_scalp=False
    if not (strict_colour or red_scalp or side_light) and np.count_nonzero(reference)>=50:
        skin_l,skin_w,skin_r=[float(np.median(v[root][reference])) for v in (gray,warm,red)]
        shade=float(np.median(center))/max(skin_l,1.)
        root_geometry=(peak>34. and len(y)>=42 and strong>.75 and scatter<6.5
                       and np.median(high)<97. and contrast>20. and .30<shade<.95
                       and np.mean(sem[rows,cols,0]>128)>.92 and asymmetry<26.)
        warm_light=(root_geometry and skin_w>66. and skin_r>37.
                    and 55.<=tint<100. and .53<tint/skin_w<1.12
                    and .45<float(np.median(red[y,x]))/skin_r<1.17
                    and d_col>9. and d_red>6.)
        # In muted lighting, a real part can have little chroma contrast.
        # Require a long, bright, narrow ridge running from the crown to
        # the forehead and different orientations on either side. A
        # disconnected reflection or a streak on short hair cannot qualify.
        top=np.argmax(sem[...,0]>125,axis=0)
        start_gap=float(np.median(y[:8]-top[x[:8]]))
        gy0,gx0=np.gradient(_blur(gray,.75))
        def slope(c):
            a,b=gx0[rows,c],gy0[rows,c]
            e=np.sqrt(a*a+b*b)
            w=np.clip(e/(np.median(e)+.2),0.,2.)
            return float(np.sum(-2.*a*b*w/(a*a+b*b+.25))/max(1.e-5,float(w.sum())))
        divergence=abs(slope(cols[:,:20])-slope(cols[:,20:]))
        muted_scalp=(root_geometry and peak>39. and 2.5<tint<16. and np.median(red[y,x])>2.5
                      and d_col>-2.5 and d_red>-1. and np.median(high)<83.
                      and scatter<5.5 and asymmetry<21. and 4.<start_gap<29.
                      and np.median(top[x[:8]])>=12. and divergence>.25
                      and np.max(np.median(sem[y[-1]:y[-1]+25,last-12:last+13,1],axis=1))>180.)
    if not (strict_colour or red_scalp or side_light or warm_light or muted_scalp):
        return False
    # Require a plausible scalp-coloured continuation at the forehead.
    # Otherwise a disconnected highlight can accrue enough evidence on
    # top and follow a random flyaway the rest of the way.
    local = warm[y, x]-.5*(warm[y, x-30]+warm[y, x+30])
    root_red = red[y,x]-.5*(red[y,x-30]+red[y,x+30])
    root_colour = (local > 3.) | (red_scalp & (root_red > 3.5))
    if muted_scalp:
        root_colour |= (warm[y,x]>2.) & (red[y,x]>2.) & (center-high>10.)
    if not np.any((y >= y[-1]-16) & (center-high > 7.) & root_colour):
        return False
    # A genuine off-centre part may have one hair mass lit brightly by
    # directional daylight while the other is in shadow. Still demand a
    # ridge brighter than both flanks, long and strongly connected to skin.
    if scatter >= 12. or asymmetry >= (61. if side_light else 26.):
        return False
    # On the flanks, a bright strand parallel to the proposed part produces
    # a much stronger cross-gradient than a pair of radiating hair masses.
    gy, gx = np.gradient(gray)
    along = gy[rows, cols] + k*gx[rows, cols]
    cross = gx[rows, cols] - k*gy[rows, cols]
    if np.mean(cross**2) > 3.5*(np.mean(along**2)+.12):
        return False
    normal = peak > 14. and len(y) >= 18 and strong > .55
    short = (peak > 6. and len(y) >= 12 and strong > .85 and scatter <= 2. and
             d_col > 6. and d_red > 4. and asymmetry < 9.)
    clear = strong > .90 and d_col > 9. and d_red > 5.
    minimum = .08 if clear else .14
    # Two bright flecks in a braid can line up. Bridging a gap needs
    # stronger evidence that the flanking locks really separate.
    if np.diff(y).max() > 12:
        minimum = .32
    return bool((normal or short) and _separated(gray, x, y, minimum=minimum))


def _field(gray, warm, sem, x, y):
    """Build a tapered transfer from native hair a measured distance away."""
    offset = np.arange(-40, 41)
    line = gray[y[:, None], x[:, None]+offset]
    flanks = np.maximum(line[:, :20].mean(1), line[:, -20:].mean(1))
    outside = line <= (.5*(gray[y, x]+flanks))[:, None]
    left = np.max(np.where(outside & (offset <= 0), offset, -40), axis=1)
    right = np.min(np.where(outside & (offset >= 0), offset, 40), axis=1)
    width = float(np.clip(np.median(right-left), 6., 31.))
    shift = int(np.clip(round(1.32*width+7.), 18, 47))
    # A peak can sit on one shoulder of a part, particularly in raking
    # light. Track its two edges as well as its peak. Smooth in the vertical
    # direction to keep a single crossing strand from pinching the field.
    def profile(samples):
        return _blur(np.interp(np.arange(_H), y, samples)[:, None], 3.5)

    extent = profile(np.clip(right - left, .65 * width, 1.35 * width))
    centre = profile(x + np.clip(.35 * (left + right), -.3 * width, .3 * width))
    yy, xx = np.ogrid[:_H, :_W]
    dx = np.float32(xx) - centre
    rolloff = smooth((extent * .86 + 7. - np.abs(dx)) / (extent * .55 + 5.))
    taper = min(23., max(13., .89*width))
    rolloff *= smooth((yy-y[0]+10.)/taper)*smooth((y[-1]+13.-yy)/taper)
    hair, skin, accessory, bg = cv2.split(np.float32(sem)/255.)
    safe = (hair > .42) & (skin < .43) & (accessory < .17) & (bg < .11)
    safe = cv2.erode(safe.astype(np.uint8), np.ones((3, 3), np.uint8))
    distance = cv2.distanceTransform(safe, cv2.DIST_L2, 5)
    donor = safe & ((hair > .64) & (skin < .14))
    use = smooth(cv2.distanceTransform(donor, cv2.DIST_L2, 5)/10.)
    # End the part at the root. Keep uncertainty from bleeding onto the
    # forehead or borrowing from a pin, hand, skin, background or veil.
    mix = smooth(.5 + dx / (.58 * extent + 1.))
    base = _blur(gray, 3.8)
    refs, weights = [], []
    for direction, share in ((-1, 1.-mix), (1, mix)):
        ref = np.roll(base, -direction*shift, 1)
        valid = np.roll(use, -direction*shift, 1)
        quality = smooth((gray-ref+3.)/16.)
        weights.append((share*.94+.03)*valid*quality)
        refs.append(ref)
    total = weights[0]+weights[1]
    norm = 1./np.maximum(total, 1.e-4)
    ambient = (weights[0]*refs[0]+weights[1]*refs[1])*norm
    light = smooth((gray-ambient-1.)/np.clip(.22*gray, 8., 28.))
    # Keep neutral, strongly clipped highlights as photographed.
    shine = smooth((gray-187.)/54.)*smooth((15.-warm)/12.)
    # Bright silver strands or parallel reflections often cross a valid
    # warm scalp part. Do not clone away those detached bright filaments.
    warmth = .78 + .22*smooth((warm+5.)/13.)
    fade = smooth(distance/np.clip(width*.82, 12., 27.))
    amount = rolloff*fade*light*smooth(total/.56)*(1.-shine)*warmth
    # Tuck the two sides in more than the central slit. Keep its original
    # irregular fine roots visible even at the highest slider position.
    core = smooth(1. - np.abs(dx) / (.34 * extent + 1.8))
    amount *= 1. - .38 * core
    alpha = np.stack([w*norm*amount for w in weights], axis=-1).astype(np.float32)
    alpha = _blur(alpha, 1.45)*safe[..., None]
    # A bun, an isolated reflection or a strand crossing the apex should
    # not inherit the fill field of the part underneath.
    foreground = np.uint8(alpha.sum(2) > .105)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if n <= 1:
        return _Part("limited", "发缝附近可借用的发束不足，已保留原图")
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    support = np.float32(labels == k)
    if stats[k, cv2.CC_STAT_TOP]+stats[k, cv2.CC_STAT_HEIGHT] < y[-1]-39:
        return _Part("limited", "没有与发根连通的发缝，已保留原图")
    alpha *= smooth(_blur(support, 2.5)/.52)[..., None]
    # A patch of clipped shadows contains no usable fibre detail.
    # Limit each side separately after checking the geometry so a
    # black donor cannot erase the original root texture.
    clipped = _blur(smooth((12. - gray) / 10.), 3.8)
    for i, direction in enumerate((-1, 1)):
        dark = np.roll(clipped, -direction * shift, 1)
        alpha[..., i] *= 1. - .45 * dark * dark
    alpha[alpha < .002] = 0.
    rows, cols = np.nonzero(alpha.sum(2) > 0.)
    if not len(rows) or alpha.sum() < 40.:
        return _Part("limited", "发缝附近可借用的发束不足，已保留原图")
    x0, x1 = max(0, int(cols.min())-2), int(cols.max())+3
    y0, y1 = max(0, int(rows.min())-2), int(rows.max())+3
    field = alpha[y0:y1, x0:x1].copy()
    field.flags.writeable = False
    return _Part("ok", "已定位发缝，将借用两侧发束", field, x0, y0, shift, width)


def _crown_path(gray, warm, red, sem, ridge):
    """Follow a short crown scalp part even when fringe hides its lower end.

    Require dark hair on both flanks and a warm narrow ridge starting at
    the photographed crown. A specular streak on a long lock is not scalp.
    """
    hair = sem[..., 0]
    top = np.argmax(hair > 125, axis=0)
    y, x = np.ogrid[:_H, :_W]
    flank_l = _blur(gray, 3.5)
    l, r = np.roll(flank_l, 32, 1), np.roll(flank_l, -32, 1)
    warmth = warm - .5*(np.roll(warm, 32, 1)+np.roll(warm, -32, 1))
    redness = red - .5*(np.roll(red, 32, 1)+np.roll(red, -32, 1))
    score = ridge * smooth((gray-np.maximum(l,r)-6.)/15.)
    score *= smooth((warmth-2.)/9.)*smooth((redness-.8)/5.)
    score *= ((y-top[None,:] > 8) & (y-top[None,:] < 105)
              & (y < 160) & (abs(x-_CX) < 90) & (np.maximum(l,r) < 100))
    # Search local contiguous ridges rather than following a fringe highlight
    # all the way down to the forehead.
    valid = np.uint8(score > .23)
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((5,3),np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(valid)
    paths = []
    for i in range(1,n):
        a,b,w,h,area = stats[i]
        if h < 21 or h > 97 or w > 65 or area < 70:
            continue
        ys, xs = [], []
        for row in range(b,b+h):
            weights=score[row]* (labels[row] == i)
            if weights.max() < .22:
                continue
            ys.append(row); xs.append(int(np.argmax(weights)))
        if len(ys) < 21 or len(ys) < .73 * h:
            continue
        yy=np.asarray(ys); xx=np.asarray(xs)
        if float(np.median(yy[:8]-top[xx[:8]])) > 55 or top[xx[0]] < 12:
            continue
        if np.median(gray[yy,xx]) > 125 or np.median(warmth[yy,xx]) < 5.:
            continue
        # Radiating crown hairs have changing local directions. Uniform
        # parallel reflective ribbons fail this check.
        gy,gx=np.gradient(_blur(gray, .75))
        left_cols=xx[:,None]+np.arange(-39,-18)[None,:]
        right_cols=xx[:,None]+np.arange(18,39)[None,:]
        if np.mean(hair[yy[:,None],left_cols]>120)<.9 or np.mean(hair[yy[:,None],right_cols]>120)<.9:
            continue
        ratio=[]
        for cols in (left_cols,right_cols):
            dx,dy=gx[yy[:,None],cols],gy[yy[:,None],cols]
            ratio.append(np.mean(dx**2)/(np.mean(dy**2)+.1))
        if min(ratio)<.16 or max(ratio)>6.:
            continue
        if np.std(np.diff(xx.astype(np.float32))) > 5.:
            continue
        bright = np.mean(gray[yy,xx] - np.maximum(l[yy,xx], r[yy,xx]) > 9.)
        # A compact, high-confidence crest can lose its first rows to
        # compression. Keep the minimum evidence for shorter candidates.
        if bright < .65 or (len(yy) < 25 and (bright < .90 or area < 9 * h)):
            continue
        if _separated(gray, xx, yy, minimum=.40):
            paths.append((float(score[yy,xx].sum()),xx,yy))
    if not paths:
        return None
    _,xx,yy=max(paths,key=lambda p:p[0])
    return xx,yy


def _rooted_path(gray, warm, red, sem, ridge):
    """Find a second, skin-coloured division when a reflection won the search."""
    yy, xx = np.ogrid[:_H, :_W]
    forehead = (sem[..., 1] > 160) & (abs(xx - _CX) < 130) & (yy < 335)
    if np.count_nonzero(forehead) < 100:
        return
    light, amber, blush = (np.median(v[forehead]) for v in (gray, warm, red))
    if min(light, amber, blush) < 1.:
        return
    # Estimate the forehead colour at the exposure of each candidate.
    # A bright white band on warm hair has low chroma relative to its light.
    balance = np.clip(amber / blush, .8, 2.3)
    hue = .5 * (warm + balance * red)
    expected = .5 * (amber + balance * blush) * gray / light
    shade = smooth((hue - .20 * expected + 1.) / (.40 * expected + 3.))
    shade *= smooth((red - .15 * warm + 1.) / (.29 * np.maximum(warm, 0.) + 4.))
    colour = warm + red
    near = _blur(colour, 2.8)
    excess = colour - .5 * (np.roll(near, 30, 1) + np.roll(near, -30, 1))
    material = shade * (.35 + .65 * smooth((excess + 1.) / 12.))
    evidence = ridge * (.12 + .88 * material)
    path = _path(evidence[::2], sem[..., 1])
    if path is None:
        return
    found = _rooted_segment(path, gray, warm, red, sem, evidence)
    if found is not None:
        return found
    # A long hot lock can still outrank the true part. Retry only where
    # several rows support a redder, warm opening matching the forehead.
    hue_match = (amber * warm + blush * red) / (np.hypot(amber, blush) * np.hypot(warm, red) + .01)
    support = smooth((hue_match - .92) / .063) * smooth((excess - 2.) / 14.)
    support *= smooth((red - .20 * warm - .8) / 5.)
    if np.count_nonzero(np.max(evidence * support, axis=1) > .60) < 42:
        return
    evidence *= .40 + .60 * support
    path = _path(evidence[::2], sem[..., 1])
    if path is not None and path[2] >= 18.:
        return _rooted_segment(path, gray, warm, red, sem, evidence, strict_hue=True)


def _rooted_segment(path, gray, warm, red, sem, evidence, *, strict_hue=False):
    """Verify a connected forehead segment and its two donor bands."""
    yy, xx = np.ogrid[:_H, :_W]
    x, y, peak = path
    # A specular fleck at the skin boundary can be separated from a real
    # division by a lock. Drop that fleck and test the remaining endpoint.
    breaks = np.flatnonzero(np.diff(y) > 12) + 1
    if len(breaks) and len(y) - breaks[-1] <= 4:
        x, y = x[:breaks[-1]], y[:breaks[-1]]
        breaks = breaks[:-1]
    if len(breaks):
        # Validate only the contiguous piece reaching the forehead. Never
        # let a disconnected bright lock raise the score of that piece.
        x, y = x[breaks[-1]:], y[breaks[-1]:]
        peak = min(peak, float(np.sum(evidence[y, x] - .26)))
    if strict_hue:
        near = gray[y[:, None], x[:, None] + np.arange(-5, 6)].mean(axis=1)
        # Re-evaluate the connected section at the forehead. A dark
        # lock above it can truncate the available transfer.
        low = np.flatnonzero(near < .58 * np.median(near))
        if len(low):
            start = low[-1] + 1
            if start > .40 * len(y):
                return
            x, y = x[start:], y[start:]
            peak = min(peak, float(np.sum(evidence[y, x] - .26)))
    if len(y) < 18 or peak < 8. or not 90 < y[-1] < 267 or abs(x[-1] - _CX) >= 110:
        return
    scatter = np.std(x - np.polyfit(y, x, 1)[0] * y)
    if scatter >= 7.:
        # A long part may have a single turn. Do not substitute the
        # fitted curve for the actual photographed slit.
        if len(y) < 32 or scatter >= 11.:
            return
        curve = np.polyval(np.polyfit(y, x, 2), y)
        if np.std(x - curve) >= 4.:
            return
    # A secondary path needs its own evidence. Reject glints embedded in
    # lighter locks, exposed skin without donors, and disconnected ridges.
    region = ((sem[..., 0] > 155) & (abs(xx - np.median(x)) < 115)
              & (yy >= y[0]) & (yy <= y[-1]))
    if not region.any() or np.median(gray[y, x]) < np.percentile(gray[region], 85):
        return
    rows = y[:, None]
    cols = x[:, None] + np.r_[np.arange(-40, -20), np.arange(20, 40)]
    if np.mean(sem[rows, cols, 0] > 125) < .90:
        return
    flanks = gray[rows, cols]
    left, right = flanks[:, :20].mean(1), flanks[:, 20:].mean(1)
    high = np.maximum(left, right)
    contrast = gray[y, x] - high
    strong = np.mean(contrast > np.maximum(6., .11 * gray[y, x]))
    if np.median(high) >= 102. or np.median(contrast) < 10. or strong < .50:
        return
    root = np.s_[y[-1]:y[-1] + 76, x[-1] - 32:x[-1] + 33]
    skin = sem[root][..., 1] > 165
    if not np.any(skin[:52].sum(axis=1) > 12):
        return
    ref = np.array([np.median(v[root][skin]) for v in (gray, warm, red)])
    track = np.array([np.median(v[y, x]) for v in (gray, warm, red)])
    # The strip can be in shadow or partly covered by dyed hair. Its hue
    # must agree with the adjacent forehead and differ from both flanks.
    chroma = np.linalg.norm(track[1:])
    skin_chroma = np.linalg.norm(ref[1:])
    similarity = np.dot(track[1:], ref[1:]) / max(chroma * skin_chroma, .1)
    if similarity < .97 or not .18 * ref[0] < track[0] < .86 * ref[0]:
        return
    surrounding = np.median(np.hypot(warm[rows, cols], red[rows, cols]))
    if chroma > 1.45 * max(skin_chroma, surrounding):
        return
    dw, dr = (v[y, x] - np.median(v[rows, cols], axis=1) for v in (warm, red))
    minimum = .20
    if scatter >= 7. or strong < .60 or strict_hue:
        # On a long bend a bright neighbour can exceed the scalp in a
        # few rows. Require row-wise agreement with the nearby forehead.
        w, r = warm[y, x], red[y, x]
        same = (w * ref[1] + r * ref[2]) > .97 * skin_chroma * np.hypot(w, r)
        if len(y) < 24 or peak < 18. or np.mean(same & (dw + dr > 9.) & (dr > 2.5)) < .90:
            return
        minimum = .17
    if strict_hue:
        # Darker hair must be present on both flanks. A broad scalp
        # gradient also gets warmer as the forehead approaches.
        n = len(y) // 3
        v = np.stack((left, right, gray[y, x]))
        trend = np.median(v[:, -n:], axis=1) - np.median(v[:, :n], axis=1)
        if np.min(trend) > .25 * np.median(v[2]):
            return
    dw, dr = np.median(dw), np.median(dr)
    if dw + dr > 4. and dr > .5 and _separated(gray, x, y, minimum=minimum):
        return x, y


def _forehead_contact(gray, warm, red, sem, layer, region, intensity):
    """Distinguish a widening, illuminated root from an isolated hot spot."""
    peak = np.unravel_index(np.argmax(intensity * region), region.shape)
    rows = np.where(region)[0]
    if peak[0] < np.percentile(rows, 75):
        return False
    y, x = layer.y + peak[0], layer.x + peak[1]
    window = np.s_[y:y+39, max(0, x-7):x+8]
    skin = sem[window][..., 1]
    end = np.flatnonzero(np.median(skin, axis=1) > 130)
    if not len(end) or end[0] > 24:
        return False
    profile = np.array([np.median(a[window], axis=1) for a in (gray, warm, red)])
    near = profile[:, :end[0]+1]
    if near[0].min() < .86 * near[0, 0] or near[0, -1] < .98 * near[0, 0]:
        return False
    root = np.median(near[1:], axis=1)
    face = np.median(profile[1:, end[0]:], axis=1)
    if min(root) < 7. or min(face) < 4.:
        return False
    cosine = (face @ root) / (np.linalg.norm(face) * np.linalg.norm(root))
    return bool(cosine > .97)


def _fit(rgb, sem):
    a = np.float32(rgb)
    gray = _blur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 1.45)
    warm = _blur(a[..., 0]-a[..., 2], 1.85)
    red = _blur(a[..., 0]-a[..., 1], 1.5)
    ridge = _ridge(gray, warm, sem)
    path = _path(ridge[::2], sem[..., 1])
    if path is not None and _validate(*path, gray, warm, red, sem):
        layer = _field(gray, warm, sem, *path[:2])
    else:
        alternate = _rooted_path(gray, warm, red, sem, ridge) if path is not None else None
        if alternate is None:
            alternate = _crown_path(gray, warm, red, sem, ridge)
        if alternate is None:
            return _Part("uncertain" if path is not None else "no_part", "发缝与亮发束难以区分，已保留原图")
        layer = _field(gray, warm, sem, *alternate)
    if layer.field is not None:
        # A row of narrow silver strands can simulate exposed scalp in a
        # low-resolution map. Reject fields dominated by such aligned ridges.
        x, y = layer.x, layer.y
        h, w = layer.field.shape[:2]
        patch = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)[y:y+h, x:x+w]
        region = layer.field.sum(2) > .24
        if region.any():
            # A concentrated patch of hard light through leaves can fall
            # on the genuine part. A clone would break that light pattern.
            intensity = _blur(patch, 3.8)
            hot = float(np.max(intensity[region]))
            root = _forehead_contact(gray, warm, red, sem, layer, region, intensity)
            if not root and hot > 170. and hot-np.median(patch[region]) > 80.:
                return _Part("reflection", "发缝有强反光或局部光斑，已保留原图")
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            peaks = cv2.morphologyEx(patch, cv2.MORPH_TOPHAT, kernel)
            fy, fx = np.gradient(_blur(patch, .72))
            if root:
                # Separate silver filaments from the broad gradient of the root.
                ty, tx = np.gradient(_blur(patch, 2.6))
                fx -= tx
                fy -= ty
            if (np.mean(peaks[region] > 13.) > .18 and
                    np.mean(fx[region]**2) > 1.60*np.mean(fy[region]**2)):
                return _Part("reflection", "发束中有成排的亮丝，已保留原图")
    return layer


def _bounds(part, frame, *, donor=False):
    h, w = part.field.shape[:2]
    x, y = part.x-_CX, part.y-_CY
    d = part.shift if donor else 0
    corners = np.array([(i, j) for i in (x-d, x+w+d) for j in (y, y+h)])
    origin, axes, span, _ = frame
    points = origin+(corners @ axes)*(span/_UNIT)
    pad = 4. if donor else 2.
    lo = np.floor(points.min(0)-pad).astype(int)
    hi = np.ceil(points.max(0)+pad+1.).astype(int)
    return tuple(map(int, (*lo, *hi)))


@hair_view.memo(20)
def _detect(source, face, others=()):
    rgb = model_runtime.analysis_image(source, _EDGE)
    h, w = rgb.shape[:2]
    frame = _frame(face, w, h)
    if frame is None or frame[2] < 100.:
        return _Part("small", "人物太小，无法确认发缝")
    if abs(frame[3][1, 0]) > .25 or frame[1][0, 0] < .5:
        return _Part("pose", "侧转或倾斜过大，无法确认发缝")
    part = _fit(*_sample(source, frame, rgb))
    if part.field is None:
        return part
    # A hand on the crown can look like a narrow patch of scalp. The same
    # immutable source is shared by portrait protection and the hair panel.
    from .hand_masks import detect
    x0, y0, x1, y1 = _bounds(part, frame, donor=True)
    for hand in detect(source):
        xy = np.asarray(hand)*[w-1, h-1]
        a, b = xy.min(0)-frame[2]*.04
        c, d = xy.max(0)+frame[2]*.04
        if x0 < c and y0 < d and x1 > a and y1 > b:
            return _Part("hand", "发缝附近有手部遮挡，已保留原图")
    return part


def close():
    _detect.clear()


def _plan(doc, face, others):
    if doc is None or not face:
        return _Part("no_face", "请先选择人物")
    source = hair_view.original(doc)
    frame = _frame(face, source.width, source.height)
    if not frame:
        return _Part("no_face", "缺少可靠的面部定位")
    try:
        part = _detect(source, face)
    except (OSError, ImportError, RuntimeError, ValueError, cv2.error):
        return _Part("unavailable", "本地分割或遮挡检测不可用，已保留原图")
    if part.field is None:
        return part
    x0, y0, x1, y1 = _bounds(part, frame, donor=True)
    w, h = source.width, source.height
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return _Part("cropped", "发缝太靠近画面边缘，已保留原图")
    if source.alpha is not None and not (np.min(source.alpha[y0:y1, x0:x1]) >= 1.):
        return _Part("alpha", "发缝或附近发束有透明边界，已保留原图")
    for person in others or ():
        box = person.get("bbox") if isinstance(person, dict) else None
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return _Part("overlap", "其他人物边界不明确，已保留原图")
        x, y, bw, bh = map(float, box)
        if ((x-.16*bw)*w < x1 and (x+1.16*bw)*w > x0 and
                (y-.47*bh)*h < y1 and (y+1.08*bh)*h > y0):
            return _Part("overlap", "发缝靠近另一位人物，已保留原图")
    if doc is not source:
        frame = _frame(face, doc.width, doc.height)
        if frame is None:
            return _Part("small", "当前预览太小，无法显示发缝")
        x0, y0, x1, y1 = _bounds(part, frame, donor=True)
        if min(x0, y0) < 0 or x1 > doc.width or y1 > doc.height:
            return _Part("cropped", "发缝太靠近预览边缘，已保留原图")
        if doc.alpha is not None and not (np.min(doc.alpha[y0:y1, x0:x1]) >= .999999):
            return _Part("alpha", "发缝预览区域有透明边界，已保留原图")
    return part


def inspect(doc, face, others=()):
    """Report whether a sufficiently long and visible scalp part was found."""
    part = _plan(doc, face, others)
    result = {"status":part.status, "message":part.message}
    if part.field is not None:
        frame = _frame(face, doc.width, doc.height)
        x, y, right, bottom = _bounds(part, frame)
        result.update(bbox=[x/doc.width, y/doc.height, (right-x)/doc.width, (bottom-y)/doc.height],
                      width_px=round(part.width*frame[2]/_UNIT, 3))
    return result


def _weights(part, frame, box, grid=None):
    x0, y0, x1, y1 = box
    origin, axes, span, _ = frame
    yy, xx = np.ogrid[y0:y1, x0:x1] if grid is None else grid
    u = np.float32(xx)-np.float32(origin[0])
    v = np.float32(yy)-np.float32(origin[1])
    ax, ay = np.float32(axes*(_UNIT/span))
    mx = u*ax[0]+v*ax[1]+(_CX-part.x)
    my = u*ay[0]+v*ay[1]+(_CY-part.y)
    return cv2.remap(part.field, mx, my, cv2.INTER_LINEAR)


def crown_support(source, face, others, frame, rect):
    """Project the verified two-sided scalp path on the shared head grid.

    Use the same donor, hand and neighbour checks as the fill slider. A
    bright ribbon alone is never proof of a visible part.
    """
    part = _plan(source, face, others)
    if part.field is None:
        return None
    a, b, r, end = frame.bounds
    sx, sy = frame.width/(r-a), frame.height/(end-b)
    geometry = _frame(face, source.width, source.height)
    if geometry is None:
        return None
    x, y, right, bottom = rect
    lo, top, hi, base = _bounds(part, geometry)
    lo, top = max(x, int((lo-a)*sx)), max(y, int((top-b)*sy))
    hi, base = min(right, int(np.ceil((hi-a)*sx))), min(bottom, int(np.ceil((base-b)*sy)))
    if hi <= lo or base <= top:
        return None
    # Invert the actual photo resize, including the half-pixel offset.
    yy, xx = np.ogrid[top:base, lo:hi]
    grid = (yy+.5)/sy+b-.5, (xx+.5)/sx+a-.5
    coverage = np.zeros((bottom-y, right-x), np.float32)
    weights = _weights(part, geometry, (lo, top, hi, base), grid)
    coverage[top-y:base-y, lo-x:hi-x] = np.minimum(1., weights.sum(axis=2))
    return coverage


def _translate(image, box, shift):
    """Read only the translated tile, even if the full photo exceeds 32K."""
    x0, y0, x1, y1 = box
    dx, dy = shift
    a, b = int(np.floor(dx)), int(np.floor(dy))
    src = image[y0+b:y1+b+1, x0+a:x1+a+1]
    m = np.float32([[1., 0., dx-a], [0., 1., dy-b]])
    return cv2.warpAffine(src, m, (x1-x0, y1-y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _guard(source, box, span):
    """Keep native single-strand detail and clipped reflections intact."""
    x0, y0, x1, y1 = box
    radius = int(np.clip(round(span*.003), 1, 9))
    sigma = min(2.5, max(.94, span*.002))
    halo = 2*radius+int(np.ceil(5*sigma))
    x, y = max(0, x0-halo), max(0, y0-halo)
    patch = source[y:y1+halo, x:x1+halo]
    local = np.s_[y0-y:y1-y, x0-x:x1-x]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    light = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    bright = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, kernel)
    red, green, blue = cv2.split(patch)
    neutral = smooth((.095-(red-blue))/.065)*smooth((.06-(red-green))/.04)
    white = neutral*smooth((bright-.042)/.085)*smooth((light-.22)/.27)
    shine = smooth((light-.79)/.16)
    # Feather the protection itself. Per-pixel cut-outs around a clipped
    # highlight can look like detached white specks at maximum strength.
    keep = np.maximum(shine, .63*white)
    keep = np.maximum(keep, .29*smooth((dark-.06)/.12))
    return 1.-_blur(keep, sigma)[local]


def apply(doc, rgb, face, strength, others=(), checkpoint=None):
    """Fill the detected part with hair from this person's adjacent strands."""
    if (isinstance(strength, (bool, np.bool_)) or not isinstance(strength, Real)
            or not 0. <= float(strength) <= 100.):
        raise ValueError("发缝填充强度应在 0 到 100 之间")
    source = np.asarray(rgb, dtype=np.float32)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("发缝填充需要 RGB 图像")
    if not strength or doc is None or not face:
        return source
    if checkpoint is not None:
        checkpoint()
    part = _plan(doc, face, others)
    if checkpoint is not None:
        checkpoint()
    if part.field is None:
        return source
    h, w = source.shape[:2]
    frame = _frame(face, w, h)
    if not frame:
        return source
    x0, y0, x1, y1 = _bounds(part, frame)
    delta = np.float32(frame[1][0]*(part.shift*frame[2]/_UNIT))
    # Every 2x2 donor neighbourhood must lie inside the same opaque area.
    mx, my = np.ceil(np.abs(delta)).astype(int)+1
    if x0 < mx or y0 < my or x1+mx > w or y1+my > h:
        return source
    amount = np.float32(.84*float(strength)*.01)
    result = None
    for y in range(y0, y1, 256):
        for x in range(x0, x1, 1536):
            if checkpoint is not None:
                checkpoint()
            r, b = min(x+1536, x1), min(y+256, y1)
            box = x, y, r, b
            weights = _weights(part, frame, box)
            if not weights.any():
                continue
            base = source[y:b, x:r]
            tile = base.copy()
            protection = _guard(source, box, frame[2])
            for j, sign in enumerate((-1, 1)):
                donor = _translate(source, box, delta*sign)
                # Keep dark strands crossing the part. Normalise by the
                # current contrast so grading cannot reverse the correction.
                diff = base-donor
                gate = smooth(cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)*60.)
                tile -= diff*(weights[..., j]*gate*protection*amount)[..., None]
            if result is None:
                result = source.copy()
            result[y:b, x:r] = tile
    return result if result is not None else source
