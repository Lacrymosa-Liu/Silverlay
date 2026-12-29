"""Photographed eye and eyebrow finishing in a local, eye-aligned frame.

Open-eye and frame checks run on ungraded display RGB. The output is always
an adjustment to photographed pixels, never a generated eyelash or iris.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .skin_guard import ramp

# Pairs of corners ordered by screen x on an upright face. The midpoint
# defines the origin for sampling the eye and checking the surrounding rim.
_CORNERS = ((33,133),(362,263))
_LIDS = ((159,145),(386,374))


def _basis(points, index):
    first,second = _CORNERS[index]
    length = float(np.linalg.norm(points[second]-points[first]))
    across = (points[second]-points[first])/max(1.,length)
    down = np.asarray([-across[1],across[0]],np.float32)
    if (points[152]-points[10]) @ down < 0:
        down *= -1.
    origin = (points[second]+points[first])*.5
    return origin,across,down,length


def _frame_risk(rgb, origin, across, down, width):
    """Long coherent dark rims below the lid imply glasses or obstruction."""
    step = width/64.
    transform = np.column_stack([across*step,down*step,origin-(70*across+64*down)*step])
    tile = cv2.warpAffine(rgb,transform,(140,149),flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    light = cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
    envelope = cv2.morphologyEx(light,cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT,(1,28)))
    shadow = (envelope-light)/(.11+envelope)
    core = ((light<.28)&(shadow>.28)) | ((light<.17)&(shadow>.18))
    neutral = np.ptp(tile,axis=2)<.15
    dark = core & (neutral | (shadow>.58))
    coverage = dark[79:145,20:120].any(axis=0).mean()
    solid = (dark[79:145,16:124].sum(axis=0)>3).mean()
    return float(ramp(.46*coverage+.54*solid,.20,.665))


@lru_cache(maxsize=6)
def _arc_indices(start, stop, half_width, min_bend, max_bend):
    """Sparse parabolic arcs on a standardized, roll-aligned pair of eyes."""
    x = np.arange(-half_width, half_width+1, 2, dtype=np.float32)
    centers = np.arange(start, stop+1, 2, dtype=np.float32)
    tilt, bend = np.meshgrid(np.linspace(-.36, .36, 7), np.linspace(min_bend, max_bend, 5))
    y = centers[:, None, None]+tilt.ravel()[None, :, None]*x-bend.ravel()[None, :, None]*(x*x)
    return np.rint(y).astype(np.int32), x.astype(np.int32), centers


def _rimless_risk(tile, distance):
    """Catch a thin reflective bridge with a shadow under each nose pad.

    Measure only the centre of the existing 332 x 210 aligned eye crop.
    The two outer glints must be near the same height as the centre. The
    paired pad shadows must run underneath them. A bright nose or brow line
    alone is insufficient. See docs/GEOMETRY_AUDIT.md for the review set.
    """
    if distance < 45.:
        return 0.
    crop = np.ascontiguousarray(tile[20:141, 112:220])
    light = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (5, 5), .6)
    normal = .35 + cv2.GaussianBlur(light, (0, 0), 4.8)
    glint, pads = np.zeros_like(light), np.zeros_like(light)
    for r, weight in ((2, 1.), (4, .9), (6, .6)):
        crest = light[r:-r] - np.maximum(light[:-2*r], light[2*r:])
        np.maximum(glint[r:-r], crest*weight, out=glint[r:-r])
        valley = np.minimum(light[:, :-2*r], light[:, 2*r:]) - light[:, r:-r]
        np.maximum(pads[:, r:-r], valley*weight, out=pads[:, r:-r])

    glint = np.clip((glint/normal - .018)/.080, 0., 1.)
    glint = cv2.dilate(glint, np.ones((5, 1), np.uint8))
    bridge = glint[21:80, 40:69].mean(axis=1)
    k = int(bridge.argmax())
    center = float(bridge[k])
    if center < .30:
        return 0.
    at = k + 21
    left = float(glint[at-10:at+11, 17:36].mean(axis=1).max())
    right = float(glint[at-10:at+11, 69:88].mean(axis=1).max())
    if min(left, right) < .26:
        return 0.

    pads = np.clip((pads/normal - .018)/.080, 0., 1.)
    pads = cv2.dilate(pads, np.ones((1, 3), np.uint8))
    support = cv2.boxFilter(pads, -1, (2, 12), normalize=True)
    a = float(support[at+8:at+29, 15:42].max())
    b = float(support[at+8:at+29, 65:94].max())
    if min(a, b) > .33 and max(a, b) > .53:
        return min(.90, .68 + .22*min(center, left, right, a, b))
    return 0.


def _peak_arc(strength, center, template):
    ys, xs, centers = _arc_indices(*template)
    scores = strength[ys, xs+center].mean(axis=2)
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    return float(scores[i, j]), float(centers[i])


def _dark_lens_risk(light, distance):
    """Two broad shadow panels with a lighter bridge and lower cheeks.

    Blurry opaque lenses can have no detectable rim. Require continuous
    coverage across both eye sockets, well beyond the lids. Compare with
    nearby light on the same face, independently on the two sides.
    """
    if distance < 32.:
        return 0.
    bridge = light[92:152, 154:178].mean()
    for x in (93, 239):
        panel = light[58:111, x-42:x+42]
        cheek = light[150:190, x-32:x+32].mean()
        if panel.mean() + .025 > .75 * bridge or (panel < .68 * cheek).mean() < .85:
            return 0.
    return .85


def _fine_frame_risk(response, distance):
    """Match weak rims using the bridge, both temples and the lower arcs.

    The strongest bridge can lie above the two pupils on a straight bar.
    Semi-rimless glasses can have little lower edge, but still show the
    two arms at eye height. Look for these paths as a pair. Limit each
    pixel's contribution so isolated lashes or glints cannot carry an arc.
    """
    if distance < 32.:
        return 0.
    strength = np.minimum(response, .09)

    bridge, height = _peak_arc(strength, 166, (17, 105, 18, -.008, .008))
    # Horizontal ripples, scans or patterned shadows can trace every arc.
    # Require a crossing that stands out from the rest of the nasal strip.
    if bridge < .04 or bridge < 1.5 * strength[14:117, 149:184].mean():
        return 0.
    lower = (106, 178, 34, 0., .016)
    a, ya = _peak_arc(strength, 93, lower)
    b, yb = _peak_arc(strength, 239, lower)
    aligned = min(ya, yb) >= 112 and abs(ya-yb) <= 24 and min(ya, yb)-height > 25.
    if bridge > .06 and aligned and min(a, b) > .045:
        return .86
    if not 48. <= height <= 94.:
        return 0.
    temple = (52, 100, 12, -.009, .009)
    s, ys = _peak_arc(strength, 15, temple)
    t, yt = _peak_arc(strength, 317, temple)
    if min(s, t) < .035 or max(abs(ys-height), abs(yt-height)) > 23.:
        return 0.
    if bridge > .065 or (aligned and min(a, b) > .018):
        return .78
    return 0.


def _paired_frame_risk(rgb, points, *, allow_rimless=True):
    """Find a nose bridge supported by the two rims, dark *or* reflective.

    A transparent lower frame may disappear completely against skin. A pair of
    matching upper curves can also support the bridge, provided both curves
    lie distinctly above the lids. Eyelashes or a single wrinkle cannot veto
    the entire portrait on their own.
    """
    left, right = ((points[a]+points[b])*.5 for a, b in _CORNERS)
    distance = float(np.linalg.norm(right-left))
    if distance < 22.:
        return 0.
    across = (right-left)/distance
    down = np.array([-across[1], across[0]], np.float32)
    if (points[152]-points[10]) @ down < 0:
        down *= -1.
    scale = distance/145.
    offset = .5*(left+right)-(166.*across+76.*down)*scale
    matrix = np.column_stack((scale*across, scale*down, offset))
    tile = cv2.warpAffine(rgb, matrix, (332, 210), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    light = cv2.GaussianBlur(cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY), (5, 5), .8)
    response = np.zeros_like(light)
    for r, weight in ((3, 1.), (6, .94), (10, .70)):
        up, center, below = light[:-2*r], light[r:-r], light[2*r:]
        trough = np.minimum(up, below)-center
        crest = center-np.maximum(up, below)
        np.maximum(response[r:-r], np.maximum(trough, crest)*weight, out=response[r:-r])
    response /= .35+cv2.GaussianBlur(light, (0, 0), 4.8)
    # Tolerate a single pixel of registration error, not arbitrary isolated peaks.
    response = cv2.dilate(response, np.ones((3, 1), np.uint8))
    support = np.clip((response-.023)/.088, 0., 1.)

    def fallback(*, allow_arcs=True):
        if not allow_rimless:
            return 0.
        return (_rimless_risk(tile, distance) or _dark_lens_risk(light, distance)
                or (_fine_frame_risk(response, distance) if allow_arcs else 0.))

    # Repeating horizontal bands can support every possible lower arc.
    # A real frame occupies only a few rows across *both* cheek windows.
    # Leave the independent rimless and broad-lens checks available.
    a, b = ((response[106:178, x-34:x+34] > .036).mean(axis=1) for x in (93, 239))
    if (np.minimum(a, b) > .70).mean() > .50:
        return fallback(allow_arcs=False)

    bridge, y = _peak_arc(support, 166, (49, 105, 14, -.008, .008))
    if bridge <= .38:
        return fallback()
    lower = (109, 187, 32, 0., .016)
    a, ya = _peak_arc(support, 93, lower)
    b, yb = _peak_arc(support, 239, lower)
    if min(a, b) > .52 and max(a, b) > .67 and abs(ya-yb) < 26 and min(ya, yb) > 113:
        return min(1., .55+.45*min(a, b, bridge))
    if bridge <= .47:
        return fallback()
    upper = (26, 71, 36, -.013, .002)
    a, ya = _peak_arc(support, 93, upper)
    b, yb = _peak_arc(support, 239, upper)
    if (min(a, b) > .66 and max(a, b) > .80 and abs(ya-yb) < 14 and max(ya, yb) < 63
            and 11. < y-.5*(ya+yb) < 49.):
        return min(1., .55+.45*min(a, b, bridge))
    return fallback()


def exposed_eye_clear(rgb, points, index):
    """Independent geometry check on an exposed eye beside a known covering.

    Keep the original paired cosmetic decision intact. A local pass must
    satisfy the bridge check even if the opposite rim looked fully blocked.
    """
    center, across, down, width = _basis(points, index)
    span = float(np.linalg.norm(points[234] - points[454]))
    upper, lower = _LIDS[index]
    if width < 18. or not .13 * span < width < .285 * span:
        return False
    opening = float((points[lower] - points[upper]) @ down) / width
    if not .18 < opening < .55:
        return False
    ring = points[468 + index * 5:473 + index * 5]
    if len(ring) != 5:
        return False
    offset = (ring[0] - center) / width
    radii = np.linalg.norm(ring[1:] - ring[0], axis=1) / width
    if (abs(offset @ across) > .265 or abs(offset @ down) > .18
            or radii.min() < .115 or radii.max() > .30
            or radii.min() < .65 * radii.max()):
        return False
    return (_frame_risk(rgb, center, across, down, width) < .24
            and _paired_frame_risk(rgb, points) < .30)


def eye_safety(rgb, face):
    """Per-eye 0..1 visibility, obstruction risk and an automatic shape veto.

    RGB must be normalized display sRGB; no identification or inference of
    personal traits. A risk score is not a glasses classifier. Hair and hard
    shadows across the eyelids are reasons to reduce cosmetic changes too.
    """
    unsafe = dict(eye_visibility_left=0.,eye_visibility_right=0.,eye_frame_risk=0.,
                  eye_geometry_ok=False)
    if not face:
        return unsafe
    p = np.asarray(face.get("landmarks",()),np.float32)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<468 or not np.isfinite(p).all():
        return unsafe
    rgb = np.asarray(rgb,np.float32)
    h,w = rgb.shape[:2]
    p = p * np.array([w-1,h-1],np.float32)
    openings, widths, risks = [], [], []
    for index,(upper,lower) in enumerate(_LIDS):
        origin,across,down,width = _basis(p,index)
        if width < 3.:
            return unsafe
        risks.append(_frame_risk(rgb,origin,across,down,width))
        widths.append(width)
        openings.append(abs(float((p[lower]-p[upper])@down))/width)
    risk = max(risks)
    if risk < .70:
        # Leave the single-eye protection intact. Secondary checks on the
        # aligned pair are fallbacks for otherwise unprotected eyes.
        risk = max(risk, _paired_frame_risk(rgb, p, allow_rimless=risk < .45))
    left = float(np.linalg.norm(p[1]-p[234]))
    right = float(np.linalg.norm(p[1]-p[454]))
    yaw = abs(left-right)/max(1.,left+right)
    agreement = 1.-ramp(yaw,.45,.68)
    if (max(openings)<.195 and min(openings)<.14) or max(openings)>.83 or risk>.69:
        agreement = 0.
    visible = []
    for index in range(2):
        opening = openings[index]
        aperture = ramp(opening,.139,.225) * (1.-ramp(opening,.49,.74))
        size = ramp(widths[index],7.,22.) * ramp(widths[index]/max(widths),.33,.69)
        frame = max(risks[index],.85*risk)
        visible.append(float(agreement*aperture*size*(1.-ramp(frame,.12,.79))))
    suitable = (risk<.45 and yaw<.49 and min(openings)>.147 and max(openings)<.61
                and min(widths)/max(widths)>.43 and min(widths)>9.)
    return dict(eye_visibility_left=visible[0],eye_visibility_right=visible[1],
                eye_frame_risk=float(risk),eye_geometry_ok=bool(suitable))


# Mesh rows follow the actual photographed, often asymmetric, eye openings.
_UPPER = ((33,246,161,160,159,158,157,173,133),
          (263,466,388,387,386,385,384,398,362))
_LOWER = ((33,7,163,144,145,153,154,155,133),
          (263,249,390,373,374,380,381,382,362))


def _ridge(points, sequence, origin, outer, down, width, u):
    """Interpolate the eyelid through the measured samples with a soft tangent."""
    normalized = (points[list(sequence)]-origin)/width
    position = normalized@outer
    height = normalized@down
    order = np.argsort(position,kind="stable")
    axis,index = np.unique(position[order],return_index=True)
    if len(axis)<3 or np.ptp(axis)<.4:
        return None
    t = np.linspace(-.2,1.2,179,dtype=np.float32)
    y = np.interp(t,axis,height[order[index]]).astype(np.float32)
    curve = cv2.GaussianBlur(y[:,None],(1,0),3.7,borderType=cv2.BORDER_REPLICATE)
    return np.interp(u,t,curve[:,0]).astype(np.float32)


def _bell(x, centre, sigma):
    a = (x-centre)/sigma
    return np.exp(-.5*a*a)


def _cosmetics(rgb, points, side, values):
    """Compute a colour residual inside one eye's support at guide resolution."""
    from .portrait import _LEFT_BROW, _RIGHT_BROW
    from .skin_guard import broad_blur
    centre,across,down,width = _basis(points,side)
    if width < 6.:
        return None
    outer = across if side else -across
    origin = centre - .5 * width * outer
    h,w = rgb.shape[:2]
    yy,xx = np.ogrid[:h,:w]
    x = (xx.astype(np.float32)-origin[0])/width
    y = (yy.astype(np.float32)-origin[1])/width
    u = x*outer[0]+y*outer[1]
    v = x*down[0]+y*down[1]
    upper = _ridge(points,_UPPER[side],origin,outer,down,width,u)
    lower = _ridge(points,_LOWER[side],origin,outer,down,width,u)
    if upper is None or lower is None:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(rgb),cv2.COLOR_RGB2Lab)
    base = lab.copy()
    light = base[...,0]
    diffuse = broad_blur(light,max(.78,.076*width))
    fine = broad_blur(light,max(.52,.015*width))
    shadow = diffuse - fine
    brow_path = points[_RIGHT_BROW if side else _LEFT_BROW]
    shape = np.zeros((h,w),np.float32)
    cv2.fillPoly(shape,[np.rint(brow_path).astype(np.int32)],1.)
    brow = broad_blur(shape,max(.68,.043*width))
    # Following a lid in isolation can otherwise draw over stray hairs and
    # deep shadows. Contrast, lightness and eyebrow boundaries gate pigment.
    skin = ramp(light,9.,32.) * (1.-.63*ramp(light,73.,94.))
    skin *= (1.-ramp(shadow,8.,25.)) * (1.-ramp(brow,.12,.66))
    above = upper - v
    below = v - lower
    if values["eye_shadow"]:
        # A small wash on the upper lid opens into the outer crease.
        outer_weight = ramp(u,.02,.95)
        height = .098 + .087 * outer_weight
        depth = _bell(above,height,.111+.052*outer_weight)
        width_weight = ramp(u,-.05,.31)*(1.-ramp(u,.90,1.23))
        band = ramp(above,.008,.087)*(1.-ramp(above,.34,.56))
        weight = skin*depth*width_weight*band*(.48+.52*outer_weight)
        weight *= values["eye_shadow"]
        lab[...,0] -= 15.6*weight
        lab[...,1] += 4.8*weight*(1.-.75*ramp(base[...,1],18.,31.))
        lab[...,2] += 1.45*weight
    if values["eye_liner"]:
        # Enhance the photographed lash roots instead of drawing an extension.
        angle = ramp(u,.07,.97)
        edge = _bell(above,.015+.018*angle,.024+.020*angle)
        pigment = .22 + .78*ramp(shadow,-1.,9.)
        pigment *= ramp(light,2.5,18.)*(1.-ramp(light,53.,78.))
        weight = ramp(above,-.008,.009)*ramp(u,.018,.25)*(1.-ramp(u,.91,1.025))
        weight *= edge*pigment*values["eye_liner"]
        lab[...,0] -= 19.5 * weight
        lab[...,1] -= base[...,1] * (.14*weight)
        lab[...,2] -= base[...,2] * (.16*weight)
    if values["lower_lid_light"]:
        # A short lower-lid highlight stays below the lashes and away from
        # the wet eye surface. Retain the subject's natural tonal variation.
        arch = _bell(below,.080+.020*_bell(u,.5,.26),.054)
        support = _bell(u,.47,.30)*ramp(u,.01,.19)*(1.-ramp(u,.8,1.0))
        weight = arch*support*skin*ramp(below,.011,.051)*values["lower_lid_light"]
        lab[...,0] += 11.8 * weight * (1. - .5*ramp(light,63.,87.))
    if values["brow_tone"] or values["brow_tail"]:
        axis = ((brow_path-origin)/width)@outer
        t = (u-axis.min())/max(.1,float(np.ptp(axis)))
        width_weight = ramp(t,-.09,.12)*(1.-ramp(t,.91,1.10))
        # Sparse tails need a diffuse estimate from *outside* the eyebrow,
        # otherwise the eyebrow's own pigment becomes the local skin colour.
        context = (1.-brow)**2 * (1.-ramp(v,-.30,-.13))
        radius = max(.9,.164*width)
        support = broad_blur(context,radius)
        reference = broad_blur(light*context,radius) / np.maximum(1.e-5,support)
        density = np.maximum(shadow, (reference-fine-2.)*ramp(support,.06,.31))
        pigment = ramp(density,-1.,15.)*ramp(light,1.,14.)*(1.-ramp(light,60.,84.))
        hair = np.clip(brow*1.25,0.,1.)*pigment*width_weight
        if values["brow_tone"]:
            value = values["brow_tone"]
            weight = hair*value
            lab[...,1] += (2.4 if value>0 else 3.8)*weight
            if value>0:
                lab[...,2] += 10.8*weight*(1.-ramp(base[...,2],19.,32.))
            else:
                lab[...,2] += np.clip(base[...,2]+1.3,0.,10.)*weight
        if values["brow_tail"]:
            detail = np.clip((light-fine)*.76,-3.,4.)
            weight = hair*ramp(t,.36,.79)*values["brow_tail"]
            lab[...,0] += (-11.2+detail)*weight
    np.clip(lab[...,0],0.,100.,out=lab[...,0])
    return cv2.cvtColor(lab,cv2.COLOR_Lab2RGB)-cv2.cvtColor(base,cv2.COLOR_Lab2RGB)


def apply_makeup(doc, rgb, face, params, checkpoint):
    """Run only requested sides, using the fixed source for visibility checks."""
    from .model_runtime import analysis_image
    from .portrait_specs import EYE_MAKEUP, pair_amounts
    if not face:
        return rgb
    options = {k:pair_amounts(params,k) for k in EYE_MAKEUP}
    if not any(a or b for a,b in options.values()):
        return rgb
    scores = eye_safety(analysis_image(doc,1100),face)
    h,w = rgb.shape[:2]
    points = np.asarray(face["landmarks"],np.float32)*np.asarray([w-1,h-1],np.float32)
    output = None
    for side,label in enumerate(("left","right")):
        confidence = scores["eye_visibility_"+label]
        values = {k:.01*pair[side]*confidence for k,pair in options.items()}
        if confidence<.05 or not any(values.values()):
            continue
        checkpoint()
        centre,across,down,width = _basis(points,side)
        if width<6.:
            continue
        # Compute just the eye neighbourhood. A bounded guide preserves the
        # source's full-resolution hair, makeup texture and skin detail.
        corners = np.asarray([centre+width*(dx*across+dy*down)
                             for dx in (-1.22,1.22) for dy in (-1.19,.62)])
        x0,y0 = np.maximum(0,np.floor(corners.min(0)).astype(int))
        x1,y1 = np.minimum([w,h],np.ceil(corners.max(0)).astype(int)+1)
        pw,ph = int(x1-x0),int(y1-y0)
        if min(pw,ph)<3:
            continue
        roi = np.s_[y0:y1,x0:x1]
        crop = rgb[roi]
        local = points-np.array([x0,y0],np.float32)
        ratio = min(1.,305./width)
        if ratio < .94:
            size = (max(2,round(ratio*pw)),max(2,round(ratio*ph)))
            local = (local+.5)*np.array([size[0]/pw,size[1]/ph],np.float32)-.5
            crop = cv2.resize(crop,size,interpolation=cv2.INTER_AREA)
        delta = _cosmetics(crop,local,side,values)
        if delta is None or not np.any(delta):
            continue
        if delta.shape[:2]!=(ph,pw):
            delta = cv2.resize(delta,(pw,ph),interpolation=cv2.INTER_LINEAR)
        if output is None:
            output = rgb.copy()
        if doc.alpha is not None:
            delta *= doc.alpha[roi][...,None]
        output[roi] += delta
        np.clip(output[roi],0.,1.,out=output[roi])
    return rgb if output is None else output
