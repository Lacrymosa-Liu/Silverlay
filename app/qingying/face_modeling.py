"""Independent, image-guided dodge and burn for portrait proportions.

Work on low-frequency Lab lightness in a face-aligned coordinate frame. The
fields describe areas, not fixed bright/dark stamps. Exposure, local shadow
depth, eye angle and the edited subject mask constrain each correction.
"""
from __future__ import annotations
import numpy as np
from .skin_guard import broad_blur,ramp

KEYS=("midface_volume","nose_light","orbital_depth","edge_contour")


def model(lab,skin,params,geo,alter):
    volume,nose,orbit,edge=(params.get(k,0.)*.01 for k in KEYS)
    if not (volume or nose or orbit or edge) or not np.any(skin):
        return
    pt=geo.points
    scale=geo.scale
    # Estimate existing light at two scales, ignoring eye sockets, nostrils,
    # hair and lips outside the user's mask when looking for a hollow.
    def tone(width):
        spread=max(.75,width*scale)
        support=broad_blur(skin,spread)
        average=broad_blur(skin*lab[...,0],spread)
        return average/np.maximum(support,.001)
    near=tone(.018)
    broad=tone(.065)
    residual=np.clip(broad-near,-9.,13.)
    protect=ramp(near,6.,33.)*(1.-.93*ramp(near,73.,96.))
    # Moving the light toward an existing highlight keeps a strongly lit face
    # from acquiring a second, contradictory catchlight.
    lit=np.zeros_like(skin)
    dark=np.zeros_like(skin)
    def pair_centers(a,b,sx,sy,offset=0.):
        dy=geo.down*(scale*offset)
        return np.stack((a+dy,b+dy)),sx,sy

    if volume:
        # Keep the lash line and lower lid. Lift the hollow below, with more
        # gain at a visible trough than on already flat high-key skin.
        cheek,hollow,centre=geo.fields(
            pair_centers(.53*pt[50]+.47*pt[117],.53*pt[280]+.47*pt[346],.104,.071,-.009),
            pair_centers(.65*pt[133]+.35*pt[145],.65*pt[362]+.35*pt[374],.060,.040,.070),
            pair_centers(.64*pt[50]+.36*pt[98],.64*pt[280]+.36*pt[327],.099,.088,.017))
        fill=np.maximum(cheek,.76*centre)
        lit+=volume*(fill*(3.9+.33*np.maximum(0.,residual))+
                     hollow*(1.8+.67*np.maximum(0.,residual)))
        # Soften abrupt chroma in shadowed skin without bleaching blush.
        gate=np.maximum(fill*.56,hollow)*ramp(residual,.4,9.)*skin*volume
        alter(delta_b=-np.clip(lab[...,2]*.076,-.62,1.24),weight=gate*protect)

    if nose:
        # Split the bridge into overlapping fields so the highlight follows
        # its actual angle in the photograph, including modest three-quarter poses.
        line=.36*pt[168]+.64*pt[6]
        mid=.39*pt[6]+.61*pt[4]
        base=.54*pt[4]+.46*pt[1]
        height=max(.04,float(np.linalg.norm(pt[168]-pt[4]))/max(1.,scale))
        upper,lower,tip,outer,wing=geo.fields(
            (line,.031,height*.28),(mid,.026,height*.23),(base,.037,.031),
            pair_centers(.54*pt[98]+.46*pt[6],.54*pt[327]+.46*pt[6],.032,.084),
            (geo.centres((98,327),-.004),.037,.040))
        bridge=np.maximum(upper,lower)
        lit+=nose*np.maximum(bridge*(6.7+.23*np.clip(residual,-5.,7.)),tip*5.1)
        dark+=nose*np.maximum(outer*5.9,wing*3.8)

    if orbit:
        # Eyelid bone and the natural crease are distinct. Do not paint the
        # eyeball or put a line through the eyebrow.
        lid,high,corners,root=geo.fields(
            pair_centers(.52*pt[159]+.48*pt[105],.52*pt[386]+.48*pt[334],.107,.038),
            (geo.centres((105,334),-.028),.100,.048),
            (geo.centres((33,263),-.009),.044,.038),
            (geo.centres((107,336),.036),.042,.080))
        dark+=orbit*np.maximum.reduce((lid*6.9,corners*6.,root*4.2))
        lit+=orbit*high*4.8

    if edge:
        # Shape the side of each photographed cheek. The highlight stays
        # inboard, with no bright fringe at the silhouette or the hairline.
        hollow,rim,side,chin=geo.fields(
            pair_centers(.6*pt[132]+.4*pt[50],.6*pt[361]+.4*pt[280],.123,.077,.069),
            pair_centers(.73*pt[172]+.27*pt[57],.73*pt[397]+.27*pt[287],.081,.115),
            pair_centers(.72*pt[234]+.28*pt[50],.72*pt[454]+.28*pt[280],.079,.151),
            (.48*pt[17]+.52*pt[152],.091,.054))
        dark+=edge*np.maximum.reduce((6.5*hollow,9.3*rim,7.6*side))
        lit+=edge*(2.5*chin)

    # Respect the original key light and strong shadows. Blur the correction,
    # never the photograph. The final mask pin prevents edits on excluded pixels.
    dark*=ramp(near,14.,50.)*(1.-.69*ramp(residual,1.,10.))
    light=lit*protect*(1.-.48*ramp(-residual,1.,9.))
    field=broad_blur((light-dark)*skin,max(.65,.009*scale))
    field=11.*np.tanh(field/11.)
    alter(delta_l=field,weight=skin)
