"""Second view of the selected hair, independent of the whole-frame model."""
from __future__ import annotations

import hashlib
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from . import model_runtime
from .hair_view import smooth

MODEL = Path(__file__).with_name("models")/"hair_segmenter.tflite"
DIGEST = "2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84"
_lock=RLock()
_task=None


def close():
    global _task
    with _lock:
        if _task is not None:
            current,_task=_task,None
            current.close()


def _get():
    global _task
    if _task is None:
        import mediapipe as mp
        data=MODEL.read_bytes()
        if hashlib.sha256(data).hexdigest()!=DIGEST:
            raise ValueError("头发分割模型文件校验失败")
        options=mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=data,delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_confidence_masks=True,output_category_mask=False)
        _task=mp.tasks.vision.ImageSegmenter.create_from_options(options)
        model_runtime.register_close(close)
    return _task


def predict(rgb):
    import mediapipe as mp
    image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb,dtype=np.uint8))
    with _lock:
        result=_get().segment(image)
        probability=np.array(result.confidence_masks[1].numpy_view(),dtype=np.float32).squeeze()
    if probability.shape!=rgb.shape[:2] or not np.isfinite(probability).all():
        raise RuntimeError("发区检测未返回可用的定位")
    return np.clip(probability,0.,1.)


def verify():
    value=predict(np.full((288,384,3),128,np.uint8))
    return {"sha256":DIGEST,"shape":list(value.shape),"backend":"MediaPipe CPU"}


def local(image,frame,xx,yy):
    """A 512px eye-aligned crop. Do not extrapolate a partial head."""
    angle=frame.horizontal
    down=np.float32([-angle[1],angle[0]])
    x0,y0,x1,y1=frame.bounds
    scale=np.float32([frame.width/(x1-x0),frame.height/(y1-y0)])
    origin=(frame.origin-np.float32([x0,y0])+.5)*scale-.5
    step=frame.span/228.
    forward=np.stack([angle*step*scale,down*step*scale],axis=1)
    transform=np.column_stack([forward,origin-forward@np.float32([255.5,239.5])])
    crop=cv2.warpAffine(image,transform,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE)
    prob=predict(np.rint(crop*255.))
    sample=cv2.remap(prob,xx*228.+255.5,yy*228.+239.5,cv2.INTER_LINEAR)
    weight=smooth((1.09-np.abs(xx))/.22)*smooth((1.133-np.abs(yy-.07))/.23)
    return sample,weight


def fuse(image,frame,maps,xx,yy):
    """Two classifiers inform the transition. Their disagreement is not a mask."""
    hair,skin,clothes,ornament=maps
    try:
        alternate,confidence=local(image,frame,xx,yy)
    except (ImportError,RuntimeError,OSError,ValueError,cv2.error):
        # Whole-frame segmentation remains usable if this model is missing.
        return maps
    trust=confidence*smooth((.65-ornament)/.42)*smooth((.87-clothes)/.64)
    reveal=alternate>hair
    fraction=np.where(reveal,.61,.38).astype(np.float32)
    # Reliable highlights in the multi-class view matter for rim lighting.
    fraction*=1.-.55*(hair>.96)*(alternate<.3)
    # Weaker skin predictions can be wisps in front of a cheek or brow.
    # A strong skin prediction in both views must always win.
    support=trust*alternate*smooth((.935-skin)/.63)
    # Suppress disjoint pale halos on foliage, jewellery and clothing.
    increase=smooth((hair-.037)/.19)
    fraction*=np.where(reveal,increase,1.)
    result=hair+(alternate-hair)*fraction*trust
    return result,skin*(1.-.53*support),clothes,ornament


def highlight_view(source,face,frame,image,maps,xx,yy):
    """Recheck bright or grey crowns with a darker exposure for analysis only."""
    hair,skin,clothes,ornament=maps
    probe=(abs(xx)<.69)&(yy<-.17)&(yy>-.95)&(hair>.60)
    if np.count_nonzero(probe)<30 or np.median(image[probe,1])<.459:
        return maps
    from . import hair_view as view
    from .body_skin import _segment
    crop=view.frame(source,face,extent=(-1.18,-1.16,1.18,1.3),limit=650,minwidth=56)
    if crop is None:
        return maps
    small=crop.photo(source)
    # Re-meter without changing the recipe's exposure or displayed pixels.
    second=_segment(np.uint8(np.clip(small**2.25*255.,0.,255.)))
    a,b,c,d=crop.bounds
    x,y,r,t=frame.bounds
    sx=(np.arange(frame.width,dtype=np.float32)+.5)*((r-x)/frame.width)+x-a
    sy=(np.arange(frame.height,dtype=np.float32)+.5)*((t-y)/frame.height)+y-b
    mx,my=np.meshgrid(sx*crop.width/(c-a)-.5,sy*crop.height/(d-b)-.5)
    prob=cv2.remap(second[...,1],mx,my,cv2.INTER_LINEAR)
    face_skin=cv2.remap(second[...,3],mx,my,cv2.INTER_LINEAR)
    # Detecting a different amount of sky at a head boundary is useful.
    # Detecting a new floating object is not.
    overlap=np.count_nonzero((prob>.53)&probe)/np.count_nonzero(probe)
    if overlap<.54:
        return maps
    near=smooth((1.07-np.abs(xx))/.26)*smooth((1.10-np.abs(yy))/.20)
    # A broad grey sweep is sometimes assigned to the accessory channel.
    # Require a confident second hair response, bright neutral material,
    # visible fibre structure and proximity to that sitter's crown.
    chroma=np.ptp(image,axis=2)
    light=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    s=max(1.2,frame.unit*.0042)
    texture=cv2.absdiff(light,cv2.GaussianBlur(light,(0,0),s))
    r=max(7,round(.06*frame.unit))
    structure=cv2.boxFilter(texture,-1,(r,r))
    silver=smooth((prob-.58)/.29)*smooth((.20-chroma)/.11)*smooth((light-.45)/.16)
    silver*=smooth((.78-np.abs(xx))/.16)*smooth((-.12-yy)/.17)*smooth((structure-.003)/.008)
    silver=cv2.GaussianBlur(silver,(0,0),max(1.,frame.unit*.015))
    ornament=ornament*(1.-smooth((silver-.14)/.46)*.96)
    near*=smooth((.65-ornament)/.48)*smooth((.75-clothes)/.5)
    expand=smooth((prob-.40)/.46)
    shrink=smooth((face_skin-.56)/.39)
    weight=near*np.maximum(.77*expand,.73*shrink)
    hair=hair+weight*(prob-hair)
    skin=skin+weight*(face_skin-skin)
    return hair,skin,clothes,ornament


def forehead(image,points,oval,prob,skin,unit):
    """Keep colours plausible beside the hairline under changing illumination.

    Use this photograph's visible facial skin, not a global skin colour range.
    Marks and dark locks in front of a face remain independent.
    """
    known=(skin>.84)&(oval>0)&(prob<.10)
    if np.count_nonzero(known)<128:
        return 1.
    # Chromaticity and brightness outliers are frequent near eyelids.
    rgb=image[known]
    rgb=rgb[::max(1,len(rgb)//4500)]
    mid=np.median(rgb,axis=0)
    floor=max(.02,float(np.mean(mid)))
    dispersion=np.percentile(np.max(np.abs(rgb-mid),axis=1),52.)
    width=float(np.clip(dispersion*1.15,.075,.19))
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    center=cv2.GaussianBlur(image,(0,0),max(.65,unit*.003))
    delta=np.max(np.abs(center-mid),axis=2)
    skin_colour=1.-smooth((delta-width*.50)/width)
    # Use a soft region around the observed oval, no hard polygon edges.
    inside=cv2.GaussianBlur(oval.astype(np.float32),(0,0),max(1.,.048*unit))
    y0,y1=points[10],points[152]
    span=max(.01,float(np.linalg.norm(y1-y0)))
    y,x=np.ogrid[:gray.shape[0],:gray.shape[1]]
    vertical=((x.astype(np.float32)-y0[0])*(y1[0]-y0[0])+
              (y.astype(np.float32)-y0[1])*(y1[1]-y0[1]))/(span**2)
    bright=smooth((gray-.56*floor)/max(.08,.24*floor))
    # Recover very bright forehead skin in otherwise dark hair. Do not
    # suppress a clearly visible lock on the basis of skin colour alone.
    strength=skin_colour*smooth((inside-.05)/.53)*bright
    strength*=1.-.61*smooth((prob-.52)/.40)
    strength*=.72+.28*smooth((.61-vertical)/.27)
    # Softly preserve skin between wispy strands that pass across a forehead.
    # Compare this subject's colour opponents with samples from the hair.
    roots=(prob>.84)&(vertical<.08)
    if roots.any():
        hair=np.median(image[roots][::max(1,np.count_nonzero(roots)//3300)],axis=0)
        line=mid-hair
        gap=float(line@line)
        if gap>.012:
            color=(image-hair)@line/gap
            fraction=smooth((color-.43)/.62)*smooth((inside-.04)/.19)
            strength=np.maximum(strength,fraction*smooth((.965-prob)/.42)*.94)
            # Reflected colours inside a sparse hairline contain a large
            # fraction of the wearer's skin. Re-estimate the foreground
            # colour using both luminance and two opponent channels.
            hue=(mid[:2]-mid[2])-(hair[:2]-hair[2])
            residual=image[...,:2]-image[...,2:3]-(hair[:2]-hair[2])
            mixing=((image-hair)@line+3.4*(residual@hue))/(gap+3.4*float(hue@hue))
            affinity=1.-smooth((np.abs(center-mid).max(2)-.10)/.21)
            high=smooth((.38-vertical)/.16)*smooth((inside-.002)/.105)
            limit=smooth((.982-prob)/.35)*.76+.23
            strength=np.maximum(strength,smooth((mixing-.23)/.72)*high*affinity*limit)
    return 1.-strength
