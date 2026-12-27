"""Offline men's/women's portrait style suggestions, scoped to one camera frame.

An appearance prediction is never a verified identity. Only the editor's chosen
treatment and ordinary adjustment values enter a recipe. No matching across
photos. Cautious or unavailable results use the neutral direction.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from pathlib import Path
from threading import RLock

import cv2
import numpy as np

from . import model_runtime

MODEL=Path(__file__).with_name("models")/"style_router.onnx"
DIGEST="7809a1a6a651f1374de910c1cfe4dc7f21a37e2925d8d3d627e652f6f94a71e7"
TITLES={"men":"男士","women":"女士","neutral":"通用"}
_lock=RLock()
_net=None
_recent=OrderedDict()


@dataclass(frozen=True)
class Suggestion:
    family:str
    reason:str
    confidence:float=0.

    @property
    def title(self):
        return TITLES[self.family]


def close():
    global _net
    with _lock:
        _net=None
        _recent.clear()


def _load():
    global _net
    if _net is None:
        blob=MODEL.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=DIGEST:
            raise ValueError("分型模型校验未通过")
        current=cv2.dnn.readNetFromONNX(np.frombuffer(blob,dtype=np.uint8))
        current.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        current.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        _net=current
        model_runtime.register_close(close)
    return _net


def _run(frames):
    batch=cv2.dnn.blobFromImages(list(frames),scalefactor=255.,swapRB=True)
    with _lock:
        net=_load()
        net.setInput(batch)
        result=net.forward().reshape(len(frames),2).copy()
    if not np.isfinite(result).all() or not np.allclose(result.sum(1),1.,atol=.0001):
        raise ValueError("分型模型输出无效")
    return result


def verify():
    """Verify the model and its batch operation without a customer photograph."""
    inputs=np.zeros((2,62,62,3),np.float32)
    inputs[1]=.5
    _run(inputs)
    return {"backend":"OpenCV DNN / CPU","sha256":DIGEST,"output":"prob","age_branch":False}


def _views(rgb,points):
    from .portrait import _OVAL
    h,w=rgb.shape[:2]
    xy=points.astype(np.float64)*[w-1,h-1]
    if xy.shape!=(478,2) or not np.isfinite(xy).all():
        return None,"人脸关键点不完整"
    # The detector can clip landmarks to exactly 0 or 1. Reuse the
    # portrait solver's boundary check before sampling any crops.
    from .portrait_meter import clipped_features
    if any(clipped_features(xy,w,h).values()):
        return None,"五官或轮廓超出画面"
    eye=xy[[263,362]].mean(0)-xy[[33,133]].mean(0)
    distance=float(np.linalg.norm(eye))
    if distance<20.:
        return None,"人脸过小或侧转过大"
    ex=eye/distance
    if ex[0]<.69:
        return None,"头部倾斜较大"
    axes=np.array([ex,[-ex[1],ex[0]]])
    oval=xy[_OVAL]
    p=oval@axes.T
    width,height=np.ptp(p,axis=0)
    if min(width,height)<72. or not .74*width<height<1.92*width:
        return None,"可见脸部区域有限"
    edge=np.minimum(oval,np.float64([w-1,h-1])-oval)
    if edge.min()<-.03*width or np.count_nonzero(edge.min(1)<0)>2:
        return None,"轮廓超出画面"
    centre=(p.min(0)+p.max(0))*.5
    nose=xy[1]@axes.T
    turn=abs(nose[0]-centre[0])/width
    if turn>.48:
        return None,"侧转较大"
    # Three fields of view in the sitter's eye frame. A 2x intermediate
    # avoids direct nearest-like subsampling of high-frequency skin texture.
    frames=[]
    for square,scale,offset in ((True,1.,0.),(True,1.12,-.028),(False,1.08,-.03)):
        dim=np.array([width,height])
        if square:
            dim[:]=max(width,height)
        origin=(centre+[0,offset*height])@axes
        m=axes.T*(dim*scale/124.)
        transform=np.column_stack((m,origin-m@np.array([61.5,61.5])))
        cropped=cv2.warpAffine(rgb,transform,(124,124),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        frames.append(cv2.resize(cropped,(62,62),interpolation=cv2.INTER_AREA))
    values=cv2.cvtColor(frames[0][10:52,10:52],cv2.COLOR_RGB2GRAY)
    lo,hi=np.percentile(values,[3,97])
    if hi-lo<.065 or hi<.095 or lo>.93:
        return None,"脸部明暗不足"
    return np.ascontiguousarray(frames+[a[:,::-1] for a in frames],dtype=np.float32),("side" if turn>.335 else "")


def decide(scores):
    """Require strong and consistent evidence across crops, not just the winner."""
    v=np.asarray(scores,np.float64)
    if (v.shape!=(6,) or not np.isfinite(v).all() or (v<0.).any() or (v>1.).any()):
        return Suggestion("neutral","无法核对模型结果")
    score=.4*float(np.median(v))+.6*float(np.mean(v))
    likely=v if score>.5 else 1.-v
    support=max(score,1.-score)
    if support<.865 or np.count_nonzero(likely>.70)<5 or min(likely)<.45 or np.ptp(v)>.57:
        return Suggestion("neutral","不同取景判断不一致，保留原妆",round(support,4))
    return Suggestion("men" if score>.5 else "women","本机多次取景一致，可手动改选",round(support,4))


def suggest(doc,face):
    """A bounded, memory-only memo by exact source and active landmarks."""
    if not face or doc is None:
        return Suggestion("neutral","未定位可靠人物")
    key=None
    try:
        points=np.ascontiguousarray(face["landmarks"],dtype=np.float32)
        identifier=getattr(doc,"source_hash","")
        if len(identifier)==64:
            key=(identifier,doc.width,doc.height,bool(doc.metadata.get("preview_only")),
                 points.shape,hashlib.sha256(points.tobytes()).digest())
            with _lock:
                if key in _recent:
                    _recent.move_to_end(key)
                    return _recent[key]
        views,reason=_views(model_runtime.analysis_image(doc,1280),points)
        result=Suggestion("neutral",reason) if views is None else decide(_run(views)[:,1])
        if reason=="side" and result.confidence<.935:
            result=Suggestion("neutral","侧转且判断不稳定，保留原妆",result.confidence)
    except (OSError,KeyError,ValueError,TypeError,RuntimeError,cv2.error):
        return Suggestion("neutral","本地分型暂不可用，保留原妆")
    if key is not None:
        with _lock:
            _recent[key]=result
            _recent.move_to_end(key)
            while len(_recent)>192:
                _recent.popitem(last=False)
    return result
