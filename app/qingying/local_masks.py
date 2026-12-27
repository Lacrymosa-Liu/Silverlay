"""Editable local correction layers in the original, EXIF-oriented coordinate space.

Selections depend on the immutable source. A correction never changes its own
selection. Stored brush additions and subtractions refine the generated map.
"""
from __future__ import annotations

import cv2
import numpy as np

from .segmentation import CLASSES, semantic_mask

KINDS = {"subject":"人物", "background":"背景", "hair":"头发", "skin":"全身皮肤",
         "face":"面部皮肤", "body":"身体皮肤", "hands":"手部", "clothes":"衣物", "accessories":"配饰",
         "radial":"径向渐变", "linear":"线性渐变", "luma":"亮度范围", "color":"颜色范围",
         "paint":"画笔"}
RANGES = {"exposure":(-3.,3.), **{k:(-100.,100.) for k in (
    "contrast","shadows","highlights","temperature","tint","saturation","texture")}}
LABELS = dict(zip(RANGES, ("曝光 · EV","对比度","阴影","高光","色温","色调","饱和度","纹理")))
COMBINE={"intersect":"相交","subtract":"减去","union":"相加"}
QUALIFIERS={"none":"不叠加选区",**{k:v for k,v in KINDS.items() if k in CLASSES or k=="hands"},"luma":"亮度范围"}
MAX_MASKS = 24
LUMA = np.array([.2126,.7152,.0722],np.float32)


def new_mask(kind):
    if kind not in KINDS:
        raise ValueError("未知的局部蒙版类型")
    return {"kind":kind,"name":KINDS[kind],"enabled":True,"inverse":False,
            "opacity":100., "feather":45., "start":[.5,.5] if kind!="linear" else [.5,.22],
            "end":[.78,.84] if kind!="linear" else [.5,.72],
            "low":55., "high":100., "tolerance":25.,
            "qualifier":"none","combine":"intersect",
            "adjust":{k:0. for k in RANGES}, "brushes":[]}


def validate_masks(value):
    from .recipe import _keys,_number,_point
    if not isinstance(value,list) or len(value)>MAX_MASKS:
        raise ValueError(f"局部蒙版须为列表，最多 {MAX_MASKS} 层")
    result = []
    total = 0
    for item in value:
        if not isinstance(item,dict) or not isinstance(item.get("kind"),str):
            raise ValueError("局部蒙版缺少类型")
        m = new_mask(item["kind"])
        m.update(_keys(item,set(m),"mask"))
        if not isinstance(m["name"],str) or not 1<=len(m["name"].strip())<=60:
            raise ValueError("蒙版名称需要 1 至 60 个字符")
        if (not isinstance(m["qualifier"],str) or m["qualifier"] not in QUALIFIERS or
                not isinstance(m["combine"],str) or m["combine"] not in COMBINE):
            raise ValueError("局部蒙版的组合选区或运算无效")
        if m["kind"]==m["qualifier"]:
            raise ValueError("请选择不同的第二选区")
        for k in ("enabled","inverse"):
            if type(m[k]) is not bool:
                raise ValueError(f"mask.{k} 必须为布尔值")
        for k in ("opacity","feather","low","high","tolerance"):
            m[k] = _number(m[k],0,100,"mask."+k)
        if m["low"]>m["high"]:
            raise ValueError("亮度下限不得大于上限")
        for k in ("start","end"):
            m[k] = _point(m[k],"mask."+k)
        if m["kind"]=="linear" and m["start"]==m["end"]:
            raise ValueError("线性渐变需要不同的起止点")
        _keys(m["adjust"], set(RANGES), "mask.adjust")
        m["adjust"] = {k:_number(m["adjust"].get(k,0),*bounds,"mask."+k) for k,bounds in RANGES.items()}
        brushes = m["brushes"]
        if not isinstance(brushes,list) or len(brushes)>500:
            raise ValueError("每层最多允许 500 笔")
        m["brushes"] = []
        for s in brushes:
            _keys(s,{"mode","points","radius","strength"},"mask.brush")
            pts = s.get("points")
            if (not isinstance(pts,list) or not 1<=len(pts)<=2000
                    or s.get("mode") not in ("add","erase")):
                raise ValueError("局部蒙版的画笔数据无效")
            total += len(pts)
            if total>100000:
                raise ValueError("局部蒙版笔画总点数超过限制")
            m["brushes"].append(dict(mode=s["mode"],points=[_point(p,"mask.point") for p in pts],
                radius=_number(s.get("radius"),.00001,.5,"mask.radius"),
                strength=_number(s.get("strength",1),0,1,"mask.strength")))
        result.append(m)
    return result


def _smooth(t):
    v = np.clip(t,0.,1.)
    return v*v*(3.-2.*v)


def _range(doc,m):
    from .engine import linear_to_srgb
    h,w = doc.height,doc.width
    out = np.empty((h,w),np.float32)
    if m["kind"]=="color":
        x,y = np.rint(np.asarray(m["start"])*[w-1,h-1]).astype(int)
        r = max(1,round(max(h,w)*.0012))
        sample = doc.rgb[max(y-r,0):y+r+1,max(x-r,0):x+r+1]
        color = np.median(sample,axis=(0,1)).astype(np.float32)
        ref = cv2.cvtColor(linear_to_srgb(color.reshape(1,1,3)), cv2.COLOR_RGB2Lab)[0,0]
    for j in range(0,h,256):
        rgb = linear_to_srgb(doc.rgb[j:j+256])
        if m["kind"]=="color":
            lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2Lab)
            lab -= ref
            lab[...,0] *= .46
            distance = np.sqrt(np.sum(lab*lab,axis=2))
            radius = 1.+m["tolerance"]*.63
            falloff = max(.1,radius*m["feather"]*.01)
            out[j:j+256] = _smooth((radius-distance)/falloff)
        else:
            y = rgb@LUMA
            lo,hi = m["low"]*.01,m["high"]*.01
            fade = max(.001,m["feather"]*.002)
            out[j:j+256] = _smooth((y-lo+fade)/fade)*_smooth((hi-y+fade)/fade)
    return out


def _selection(doc, kind):
    if kind=="hands":
        from .hand_masks import mask as hand_mask
        area=hand_mask(doc)
        # An absent hand must never turn inverse/subtract into a global edit.
        if not np.any(area):
            raise ValueError("未可靠识别到可选手部，请检查原片或改用画笔选区")
        return area
    return semantic_mask(doc,kind)


def weight(doc,m):
    kind = m["kind"]
    h,w = doc.height,doc.width
    if kind in CLASSES or kind=="hands":
        mask = _selection(doc,kind)
        # A usable 45 default preserves hair edges. Feather softens outward.
        f = m["feather"]-45.
        if f>0:
            scale = min(1.,1000./max(w,h))
            small = cv2.resize(mask,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
            blurred = cv2.GaussianBlur(small,(0,0),max(.25,f*.25))
            mask = cv2.resize(blurred,(w,h))
        elif f<0:
            mask = np.clip((mask-.5)*(1-f*.1)+.5,0.,1.)
    elif kind in ("luma","color"):
        mask = _range(doc,m)
    elif kind=="paint":
        mask = np.zeros((h,w),np.float32)
    else:
        sx,sy = m["start"]
        dx,dy = m["end"][0]-sx, m["end"][1]-sy
        xx = np.linspace(0,1,w,dtype=np.float32)[None,:]-sx
        yy = np.linspace(0,1,h,dtype=np.float32)[:,None]-sy
        if kind=="radial":
            d = np.sqrt((xx/max(.002,abs(dx)))**2+(yy/max(.002,abs(dy)))**2)
            mask = _smooth((1.-d)/max(.001,m["feather"]*.01))
        else:
            span = max((dx*w)**2+(dy*h)**2,1.e-8)
            t = (xx*(dx*w*w)+yy*(dy*h*h))/span
            mask = _smooth(.5+(.5-t)/max(.005,m["feather"]/45.))
    if m["inverse"]:
        mask = 1.-mask
    qualifier=m.get("qualifier","none")
    if qualifier!="none":
        # Refine the generated region before brush refinements. The operation
        # affects only this layer, never the stored mask of another layer.
        second=(_range(doc,{**m,"kind":"luma"}) if qualifier=="luma"
                else _selection(doc,qualifier))
        if m["combine"]=="intersect":
            mask*=second
        elif m["combine"]=="subtract":
            np.subtract(1.,second,out=second)
            mask*=second
        else:
            np.maximum(mask,second,out=mask)
        del second
    if m["brushes"]:
        from .retouch import _stroke_roi
        for stroke in m["brushes"]:
            (x,y,r,b),brush = _stroke_roi(mask.shape,stroke)
            target = mask[y:b,x:r]
            if stroke["mode"]=="erase":
                target *= 1.-brush
            else:
                target += brush*(1.-target)
    if doc.alpha is not None:
        mask[doc.alpha<=0] = 0.
    mask*=m["opacity"]*.01
    return np.clip(mask,0.,1.,out=mask).astype(np.float32,copy=False)


def _adjust(block,p,radius):
    from .engine import linear_to_srgb,srgb_to_linear
    if p["exposure"] or p["temperature"] or p["tint"]:
        t,b = p["temperature"]*.003,p["tint"]*.001
        gain = np.exp(np.array([t+b,-2*b,-t+b],np.float32))
        gain *= (2.**p["exposure"])/float(gain@LUMA)
        v = linear_to_srgb(srgb_to_linear(block)*gain)
    else:
        v = block.copy()
    y = np.clip(v@LUMA,0.,1.)
    if p["texture"]:
        low = cv2.GaussianBlur(y,(0,0),radius)
        v += ((y-low)*p["texture"]*.01)[...,None]
    if p["saturation"]:
        v += (v-y[...,None])*(p["saturation"]*.01)
    if p["highlights"] or p["shadows"]:
        v += (p["shadows"]*.004*np.sqrt(y)*(1-y)**2+p["highlights"]*.0022*y**3)[...,None]
    if p["contrast"]:
        v = (v-.5)*(1.+p["contrast"]*.009)+.5
    return np.clip(v,0.,1.)


def apply_layers(doc,rgb,masks,checkpoint=lambda:None):
    result = rgb
    radius = max(.35,doc.width*.0012)
    for m in masks:
        p = m["adjust"]
        if not m["enabled"] or not m["opacity"] or not any(p.values()):
            continue
        checkpoint()
        mask = weight(doc,m)
        if result is rgb:
            result = rgb.copy()
        margin = int(4*radius+3) if p["texture"] else 0
        # A separate destination keeps texture kernels at strip boundaries honest.
        src = result.copy() if margin else result
        for y in range(0,doc.height,320):
            checkpoint()
            b = min(doc.height,y+320)
            mix = mask[y:b,:,None]
            if not np.any(mix):
                continue
            start = max(0,y-margin)
            changed = _adjust(src[start:b+margin],p,radius)[y-start:b-start]
            result[y:b] += (changed-result[y:b])*mix
    return result


def schema():
    point = {"type":"array","minItems":2,"maxItems":2,"items":{"type":"number","minimum":0,"maximum":1}}
    pct = {"type":"number","minimum":0,"maximum":100}
    brush = {"type":"object","required":["points","mode","radius"],"additionalProperties":False,
        "properties":{"mode":{"enum":["add","erase"]},"strength":{"type":"number","minimum":0,"maximum":1},
                      "radius":{"type":"number","minimum":.00001,"maximum":.5},
                      "points":{"type":"array","items":point,"minItems":1,"maxItems":2000}}}
    return {"type":"array","maxItems":MAX_MASKS,"items":{"type":"object","required":["kind"],
        "additionalProperties":False,"properties":{
            "qualifier":{"enum":list(QUALIFIERS)},"combine":{"enum":list(COMBINE)},
            "kind":{"enum":list(KINDS)},"name":{"type":"string","minLength":1,"maxLength":60},
            "enabled":{"type":"boolean"},"inverse":{"type":"boolean"},"start":point,"end":point,
            **{k:pct for k in ("opacity","feather","low","high","tolerance")},
            "adjust":{"type":"object","additionalProperties":False,
                      "properties":{k:{"type":"number","minimum":a,"maximum":b} for k,(a,b) in RANGES.items()}},
            "brushes":{"type":"array","maxItems":500,"items":brush}}}}
