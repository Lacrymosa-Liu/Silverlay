"""Transient, detail-preserving slider feedback.

A gesture starts from one immutable, completely rendered sRGB image. A small
render may estimate a *change*, never supply the displayed pixels by itself.
The resulting patch is a display overlay, not a document or an edit target.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
from PySide6.QtGui import QImage

from . import display_color, engine
from .preview_cache import WARP, FINISH
from .recipe import default_params
from . import hair_specs
from .styles import resolve_style_params


@dataclass(frozen=True)
class Patch:
    image: QImage
    # Half-open source-pixel corners in the currently rendered image.
    area: tuple[int,int,int,int]


def visible_area(canvas):
    """Return the rendered part actually on screen, with a small pan margin."""
    source=canvas.source_after
    if source is None or source.isNull() or source.hasAlphaChannel():
        return
    rect=canvas.image_rect()
    if rect.isEmpty():
        return
    w,h=source.width(),source.height()
    x0=max(0,math.floor(-rect.left()*w/rect.width())-12)
    x1=min(w,math.ceil((canvas.width()-rect.left())*w/rect.width())+12)
    y0=max(0,math.floor(-rect.top()*h/rect.height())-12)
    y1=min(h,math.ceil((canvas.height()-rect.top())*h/rect.height())+12)
    if x1<=x0 or y1<=y0 or (x1-x0)*(y1-y0)>4_300_000:
        return
    return x0,y0,x1,y1


def _rgb(source,area):
    """Read-only slice. The GUI canvas keeps owning the canonical QImage."""
    x0,y0,x1,y1=area
    if source.format()!=QImage.Format.Format_RGB888:
        raise ValueError("Slider feedback requires sRGB RGB888")
    pixels=np.frombuffer(source.constBits(),dtype=np.uint8).reshape(source.height(),source.bytesPerLine())
    return pixels[y0:y1,x0*3:x1*3].reshape(y1-y0,x1-x0,3)


def _gains(p):
    tint=p["tint"]*.01
    temp=p["temperature"]*.01
    gains=np.exp(np.array([temp*.30+tint*.10,-tint*.20,-temp*.30+tint*.10],np.float32))
    return gains*(2.**p["exposure"]/float(gains @ np.array([.2126,.7152,.0722],np.float32)))


def _lut(base,target):
    # Approximate the effect of a light change on the already retouched
    # result, including its masked skin, grain, edge contrast and geometry.
    steps=np.arange(256,dtype=np.float32)[:,None]/255.
    adjusted=engine.linear_to_srgb(engine.srgb_to_linear(steps)*(_gains(target)/_gains(base)))
    table=np.rint(np.clip(adjusted,0.,1.)*255.).astype(np.uint8)
    return table.reshape(256,1,3)


def _patch_delta(delta,size,area):
    """Interpolate *signed* corrections at original pixel centres."""
    w,h=size
    x0,y0,x1,y1=area
    if area==(0,0,w,h):
        return cv2.resize(delta,(w,h),interpolation=cv2.INTER_LINEAR)
    transform=np.array([[delta.shape[1]/w,0,(x0+.5)*delta.shape[1]/w-.5],
                        [0,delta.shape[0]/h,(y0+.5)*delta.shape[0]/h-.5]],np.float64)
    return cv2.warpAffine(delta,transform,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


_LIGHT=frozenset(("exposure","temperature","tint"))
_FILM_DRAG=_LIGHT|{"skin_smooth","skin_detail","skin_brighten","skin_shine","skin_blemish"}
_UNSAFE=WARP|FINISH|frozenset((*hair_specs.SURFACE,"raw_kelvin","film_stock","film_enabled","film_format_mm","film_grain",
                              "film_grain_seed","grade_scope","portrait_style","filter_style","lut_path",
                              "lens_tca"))


def _local_change(base,state):
    """Permit strength edits to a fixed, simple selection, never mask motion."""
    old=base.get("masks",[])
    new=state.get("masks",[])
    if not old or len(old)!=len(new) or {**base,"masks":new}!=state:
        return False
    count=0
    for a,b in zip(old,new):
        if a==b:
            continue
        if (a["kind"] not in ("radial","linear","paint") or a.get("qualifier","none")!="none"
                or {**a,"adjust":b["adjust"],"opacity":b["opacity"]}!=b):
            return False
        count+=1
    return count==1


def _simple_light(p,state):
    # On an otherwise unedited image, work from the original linear sensor
    # values. Lowering exposure can then reveal highlights clipped on screen.
    if any(v for k,v in state.items() if k!="face"):
        return False
    defaults=default_params()
    return all(k in _LIGHT or value==defaults.get(k) for k,value in p.items())


class DragFeedback:
    """Worker-owned estimation data scoped to a single mouse-down session."""
    def __init__(self,canvas,preview):
        self.source=canvas.source_after
        self.origin=canvas.precise_origin
        self.owner=preview
        self.area=visible_area(canvas)
        self.ready=bool(self.area and self.origin and self.origin[0] is preview
                        and not canvas.loading_name)
        self.proxy=None
        self.reference=None
        self.film_endpoints={}
        self.direction=None
        self.direction_pending=False
        self.sensor=None
        self.base_params=resolve_style_params(self.origin[1]) if self.ready else None
        self.cache=engine.RenderCache(max_bytes=5*1024**2)

    def matches(self,canvas,preview):
        return (self.ready and preview is self.owner and self.source is canvas.source_after and
                self.origin is canvas.precise_origin and self.area==visible_area(canvas) and
                not canvas.show_mask and not canvas.loading_name)

    def plan(self,params,state):
        """Require an unchanged mapping and identity for any difference pass."""
        _,base,previous,doc=self.origin
        local=previous!=state
        if local and not _local_change(previous,state):
            return
        a=self.base_params
        b=resolve_style_params(params)
        changed={k for k,v in b.items() if v!=a.get(k)}
        if changed and changed.issubset(hair_specs.SHAPE):
            # A relative inverse warp can be evaluated on the full-detail
            # display when the hair adjustment is the last spatial operation.
            # Leave complex geometry to the canonical renderer.
            from .geometry import has_geometry
            if (("hairline_auto" in changed and len(changed)>1)
                    or local or not state.get("face") or state.get("people") or state.get("frame")
                    or state["face"].get("face_count",1)!=1 or has_geometry(a,state)
                    or a["hairline_shift"] or a["lens_distortion"] or a["film_border"]!="none"
                    or a["film_date"] or a["film_leak"] or a["lut_amount"] and a["lut_path"]
                    or (self.source.width(),self.source.height())!=(doc.width,doc.height)):
                return
            return "hair_shape"
        if changed & _UNSAFE:
            return
        if (a["lut_amount"] and a["lut_path"] or b["lut_amount"] and b["lut_path"]
                or a["filter_style"]!="none"):
            return
        if (not a["film_enabled"] and not local and changed<=_LIGHT
                and a["grade_scope"]=="all" and not a["skin_protect"]
                and not state.get("masks")):
            if (self.source.width(),self.source.height())==(doc.width,doc.height) and _simple_light(a,state):
                return "source"
            return "light"
        if (state.get("liquify") or state.get("hair_cleanup") or state.get("hair_fill") or
                state.get("spots") or state.get("local_strokes") or a["film_border"]!="none" or
                a["film_date"] or a["film_leak"]):
            return
        if a["film_enabled"]:
            if not local and changed<={"film_amount"}:
                return "film"
            # A film response is not linear exposure. Use the same small
            # difference pass as skin edits, never the display-gain shortcut.
            if local or not (self.direction or changed<=_FILM_DRAG):
                return
        return "delta"

    def _small(self,params,state,cancel):
        if self.proxy is None:
            self.proxy=engine.prepare_preview(self.owner,472)
        image,_=engine.render_with_alpha(self.proxy,params,portrait_state=state,
                                         cancel_check=cancel,cache=self.cache)
        return image

    def _film_delta(self,amount,base,state,cancel):
        """Cache at most two responses for this one gesture on this frame.

        Interpolate towards a rendered endpoint starting at the exact image
        on screen. Subsequent grading may be nonlinear, so this estimate is
        only for dragging. Release always goes through the full pipeline.
        """
        start=self.base_params["film_amount"]
        if amount==start:
            return np.zeros(self.reference.shape,np.int16)
        end=100 if amount>start else 0
        if end not in self.film_endpoints:
            image=self._small({**base,"film_amount":float(end)},state,cancel)
            if image.shape!=self.reference.shape:
                return
            self.film_endpoints[end]=(image-self.reference)*255.
        weight=np.float32((amount-start)/(end-start))
        return np.rint(self.film_endpoints[end]*weight).astype(np.int16)

    def portrait(self,params,state,profile,clipping,cancel,render):
        """Keep moving landmarks out of an additive, low-resolution pass."""
        plan=self.plan(params,state)
        if plan:
            return self.estimate(plan,params,state,profile,clipping,cancel)
        # Geometry or more than one person may move during this gesture.
        # Only use a complete image at the current pixel grid. Never request
        # a second camera-size decode or stretch a draft into the loupe.
        doc=self.origin[3]
        if doc.width*doc.height>1800**2 or cancel():
            return
        rgb,alpha=render(doc,params,state)
        if (cancel() or alpha is not None or
                rgb.shape[:2]!=(self.source.height(),self.source.width())):
            return
        from .canvas import rgb_image
        x0,y0,x1,y1=self.area
        image=rgb_image(rgb[y0:y1,x0:x1])
        return Patch(display_color.preview_image(image,profile,clipping),self.area)

    def _light_from_source(self,doc,params,check):
        """Use at most one visible tile of 16-bit indices, even at 100%."""
        if self.sensor is None:
            x0,y0,x1,y1=self.area
            tile=doc.rgb[y0:y1,x0:x1]
            self.sensor=np.empty(tile.shape,np.uint16)
            for y in range(0,len(tile),144):
                check()
                index=np.clip(tile[y:y+144],0.,1.)
                index*=65535.
                np.rint(index,out=index)
                self.sensor[y:y+144]=index
        steps=np.linspace(0.,1.,65536,dtype=np.float32)[:,None]
        table=engine.linear_to_srgb(steps*_gains(params))
        np.clip(table,0.,1.,out=table)
        table=np.rint(table*255.).astype(np.uint8)
        pixels=np.empty(self.sensor.shape,np.uint8)
        for channel in range(3):
            check()
            pixels[...,channel]=table[self.sensor[...,channel],channel]
        return pixels

    def estimate(self,kind,params,state,profile,clipping,cancel):
        def check():
            if cancel():
                raise engine.RenderCancelled()
        check()
        _,base,previous,doc=self.origin
        source=_rgb(self.source,self.area)
        if kind=="source":
            colors=self._light_from_source(doc,params,check)
        elif kind=="light":
            colors=cv2.LUT(source,_lut(self.base_params,resolve_style_params(params)))
        elif kind=="hair_shape":
            from .hair_volume import feedback
            full=_rgb(self.source,(0,0,doc.width,doc.height))
            colors=feedback(doc,full,self.area,state["face"],self.base_params,
                            resolve_style_params(params),check)
            if colors is None:
                return
        else:
            if self.reference is None:
                if kind=="film" or self.direction:
                    self.proxy=engine.prepare_preview(self.owner,352)
                self.reference=self._small(base,previous,cancel)
            check()
            if kind=="film":
                delta=self._film_delta(params["film_amount"],base,previous,cancel)
                if delta is None:
                    return
            else:
                incoming=self._small(params,state,cancel)
                if incoming.shape!=self.reference.shape:
                    return
                delta=np.rint((incoming-self.reference)*255.).astype(np.int16)
            check()
            scaled=_patch_delta(delta,(self.source.width(),self.source.height()),self.area)
            check()
            colors=cv2.add(source,scaled,dtype=cv2.CV_8U)
        check()
        h,w=colors.shape[:2]
        image=QImage(colors.data,w,h,3*w,QImage.Format.Format_RGB888).copy()
        screen=display_color.preview_image(image,profile,clipping)
        check()
        return Patch(screen,self.area)
