"""Opt-in, original-resolution guided-hair transaction. This module never writes to a live recipe."""
from __future__ import annotations
import copy
import hashlib
import json

import numpy as np

from .engine import render_with_alpha
from .hair import _stroke_coverage, apply_hair_cleanup
from .hair_candidates import footprint_is_clear
from .hair_guided_review import review_candidate
from .hair_masks import face_protect_mask, hair_edit_guard, remember_faces
from .geometry import has_geometry
from .recipe import validate_params, validate_portrait_state
from .styles import resolve_style_params

MAX_PIXELS = 6_000_000
STALE = '照片、配方或人脸保护已变化。为防止套用旧预览，请重新打开。'
REASONS = {
    'weak_or_unsteady':'发丝太淡或不连续。', 'ambiguous':'附近有不止一条可能的线。',
    'unsafe_footprint':'笔刷或取样带碰到保护区、透明边或画面边缘。',
    'unsafe_global_footprint':'原尺寸笔刷或取样带超出安全范围。',
    'protected_search':'附近没有连续的安全取样带。', 'bad_length':'请描一小段约 22 至 600 个原图像素的发丝。',
}
def value_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()

def pixels_fingerprint(doc):
    h = hashlib.blake2b(digest_size=24)
    for array in (doc.rgb, doc.alpha):
        if array is None:
            h.update(b'none'); continue
        a = np.ascontiguousarray(array)
        h.update(str((a.shape, a.dtype.str)).encode()); h.update(memoryview(a).cast('B'))
    return h.digest()

def strict_record(shape, state, faces):
    # Do not let remember_faces quietly drop an invalid active detection.
    active = list(faces or [])
    if active and face_protect_mask(shape, active)[1] != 'ok':
        raise ValueError('本次识别的人脸保护不完整，不提供沿线预览。')
    record = remember_faces(state, [*active, state.get('face')], allow_unprotected=False)
    mask, status, allowed = hair_edit_guard(shape, dict(state, hair_protect=record))
    if status != 'ok' or not allowed or mask is None or not np.any(mask):
        raise ValueError('没有完整可靠的人脸保护。沿线预览不会绕过眉眼保护。')
    return record, np.asarray(mask, dtype=bool)

class GuidedHairSession:
    """Two-phase review. prepare and preview are pure with respect to the editor.
    take() rechecks the exact rendered recipe and returns a copy once; the GUI is
    the only caller that publishes it, after its dedicated confirmation button.
    """
    def __init__(self, doc, params, state, faces, mask_builder=None):
        self.clear()
        if doc is None or min(doc.width, doc.height) < 32 or doc.width*doc.height > MAX_PIXELS or max(doc.width,doc.height)>8192:
            raise ValueError('实验预览仅支持 600 万像素以内、最长边不超过 8192 的原图；不会降采样后直接写入。')
        if (doc.metadata.get('original_width',doc.width),doc.metadata.get('original_height',doc.height)) != (doc.width,doc.height):
            raise ValueError('不能用降采样代理图确认写入，请打开原尺寸照片。')
        self.doc = doc
        self._params = validate_params(params)
        self._state = validate_portrait_state(state)
        self._effective = p = resolve_style_params(self._params)
        if p['hair_cleanup_amount'] <= 0:
            raise ValueError('去碎发整体力度为 0，请先自行设置力度；不会自动启用已有笔画。')
        if len(self._state['hair_cleanup']) >= 200:
            raise ValueError('去碎发已达到 200 笔上限。')
        if (has_geometry(p, self._state) or self._state.get('frame') or p['hairline_shift']
                or self._state['hair_fill'] and p['hair_fill_amount']
                or p['filter_style'] != 'none' and p['filter_amount']
                or p['film_border'] != 'none' or p['film_date'] or p['film_leak']):
            raise ValueError('当前有变形、裁切、发缝填充或后置滤镜/胶片叠加，无法保证原图选区与最终输出完全一致；本次不修改。')
        if doc.alpha is not None and (doc.alpha.shape != (doc.height,doc.width) or
                not np.isfinite(doc.alpha).all() or doc.alpha.min()<0 or doc.alpha.max()>1):
            raise ValueError('原图透明通道无效。')
        self._record, self.guard = strict_record((doc.height, doc.width), self._state, faces)
        self._source = pixels_fingerprint(doc)
        self._mask = mask_builder(doc, self._state, self._params) if mask_builder else None
        self.before, a = self._render(self._state)
        if not self._same_alpha(a): raise ValueError('原尺寸透明通道不一致。')
        self.before.setflags(write=False)
        self.alpha = None if a is None else a.view()
        if self.alpha is not None: self.alpha.setflags(write=False)
        self.guard.setflags(write=False)
        self._blocked = self.guard if a is None else (self.guard | (a<1.))
        self._context = value_hash([self._params,self._state,faces or [],doc.path,doc.source_hash,doc.metadata])

    def _render(self, state):
        return render_with_alpha(self.doc,self._params,portrait_mask=self._mask,portrait_state=state)

    def _same_alpha(self, other):
        a = self.doc.alpha
        return (a is None and other is None) or (a is not None and other is not None and np.array_equal(a, other))

    def clear(self):
        self._candidate = None
        self._stroke = None
        self._after_hash = None
        self.changed_pixels = 0

    @property
    def stroke(self):
        return copy.deepcopy(self._stroke)

    def preview(self, guide_xy, radius_px):
        self.clear()  # A failed replacement always invalidates the previous one.
        q = np.asarray(guide_xy, dtype=float); r = float(radius_px)
        h, w = self.before.shape[:2]
        if (q.ndim!=2 or q.shape[1]!=2 or not 2<=len(q)<=256 or not np.isfinite(q).all()
               or not np.isfinite(r) or not 1<=r<=15 or not .0001<=r/w<=.02
               or np.any(q<0) or np.any(q>=[w,h]) or np.linalg.norm(np.diff(q,axis=0),axis=1).sum()>600):
            raise ValueError('请在原图内画一段不超过 600 像素的短线，使用适合的笔宽。')
        pad = int(np.ceil(12+3*r))
        x,y = np.maximum(np.floor(q.min(0)).astype(int)-pad,0)
        X,Y = np.minimum(np.ceil(q.max(0)).astype(int)+pad+1,[w,h])
        box = (int(x),int(y),int(X),int(Y))
        rough = {'points':(q/[w-1,h-1]).tolist(),'radius':r/w,'strength':1.}
        if not footprint_is_clear((h,w),rough,self._blocked,box):
            raise ValueError('粗描或其取样带触及眉眼、其他保护区或透明像素；未生成建议。')
        prop = review_candidate(self.before,q,r,box,self._blocked,guard_status='ok',alpha=self.alpha)
        s = prop['suggestion']
        if s is None:
            raise ValueError(REASONS.get(prop['status'],'这一段没有可靠的贴线建议。')+' 可重画或取消。')
        (u,v,U,V),cov,_ = _stroke_coverage((h,w),np.asarray(s['points'],np.float32),s['radius'])
        if u==0 or v==0 or U==w or V==h:
            raise ValueError('原图边缘没有完整取样空间。')
        # Conservative: for near-opaque pixels, the old renderer's near-one
        # tolerance is slightly weaker than this tool. Never let that mismatch
        # enter even the solver work rectangle during assisted review.
        if self.alpha is not None and np.any((self.alpha[v:V,u:U]<1) & (self.alpha[v:V,u:U]>=.999999)):
            raise ValueError('供体附近存在亚透明像素，本次不修补。')
        proposed = copy.deepcopy(self._state)
        proposed['hair_protect'] = copy.deepcopy(self._record)
        proposed['hair_cleanup'].append(copy.deepcopy(s))
        proposed = validate_portrait_state(proposed)
        after, alpha = self._render(proposed)
        if not self._same_alpha(alpha): raise ValueError('透明通道变化，本次不应用。')
        # Compare full-resolution frames, not only a crop. A changed guard on old
        # strokes or any downstream spill makes the proposal unusable.
        diff = np.any(after != self.before, axis=2)
        legal = (cov>0) & ~self._blocked[v:V,u:U]
        count = np.count_nonzero(diff)
        if count != np.count_nonzero(diff[v:V,u:U] & legal):
            raise ValueError('影响超出了这一笔的选区，已拒绝整笔。')
        if not count or not np.any(np.rint(after[v:V,u:U]*255)!=np.rint(self.before[v:V,u:U]*255)):
            raise ValueError('实际渲染没有可见变化，不能确认空笔画。')
        # Also reject a re-render which changes *other*, overlapping old strokes:
        # verify the promised delta is exactly one current NS operation.
        expected = apply_hair_cleanup(self.before,{'hair_cleanup':[
            {**s,'strength':s['strength']*self._effective['hair_cleanup_amount']/100.}]}, self.alpha,self._blocked)
        if not np.array_equal(after,expected):
            raise ValueError('完整配方与单笔修补结果不同，已拒绝。')
        self._candidate = proposed; self._stroke = copy.deepcopy(s)
        self._after_hash = hashlib.sha256(memoryview(after).cast('B')).digest()
        self.changed_pixels = int(count)
        after.setflags(write=False)
        return after

    def take(self,doc,params,state,faces):
        candidate,expected = self._candidate,self._after_hash
        self.clear()  # even a stale attempt consumes the permit
        if candidate is None: raise ValueError('必须先查看有效的单笔修补预览。')
        if (doc is not self.doc or self._context!=value_hash([validate_params(params),validate_portrait_state(state),
                faces or [],doc.path,doc.source_hash,doc.metadata]) or pixels_fingerprint(doc)!=self._source):
            raise ValueError(STALE)
        record,guard = strict_record(self.before.shape[:2],validate_portrait_state(state),faces)
        if record!=self._record or not np.array_equal(guard,self.guard): raise ValueError(STALE)
        after,alpha=self._render(candidate)
        if (not self._same_alpha(alpha) or hashlib.sha256(memoryview(after).cast('B')).digest()!=expected):
            raise ValueError('最终渲染与已看的预览不一致。请重新预览。')
        return copy.deepcopy(candidate)
