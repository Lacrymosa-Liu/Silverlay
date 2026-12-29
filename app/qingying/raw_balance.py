"""Camera white balance, sensor re-development and neutral-patch picking.

Only a target correlated colour temperature is a recipe setting. Every file
supplies its own camera matrix and gains. Kelvin changes go through LibRaw's
sensor pipeline, never a diagonal multiplier on the developed sRGB image.
"""
from __future__ import annotations

from functools import lru_cache
import math
import struct
from pathlib import Path

import cv2
import numpy as np

MIN_K, MAX_K = 2000, 12000
PRESETS = ((2850,"白炽灯"),(3200,"钨丝灯"),(4000,"冷白灯"),(5500,"日光"),
           (6000,"闪光灯"),(6500,"阴天"),(7500,"阴影"))
# Linear sRGB to CIE XYZ (D65). This precision follows the LibRaw transform.
_XYZ = np.array(((.412453,.357580,.180423),(.212671,.715160,.072169),(.019334,.119193,.950227)))
_LACK = "此照片缺少可用的 RAW 色温校准，请使用相对色温和色调"


class CalibrationError(ValueError):
    """The chosen white balance is unavailable, but the source may be valid."""


def _planck(k):
    """Kang et al. (2002) approximation to the Planckian locus, CIE xy."""
    q = 1000. / k
    if k > 4000:
        x = ((-3.0258469*q + 2.1070379)*q + .2226347)*q + .24039
        y = ((3.081758*x - 5.8733867)*x + 3.75112997)*x - .37001483
    else:
        x = ((-.2661239*q - .2343589)*q + .8776956)*q + .179910
        if k <= 2222:
            y = ((-1.1063814*x - 1.3481102)*x + 2.18555832)*x - .20219683
        else:
            y = ((-.9549476*x - 1.37418593)*x + 2.09137015)*x - .16748867
    return x,y


def illuminant(k):
    """A smooth transition from incandescent to the CIE daylight locus."""
    if not MIN_K <= k <= MAX_K:
        raise ValueError("RAW 色温需在 2000 至 12000 K 之间")
    x,y = _planck(k)
    if k > 4000:
        q = 1000. / k
        if k <= 7000:
            xd = ((-4.607*q + 2.9678)*q + .09911)*q + .244063
        else:
            xd = ((-2.0064*q + 1.9018)*q + .24748)*q + .237040
        yd = -3*xd*xd + 2.87*xd - .275
        t = min(1.,(k-4000.)/1000.)
        w = t*t*(3-2*t)
        x,y = x+w*(xd-x),y+w*(yd-y)
    return np.array((x/y,1.,(1.-x-y)/y))


def _uv(x,y):
    den = -2.*x+12.*y+3.
    return 4.*x/den,6.*y/den


@lru_cache(maxsize=1)
def _locus():
    return np.array([_uv(*_planck(k)) for k in range(MIN_K,MAX_K+1,10)])


def estimate_kelvin(xyz, *, tolerance=.02):
    """Nearest point in the CIE 1960 UCS. Do not label extreme casts as CCT."""
    if not np.isfinite(xyz).all() or min(xyz) <= 0:
        return None
    uv = _uv(*(xyz[:2]/xyz.sum()))
    squared = np.square(_locus() - uv).sum(axis=1)
    i = int(np.argmin(squared))
    if squared[i] > tolerance*tolerance:
        return None
    if i in (0, len(squared)-1) and squared[i] > .005**2:
        return None
    return MIN_K+10*i


def _gains(matrix, kelvin):
    response = matrix @ illuminant(kelvin)
    if np.min(response) < .01 or not np.isfinite(response).all():
        raise CalibrationError(_LACK)
    ratios = response.max()/response
    if np.max(ratios) > 16:
        raise CalibrationError(_LACK)
    return ratios


def calibration(raw, *, matrix=None):
    """Accept a three-colour camera only if its D65 factors agree with XYZ.

    Some formats expose zero matrices, two independent greens or an embedded
    matrix inconsistent with LibRaw's internal camera table. Such files can
    still be developed as shot, but must not advertise absolute Kelvin.
    """
    try:
        if raw.num_colors != 3 or not raw.color_desc.startswith(b"RGB"):
            return {}
        a = np.asarray(raw.camera_whitebalance, dtype=float)
        d = np.asarray(raw.daylight_whitebalance, dtype=float)
        m = np.asarray(raw.rgb_xyz_matrix[:3] if matrix is None else matrix, dtype=float)
        if a.shape != (4,) or d.shape != (4,) or m.shape != (3,3):
            return {}
        if not (np.isfinite(a).all() and np.isfinite(d).all() and np.isfinite(m).all()):
            return {}
        if min(a[:3]) <= 0 or min(d[:3]) <= 0 or np.linalg.cond(m) > 30.:
            return {}
        if a[3] and not math.isclose(a[3],a[1],rel_tol=.01):
            return {}
        gains = a[:3]/a[1]
        if gains.max()/gains.min() > 16:
            return {}
        daylight = m @ _XYZ.sum(axis=1)
        if min(daylight) < .01 or not np.allclose(daylight[1]/daylight, d[:3]/d[1], rtol=.012, atol=0.):
            return {}
        for k in (MIN_K,MAX_K):
            _gains(m,k)
        estimate = estimate_kelvin(np.linalg.solve(m,1./gains))
        info = {"camera_wb_gains":gains.tolist(),"raw_wb_matrix":m.tolist()}
        if estimate is not None:
            info["camera_wb_kelvin"] = int(round(estimate/50.)*50)
        return info
    except (AttributeError,IndexError,TypeError,ValueError,OverflowError,np.linalg.LinAlgError):
        return {}


def _dng_matrix(tags):
    """DNG 1.x, camera colour calibration tags in the first IFD."""
    def value(code, count, kind):
        tag = tags[code]
        if tag.count != count or tag.dtype.name != kind or len(tags.getall(code)) != 1:
            raise ValueError("Invalid calibration tag")
        return tag.value

    def rational(code, matrix=False):
        data = value(code, 9 if matrix else 3, "SRATIONAL" if matrix else "RATIONAL")
        terms = np.asarray(data, dtype=float).reshape(-1, 2)
        if np.any(terms[:, 1] <= 0):
            raise ValueError("Invalid DNG rational")
        ratios = terms[:, 0] / terms[:, 1]
        return ratios.reshape(3, 3) if matrix else ratios

    if value(50706, 4, "BYTE")[0] != 1:
        return None
    # D65 (21) may be the first or the second reference illuminant.
    slots = [i for i in (0, 1) if 50778 + i in tags and value(50778 + i, 1, "SHORT") == 21]
    if len(slots) != 1:
        return None
    slot = slots[0]
    # DNG spec, Mapping Camera Color Space to CIE XYZ: AB * CC * CM.
    # Use the embedded profile only. Do not infer a matrix from a model name.
    matrix = rational(50721 + slot, True)
    if 50723 + slot in tags:
        if 50931 in tags or 50932 in tags:
            # Unmatched calibration/profile signatures require a different CC.
            if tags.valueof(50931, "") != tags.valueof(50932, ""):
                return None
        matrix = rational(50723 + slot, True) @ matrix
    if 50727 in tags:
        balance = rational(50727)
        if balance.min() <= 0:
            return None
        matrix *= balance[:, None]
    neutral = rational(50728)
    if neutral.min() <= 0:
        return None
    return matrix, neutral[1] / neutral


def dng_calibration(path, raw):
    """Recover missing DNG calibration only when the active decoder agrees.

    LibRaw may expose a zero or unrelated model XYZ matrix while using a
    valid embedded DNG profile. Verify both the as-shot neutral and the
    complete camera-to-sRGB transform in addition to the daylight factors.
    """
    from rawpy import LibRawError
    try:
        import tifffile
        with tifffile.TiffFile(path) as file:
            result = _dng_matrix(file.pages[0].tags)
        if result is None:
            return {}
        matrix, gains = result
        info = calibration(raw, matrix=matrix)
        if not info or not np.allclose(gains, info["camera_wb_gains"], rtol=.002, atol=0.):
            return {}
        camera = np.asarray(raw.color_matrix, dtype=float)
        if camera.shape != (3, 4) or np.any(camera[:, 3] != 0.):
            return {}
        response = matrix @ _XYZ
        response /= response.sum(axis=1, keepdims=True)
        if not np.allclose(camera[:, :3] @ response, np.eye(3), rtol=0., atol=.001):
            return {}
        return info
    except (ImportError, OSError, EOFError, AttributeError, KeyError, TypeError, IndexError, struct.error,
            ValueError, RuntimeError, ArithmeticError, LibRawError):
        # Optional metadata must never prevent a valid as-shot decode.
        return {}


def available(doc):
    meta = getattr(doc,"metadata",doc)
    return bool(isinstance(meta,dict) and meta.get("raw") and "raw_wb_matrix" in meta
                and "camera_wb_gains" in meta)


def settings(meta, kelvin):
    """Give LibRaw gains in sensor order. The default path is unchanged."""
    if not kelvin:
        return {"use_camera_wb":True}
    if not available(meta):
        raise CalibrationError(_LACK)
    gains = _gains(np.asarray(meta["raw_wb_matrix"]),kelvin)
    return {"use_camera_wb":False,"user_wb":[*gains.tolist(),float(gains[1])]}


def delivery_kelvin(item):
    """Return an eligible one-pass delivery target, otherwise keep both bases.

    A mask can depend on original pixels, even when its strength is small.
    Limit this shortcut to global controls and a final crop. Any unrecognized
    edit takes the ordinary path, which keeps the as-shot reference intact.
    """
    k = item.params.get("raw_kelvin")
    if not k:
        return 0
    from . import engine, recipe, sync
    if Path(item.path).suffix.lower() not in engine.RAW_EXTENSIONS:
        return 0
    if any(value for name,value in item.state.items() if name!="frame"):
        return 0
    # Adaptive grades sample unedited semantic probabilities. Keep the
    # as-shot reference available even on a one-pass RAW delivery job.
    if item.params.get("filter_style", "").startswith("auto_") and item.params.get("filter_amount"):
        return 0
    global_keys = set(sync.group_keys(("raw_balance","light","detail","color","look","film","optics")))
    defaults = recipe.default_params()
    if any(name not in global_keys and value != defaults.get(name) for name,value in item.params.items()):
        return 0
    return int(k)


def _fresh(doc,kelvin,check):
    """Re-decode with the same dimensions and source identity as the editor."""
    from . import engine
    meta = doc.metadata
    parent_ref = getattr(doc,"_analysis_source",None)
    parent = parent_ref() if parent_ref is not None else None
    size = (doc.width,doc.height)
    # The 960px fast view and 1800px editor normally share one camera decode.
    if (parent is not None and parent is not doc and parent.path == doc.path
            and parent.source_hash == doc.source_hash and available(parent)
            and max(parent.width,parent.height) <= 2300):
        rgb = develop(parent,kelvin,check)
        return cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
    check()
    src = Path(doc.path)
    before = src.stat()
    if not doc.source_hash or engine.hash_file(src) != doc.source_hash:
        raise ValueError("原片内容已变更，无法重新显影。请重新关联同一份原片。")
    check()
    full = (meta.get("original_width"),meta.get("original_height"))
    edge = max(size) if meta.get("raw_half_size") or size != full else None
    rgb,_,_,new_meta = engine._read_raw(src,proxy_edge=edge,raw_kelvin=kelvin)
    check()
    after = src.stat()
    if ((before.st_size,before.st_mtime_ns,before.st_ino) != (after.st_size,after.st_mtime_ns,after.st_ino)
            or new_meta.get("raw_wb_matrix") != meta["raw_wb_matrix"]):
        raise ValueError("原片或相机校准已变更，已停止显影")
    if size == full and rgb.shape[:2] != size[::-1]:
        raise ValueError("重新显影尺寸与项目不一致")
    if rgb.shape[:2] != size[::-1]:
        rgb = cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb,dtype=np.float32)


def develop(doc,kelvin,check):
    """Return an owned linear frame. Hold only the most recent extra WB.

    Keep unquantized previews and exact uint16 camera samples at native size.
    On a 26 MP photo the additional native cache is about 149 MiB. Do not
    cache large composites or transient resized RGB at full-frame precision.
    """
    prepared = doc.metadata.get("raw_decoded_kelvin")
    if prepared and kelvin != prepared:
        raise ValueError("交付显影与指定色温不一致，请重新读取原片")
    if not kelvin or prepared:
        return doc.rgb
    if not available(doc):
        raise CalibrationError(_LACK)
    check()
    key = (kelvin,doc.source_hash,id(doc.rgb),doc.rgb.shape)
    cache = getattr(doc,"_wb_cache",None)
    if cache and cache[0] == key:
        stored = cache[1]
        if stored.dtype == np.uint16:
            out = stored.astype(np.float32)
            out /= 65535.
            return out
        return stored.copy()
    doc._wb_cache = None
    del cache
    out = _fresh(doc,kelvin,check)
    check()
    if out.nbytes <= 36*1024**2:
        held = out.copy()
    elif (out.nbytes <= 336*1024**2 and out.shape[:2] ==
          (doc.metadata["original_height"],doc.metadata["original_width"])):
        held = np.empty(out.shape,dtype=np.uint16)
        for start in range(0,doc.height,128):
            check()
            strip = slice(start,start+128)
            held[strip] = np.rint(out[strip]*65535.)
    else:
        return out
    held.flags.writeable = False
    doc._wb_cache = (key,held)
    return out


def _median(doc,point,diameter):
    x,y = np.rint(np.clip(np.asarray(point,dtype=float),0.,1.)*[doc.width-1,doc.height-1]).astype(int)
    r = diameter//2
    region = (slice(max(0,y-r),y+r+1),slice(max(0,x-r),x+r+1))
    area = doc.rgb[region]
    pixels = area.reshape(-1,3)
    good = ((pixels.max(axis=1)<.99) & (pixels.min(axis=1)>.005))
    if doc.alpha is not None:
        good &= doc.alpha[region].ravel() >= .98
    if good.sum() < max(3,len(pixels)*.6):
        raise ValueError("取样处过亮、过暗或透明，请选择亮度适中的灰色区域")
    noisy = doc.metadata.get("raw") and (doc.metadata.get("iso_speed") or 0.) >= 6400
    if noisy and diameter >= 15:
        # Test the consistency of nine medians instead of rejecting a valid
        # high-ISO patch simply because individual sensor samples are noisy.
        grid = np.arange(len(pixels)).reshape(area.shape[:2])
        blocks = [block.ravel() for strip in np.array_split(grid,3)
                  for block in np.array_split(strip,3,axis=1)]
        medians = [np.median(pixels[idx[good[idx]]],axis=0) for idx in blocks
                   if good[idx].sum() >= max(3,len(idx)*.6)]
        if len(medians) < 7:
            raise ValueError("有效取样范围过小，请选择更均匀的灰色区域")
        pixels = np.asarray(medians)
    else:
        pixels = pixels[good]
    logs = np.log(pixels)
    ratios = logs[:,(0,2)] - logs[:,1,None]
    # Keep luminance variation, reject mixed chromaticities and narrow edges.
    err = np.max(np.abs(ratios-np.median(ratios,axis=0)),axis=1)
    stable = err <= .17
    if stable.sum() < max(3,len(pixels)*.7):
        if noisy and diameter < 31:
            raise ValueError("高感区域噪点较多，可选 31×31 并在均匀的灰色区域重试")
        raise ValueError("取样范围内颜色不一致，请缩小范围或更换灰色区域")
    return np.median(pixels[stable],axis=0).astype(float)


def neutral_patch(doc,point,diameter=7):
    """Propose absolute Kelvin plus a reversible relative green/magenta trim.

    Derive the source illuminant from unedited, camera-balanced pixels. The
    prediction below only seeds the fine trims. Rendering still re-develops
    all the sensor samples through LibRaw with the chosen white balance.
    """
    if diameter not in (3,7,15,31):
        raise ValueError("请选择 3、7、15 或 31 像素取样区域")
    neutral = _median(doc,point,diameter)
    patch = {}
    if available(doc):
        matrix = np.asarray(doc.metadata["raw_wb_matrix"],dtype=float)
        camera = np.asarray(doc.metadata["camera_wb_gains"],dtype=float)
        camera /= camera.min()
        c = matrix @ _XYZ
        c /= c.sum(axis=1,keepdims=True)
        source = (c @ neutral)/camera
        k = estimate_kelvin(np.linalg.solve(matrix,source),tolerance=.025)
        if k is None:
            raise ValueError("该区域偏色过强或超出 2000 至 12000 K，请改选中性灰")
        patch["raw_kelvin"] = k
        neutral = np.linalg.solve(c,source*_gains(matrix,k))
        if neutral.min() <= .002 or neutral.max() >= .995:
            raise ValueError("取样区域在重新显影后可能溢出，请选择较暗的灰色区域")
    r,g,b = np.log(neutral)
    temp = (b-r)/.006
    tint = (g-.5*(b+r))/.003
    if max(abs(temp),abs(tint)) > 100:
        raise ValueError("超出白平衡微调范围，请重新选择中性灰区域")
    return dict(patch,temperature=round(float(temp),1),tint=round(float(tint),1))


def automatic(doc):
    """Use the same conservative cast detector as one-click correction."""
    from .auto_meter import white_balance
    temp,tint,confidence = white_balance(doc)
    if confidence < .07:
        raise ValueError("缺少可靠的中性区域，已保留当前白平衡")
    return {"raw_kelvin":0,"temperature":round(temp,1),"tint":round(tint,1)},confidence
