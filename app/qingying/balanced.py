"""Image-aware portrait recipe. Independent experimental module; no learned assets."""
import numpy as np
from .recipe import validate_params, GEOMETRY_PARAMS
from .engine import linear_to_srgb
def balanced_params(doc, mask, strength=65., reshape=0.):
    strength=float(strength); reshape=float(reshape)
    if not np.isfinite([strength,reshape]).all() or not 0<=strength<=100 or not 0<=reshape<=100:
        raise ValueError("strength and reshape must be 0..100")
    rgb=np.clip(linear_to_srgb(doc.rgb),0,1); lum=rgb@np.array([.2126,.7152,.0722],np.float32)
    selected=np.asarray(mask)>.5
    sample=lum[selected] if np.any(selected) else lum.ravel()
    med=float(np.median(sample)); q98=float(np.percentile(rgb.max(axis=2),98))
    # Move only toward a broad acceptable band, never force every skin to one tone.
    target=np.clip(med,.36,.66)
    exposure=float(np.clip(np.log2(max(target,.01)/max(med,.01))*.7,-.30,.30))
    # Avoid global lift in bright frames; shadows can be handled independently.
    if q98>.94: exposure=min(exposure,0.)
    a=strength/100.; shape=reshape/100.
    p={"skin_algorithm_version":3,"skin_smooth":60*a,"skin_detail":72,
       "skin_uniform":28*a,"skin_redness":12*a,"skin_shine":25*a,
       "skin_blemish":35*a,"skin_wrinkles":0,
       "under_eye":20*a,"nasolabial":8*a,"eye_detail":10*a,
       "skin_brighten":max(0.,(.53-med)*35)*a,
       "exposure":exposure*a,"highlights":-max(0.,q98-.88)*90*a,
       "shadows":max(0.,.40-med)*45*a,"vibrance":3*a,
       "face_slim":25*shape,"eye_size":12*shape,"nose_width":-18*shape}
    if strength==0:
        p={k:v for k,v in p.items() if k in GEOMETRY_PARAMS or k=="skin_algorithm_version"}
    return validate_params(p),{"skin_median":med,"frame_q98":q98,"strength":strength,"reshape":reshape}

