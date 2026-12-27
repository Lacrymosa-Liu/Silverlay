"""Targeted facial proposals: no aesthetic scoring, automatic template, or network calls."""
import copy
import hashlib
import json
import math

# Existing Qingying engine operations only. Values are parameter units, not millimetres.
LIMITS = {'face_width': 12, 'jaw_width': 12, 'chin_length': 15,
          'forehead_height': 12, 'face_length': 10}
DIRECTIONS = {'face_width': 'positive widens, negative narrows',
 'jaw_width': 'positive widens lower jaw, negative narrows',
 'chin_length': 'positive lengthens chin, negative shortens',
 'forehead_height': 'positive raises forehead, negative lowers',
 'face_length': 'positive lengthens face, negative shortens'}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def fingerprint(face):
    return hashlib.sha256(json.dumps(face, sort_keys=True, allow_nan=False).encode()).hexdigest()


def context(face, width, height, source_hash, revision):
    points = face.get('landmarks', []) if isinstance(face, dict) else []
    if len(points) != 478 or any(len(p) != 2 or any(not finite(v) or not 0 <= v <= 1 for v in p) for p in points):
        raise ValueError('478 valid local landmarks required')
    p = [(x * (width-1), y * (height-1)) for x, y in points]
    dist = lambda a,b: math.hypot(p[a][0]-p[b][0],p[a][1]-p[b][1])
    fw, fh = dist(234,454), dist(10,152)
    issues=[]
    if fw < 120 or fh < 120: issues.append('face_too_small_for_targeted_geometry')
    # Apparent projection asymmetry is not anatomical asymmetry or a beauty score.
    l,r=dist(1,234),dist(1,454)
    projection=abs(l-r)/max(l+r,1)
    if projection > .22: issues.append('possible_pose_or_occlusion_review_required')
    return {'source_sha256':source_hash,'revision':revision,'face_token':fingerprint(face),
        'eligible':not issues,'quality_warnings':issues,
        'measurements':{'projected_face_width_px':fw,'projected_face_height_px':fh,
            'projected_width_height_ratio':fw/max(fh,1),'projection_asymmetry_proxy':projection},
        'measurement_note':'2D image projections only; not bone measurements or attractiveness targets.',
        'operations':{k:{'max_abs_delta':v,'direction':DIRECTIONS[k]} for k,v in LIMITS.items()},
        'limitations':['symmetric controls only','no semantic hair/background mask',
            'landmark quality alone cannot prove no occlusion','review every preview'],
        'planner_instruction': 'Inspect the original full image and face crop before proposing. '
            'Use user preference and visible evidence, never a universal golden ratio. '
            'Do not automatically narrow every face. Choose at most two independent operations. '
            'Do not correct apparent asymmetry caused by pose with symmetric sliders. '
            'If pose, occlusion or identity preservation is uncertain, abstain. '
            'No claim of real anatomy or personality. Return schema_version=1, source_sha256, '
            'revision, face_token, observed_image=true, provenance={kind,model}, '
            'observations=[nonempty strings], abstain_reason=string, '
            'operations=[{id,delta,reason,evidence}]. No arbitrary coordinates or code.'}


def candidates(plan, ctx, current):
    if not isinstance(plan,dict): raise ValueError('proposal must be an object')
    expected={'schema_version','source_sha256','revision','face_token','observed_image',
              'provenance','observations','abstain_reason','operations'}
    if set(plan)!=expected or plan['schema_version']!=1: raise ValueError('invalid proposal schema')
    for key in ('source_sha256','revision','face_token'):
        if plan[key]!=ctx[key]: raise ValueError('stale proposal: '+key)
    if plan['observed_image'] is not True: raise ValueError('actual image review required')
    pr=plan['provenance']
    if not isinstance(pr,dict) or set(pr)!={'kind','model'} or pr['kind'] not in ('external_visual_model','human_review') or not isinstance(pr['model'],str) or not pr['model'].strip():
        raise ValueError('explicit provenance required; rule heuristics are not model inference')
    if not isinstance(plan['observations'],list) or not 1<=len(plan['observations'])<=10 or any(not isinstance(s,str) or not s.strip() or len(s)>1000 for s in plan['observations']):
        raise ValueError('specific visual observations required')
    reason=plan['abstain_reason']; ops=plan['operations']
    if not isinstance(reason,str) or not isinstance(ops,list) or len(ops)>2: raise ValueError('invalid operations')
    if reason:
        if ops: raise ValueError('abstention cannot contain edits')
        return {'status':'abstained','reason':reason,'candidates':[{'id':'original','patch':{}}]}
    if not ops:
        return {'status':'no_change_recommended','candidates':[{'id':'original','patch':{}}]}
    if not ctx['eligible']: raise ValueError('geometry blocked: '+','.join(ctx['quality_warnings']))
    if current.get('portrait_style','none') not in ('none','',None):
        raise ValueError('flatten or disable active portrait style before targeted geometry')
    ids=set(); deltas={}
    for op in ops:
        if not isinstance(op,dict) or set(op)!={'id','delta','reason','evidence'}: raise ValueError('invalid operation')
        key=op['id']; value=op['delta']
        if key not in LIMITS or key in ids: raise ValueError('unsupported or duplicate operation')
        if not finite(value) or not 0<abs(value)<=LIMITS[key]: raise ValueError('delta exceeds conservative proposal limit')
        if any(not isinstance(op[k],str) or not op[k].strip() or len(op[k])>1000 for k in ('reason','evidence')): raise ValueError('reason and evidence required')
        baseline=current.get(key,0)
        if not finite(baseline) or abs(baseline)>LIMITS[key]: raise ValueError('existing geometry needs manual review first')
        if abs(baseline+value)>LIMITS[key]: raise ValueError('cumulative geometry limit exceeded')
        ids.add(key); deltas[key]=value
    if current.get('face_slim',0): raise ValueError('existing face_slim must be reviewed before independent contour edits')
    result=[{'id':'original','patch':{}}]
    for label,scale in [('light',.5),('proposed',1.)]:
        result.append({'id':label,'patch':{k:current.get(k,0)+v*scale for k,v in deltas.items()}})
    return {'status':'proposed_not_applied','provenance':pr,'candidates':result,
            'warning':'No aesthetic quality or identity guarantee; inspect hair/background and choose explicitly.'}
