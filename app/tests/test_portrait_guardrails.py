"""Synthetic isolation checks for the boundaries inspected on real photographs."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from qingying import eye_makeup, portrait, portrait_precision, portrait_scale, recipe


def _eyes(kind, rotation=0.):
    width, height = 332, 210
    photo = np.full((height, width, 3), (.65, .52, .48), np.float32)
    points = np.full((478, 2), [166., 76.], np.float32)
    points[[234, 454, 152, 10, 1]] = [[24, 93], [308, 93], [166, 205], [166, 7], [166, 142]]
    for (a, b), (u, v), cx in zip(eye_makeup._CORNERS, eye_makeup._LIDS, [93.5, 238.5]):
        points[[a, b, u, v]] = [[cx-32, 76], [cx+32, 76], [cx, 66], [cx, 86]]
        if kind == "bridge" or (kind == "one" and cx > 150):
            continue
        xx = np.arange(-42., 42.)
        if kind in ("upper", "eyelid"):
            yy = (54. if kind == "upper" else 69.)+.007*xx*xx
        else:
            yy = 146.-.008*xx*xx
        arc = np.rint(np.column_stack((xx+cx, yy))).astype(np.int32)
        ink = (.91, .89, .85) if kind == "upper" else (.39, .36, .39)
        cv2.polylines(photo, [arc], False, ink, 2)
    if kind not in ("cheeks", "eyelid"):
        cv2.line(photo, (150, 83), (182, 83), (.95, .87, .83), 2)
    if rotation:
        matrix = cv2.getRotationMatrix2D((166., 76.), rotation, 1.)
        photo = cv2.warpAffine(photo, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        points = cv2.transform(points[:, None, :], matrix)[:, 0, :]
    return photo, {"landmarks": (points/[width-1, height-1]).tolist()}


@pytest.mark.parametrize("kind", ["upper", "lower"])
@pytest.mark.parametrize("roll", [-12., 0., 13.])
def test_thin_or_reflective_frame_with_bridge_vetoes_shape(kind, roll):
    photo, face = _eyes(kind, roll)
    safety = eye_makeup.eye_safety(photo, face)
    assert not safety["eye_geometry_ok"] and safety["eye_frame_risk"] > .7
    assert safety["eye_visibility_left"] == safety["eye_visibility_right"] == 0.


@pytest.mark.parametrize("kind", ["bridge", "cheeks", "one", "eyelid"])
def test_single_line_or_lid_without_corresponding_bridge_is_insufficient(kind):
    photo, face = _eyes(kind)
    safety = eye_makeup.eye_safety(photo, face)
    assert safety["eye_geometry_ok"] and safety["eye_frame_risk"] < .1


def _face(x=.40, y=.38, cut=False):
    rng = np.random.default_rng(9)
    points = np.clip(.5+rng.normal(0., .21, (478, 2)), 0., 1.)*.1+[x, y]
    return {"bbox": [x, y, .1, .1], "landmarks": points.tolist(), "_crop_edge": cut}


def _same(a, b):
    return np.linalg.norm(np.subtract(a["bbox"], b["bbox"])[:2]) < .07


def _refine(original, options):
    trials = iter(options)
    portrait._refine_small_faces(original, 1000, 1000, lambda _: next(trials, []), _same,
                                 time.monotonic()+2.)


def test_displaced_small_face_needs_two_consistent_recoveries():
    first = _face(y=.34)
    faces = [_face(cut=True)]
    _refine(faces, [[first], [_face(y=.3403)]])
    assert faces == [first]
    faces = [_face(cut=True)]
    _refine(faces, [[first], []])
    assert not faces
    faces = [_face(cut=True)]
    _refine(faces, [[first], [_face(y=.42)]])
    assert not faces


def test_stable_small_face_preserves_exact_original_and_cannot_jump_to_neighbour():
    first = _face()
    faces = [first]
    _refine(faces, [[_face(y=.381)]])
    assert faces[0] is first
    neighbour = _face(x=.49)
    faces = [first, neighbour]
    _refine(faces, [[_face(x=.445)], [_face(x=.445)], [_face(x=.445)]])
    assert faces == [first, neighbour]


def _red_mark(span=580):
    h = w = span+100
    mid = w//2
    points = np.full((478, 2), [mid, mid], np.float32)
    points[[234, 454]] = [[mid-span*.5, mid], [mid+span*.5, mid]]
    face = {"landmarks": (points/[w-1, h-1]).tolist()}
    y, x = np.indices((h, w), np.float32)
    hot = np.exp(-.5*((x-mid)**2+(y-mid)**2)/(.018*span)**2)
    lab = np.stack([73.-14.*hot+.45*np.cos(y*.88), 9.+23.*hot, 17.-6.*hot], axis=2)
    img = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2RGB)
    tone = 1.-.45*hot
    texture = np.clip(1.-1.30*hot, .03, 1.)
    params = recipe.validate_params({"skin_guard": 97., "skin_red_spots": 72.})
    return img, tone, texture, face, params, mid


def test_broad_red_mark_repair_keeps_erased_core_and_donor_texture():
    rgb, tone, texture, face, params, m = _red_mark()
    saved = rgb.copy()
    out = portrait_precision.repair_spots(rgb, texture, face, params, tone=tone)
    assert out[m, m, 1]-rgb[m, m, 1] > .12
    assert np.std(out[m-6:m+6, m, 1]) > .001
    np.testing.assert_array_equal(rgb, saved)
    np.testing.assert_array_equal(out[:120], rgb[:120])
    tone[m-3:m+4, m-3:m+4] = texture[m-3:m+4, m-3:m+4] = 0.
    out = portrait_precision.repair_spots(rgb, texture, face, params, tone=tone)
    np.testing.assert_array_equal(out[m-3:m+4, m-3:m+4], rgb[m-3:m+4, m-3:m+4])


def test_broad_red_recovery_stays_smooth_at_high_resolution():
    rgb, tone, texture, face, params, m = _red_mark(1260)
    result = portrait_scale.bounded_edit(rgb, face, tone, texture, params, lambda: None, repair=True)
    center = result[m, m-17:m+18, 1]
    assert float(np.abs(np.diff(center)).max()) < .024
    assert result[m, m, 1] > rgb[m, m, 1]+.11


def test_glint_needs_a_neutral_peak_and_adjacent_dark_edge():
    base = np.full((85, 85, 3), [72., 11., 14.], np.float32)
    diffuse = base[..., 0].copy()
    base[40:46, 40:46] = [95., 3., 4.]
    assert portrait_precision._reflective_studs(base, diffuse, 530) is None
    base[46:48, 40:46, 0] = 48.
    support = portrait_precision._reflective_studs(base, diffuse, 530)
    assert support[43, 43] > .9 and support[46, 43] > .8
    base[40:46, 40:46] = [95., 30., 25.]
    assert portrait_precision._reflective_studs(base, diffuse, 530) is None

def test_recovered_group_member_needs_consistent_anatomy_not_just_box_overlap():
    first = _face()
    inconsistent = _face()
    # An ear-like nomination where the overall box is stable but every small
    # crop assigns its "eyes" and "mouth" to different local positions.
    inconsistent["landmarks"] = (np.asarray(first["landmarks"])+[.017, -.008]).tolist()
    assert not portrait._confirm_group_mesh(first, 1000, 1000, lambda _: [inconsistent], _same,
                                             time.monotonic()+2.)
    near = _face(y=.381)
    assert portrait._confirm_group_mesh(first, 1000, 1000, lambda _: [near], _same,
                                          time.monotonic()+2.)


def test_dense_pigment_blends_less_with_higher_freckle_protection():
    rng = np.random.default_rng(87)
    h = w = 404
    _, _, _, face, _, _ = _red_mark(304)
    skin = np.ones((h, w), np.float32)
    lab = np.full((h, w, 3), [65., 14., 17.], np.float32)
    for x in range(72, 338, 12):
        for y in range(88, 312, 11):
            cx, cy = (np.array([x, y])+rng.integers(-1, 2, size=2)).tolist()
            cv2.circle(lab, (cx, cy), 2, (58., 14.5, 17.5), -1)
    photo = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    def difference(guard):
        p = recipe.validate_params({"skin_blemish": 70, "freckle_guard": guard})
        result = portrait_precision.repair_spots(photo, skin, face, p, tone=skin)
        return float(np.abs(result-photo).sum())
    assert difference(0) > difference(65) > difference(100)


def test_manual_fringe_exclusion_is_local_and_preserves_blending():
    from qingying.skin_guard import _exclude_covered_hair
    raw=np.ones((80,80),np.float32)
    hair=np.zeros_like(raw)
    hair[:20]=.96
    hair[20:25]=np.linspace(.64,.28,5)[:,None]
    out=_exclude_covered_hair(raw,hair)
    assert np.all(out[:20]==0)
    assert np.all(out[25:]==1)
    assert np.all(np.diff(out[19:26,40])>=0)
    assert np.all(raw==1)


def test_semantic_face_partition_extends_tone_and_protects_eye_decorations(monkeypatch):
    from qingying import skin_guard,segmentation,engine
    from tests.test_studio_portrait import _face
    h=w=400
    face=_face()
    points=np.asarray(face["landmarks"],np.float32)*[w-1,h-1]
    oval=np.zeros((h,w),np.uint8)
    cv2.fillPoly(oval,[np.rint(points[portrait._OVAL]).astype(np.int32)],1)
    expanded=cv2.dilate(oval,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(65,65)))
    raw=portrait.make_skin_mask((h,w),face,[],precise=True)
    stack=np.zeros((h,w,6),np.uint8)
    stack[...,0]=255
    stack[expanded>0]=[0,0,0,255,0,0]
    # Hair along the upper edge must remain excluded.
    stack[:40]=[0,255,0,0,0,0]
    rgb=np.full((h,w,3),(.75,.51,.57),np.float32)
    eye=np.rint(points[portrait._LEFT_EYE].mean(0)).astype(int)
    stud=(int(eye[0]-15),int(eye[1]-23))
    cv2.circle(rgb,stud,2,(.97,.96,.96),-1)
    doc=engine.Document("semantic-fixture",engine.srgb_to_linear(rgb))
    monkeypatch.setattr(skin_guard,"analysis_image",lambda *a:rgb)
    monkeypatch.setattr(segmentation,"_semantic",lambda *a:(stack,None))
    refined,glints=skin_guard._semantic_face_partition(doc,face,raw)
    assert np.any((refined>.35)&(oval==0)&(expanded>0))
    assert np.max(refined[:39])==0.
    assert refined[eye[1],eye[0]]==raw[eye[1],eye[0]]
    assert glints is not None and glints[stud[1],stud[0]]>.5
    # Multiple adjacent people don't get expanded into each other.
    same,_=skin_guard._semantic_face_partition(doc,{**face,"face_count":2},raw)
    assert np.all(same<=raw)
    assert not np.any((same>.35)&(raw<.01))


def test_group_semantic_partition_uses_face_ownership_not_shared_skin(monkeypatch):
    from qingying import skin_guard,segmentation,engine
    from tests.test_studio_portrait import _face
    h,w=500,750
    left=_face(x=.33,width=.32,count=2)
    right=_face(x=.66,width=.32,count=2)
    def oval(f):
        result=np.zeros((h,w),np.uint8)
        pts=np.rint(np.asarray(f["landmarks"])*[w-1,h-1]).astype(np.int32)
        cv2.fillPoly(result,[pts[portrait._OVAL]],1)
        return result
    a,b=oval(left),oval(right)
    raw=portrait.make_skin_mask((h,w),left,[],precise=True)
    expanded=cv2.dilate(np.maximum(a,b),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(109,109)))
    stack=np.zeros((h,w,6),np.uint8)
    stack[...,0]=255
    stack[expanded>0]=[0,0,0,255,0,0]
    rgb=np.full((h,w,3),(.62,.47,.40),np.float32)
    doc=engine.Document("group-partition-fixture",engine.srgb_to_linear(rgb))
    monkeypatch.setattr(skin_guard,"analysis_image",lambda *args:rgb)
    monkeypatch.setattr(segmentation,"_semantic",lambda *args:(stack,None))
    safe,_=skin_guard._semantic_face_partition(doc,left,raw)
    owned,_=skin_guard._semantic_face_partition(doc,left,raw,[right])
    assert np.all(safe<=raw)
    assert np.any((owned>.35)&(raw<.01)&(a==0))
    assert np.all(owned[b>0]<=raw[b>0])
    da=cv2.distanceTransform(1-a,cv2.DIST_L2,5)
    db=cv2.distanceTransform(1-b,cv2.DIST_L2,5)
    assert np.all(owned[(db<=da)&(a==0)]<=raw[(db<=da)&(a==0)])


def test_large_semantic_region_does_not_accept_small_false_mesh_or_expand_unknown_neighbour(monkeypatch):
    from qingying import skin_guard,segmentation,engine
    from tests.test_studio_portrait import _face
    h,w=500,750
    face=_face(x=.40,width=.28,count=1)
    pts=np.rint(np.asarray(face["landmarks"])*[w-1,h-1]).astype(np.int32)
    oval=np.zeros((h,w),np.uint8)
    cv2.fillPoly(oval,[pts[portrait._OVAL]],1)
    raw=portrait.make_skin_mask((h,w),face,[],precise=True)
    # Simulate a connected adjacent person's skin which the detector missed.
    stack=np.zeros((h,w,6),np.uint8)
    stack[...,0]=255
    big=cv2.dilate(oval,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(95,95)))
    stack[big>0]=[0,0,0,255,0,0]
    rgb=np.full((h,w,3),(.7,.5,.45),np.float32)
    doc=engine.Document("ambiguous-fixture",engine.srgb_to_linear(rgb))
    monkeypatch.setattr(skin_guard,"analysis_image",lambda *args:rgb)
    monkeypatch.setattr(segmentation,"_semantic",lambda *args:(stack,None))
    safe,_=skin_guard._semantic_face_partition(doc,face,raw)
    assert not np.any((safe>.35)&(raw<.01))
    assert skin_guard.semantic_location_reliable(doc,face)
    stack[:]=[0,0,0,255,0,0]
    assert not skin_guard.semantic_location_reliable(doc,face)


def test_automatic_retouch_skips_invalid_mesh_but_keeps_global_processing(monkeypatch):
    from qingying import analysis,skin_guard
    from qingying.people import PERSON_KEYS
    from tests.test_studio_portrait import _face,_photo
    doc=_photo()
    doc.source_hash="a"*64
    monkeypatch.setattr(skin_guard,"semantic_location_reliable",lambda *args:False)
    r=analysis.analyze_document(doc,{"face":_face(),"strokes":[]},intent="natural",
        strength=95,shape=90,makeup="defined",include_light=True,include_hair=True)
    assert not r["measurements"]["portrait_available"]
    assert any("关键点" in warning for warning in r["warnings"])
    default=recipe.default_params()
    assert all(r["patch"].get(k,default[k])==default[k] for k in PERSON_KEYS if k in default)
    assert "exposure" in r["patch"]


def test_diffuse_red_marks_select_moderate_redness_not_brown_freckles_or_blush():
    h=w=500
    y,x=np.indices((h,w),np.float32)
    spot=np.exp(-.5*((x-160)**2+(y-250)**2)/7.**2)
    freckle=np.exp(-.5*((x-320)**2+(y-250)**2)/4.**2)
    broad=np.exp(-.5*((x-270)**2+(y-100)**2)/46.**2)
    lab=np.stack([70.-5.*spot-6.*freckle+.7*np.cos(x*1.2),12.+10.*spot+2.*freckle+6.*broad,
                  19.+2.*spot+3.*freckle+2.*broad],axis=2).astype(np.float32)
    tone=np.ones((h,w),np.float32)
    patches=list(portrait_precision._diffuse_red_marks(lab,tone,tone,400.))
    obtained=np.zeros_like(tone)
    for patch,delta,weight in patches:
        obtained[patch]=np.maximum(obtained[patch],weight)
    assert obtained[250,160]>.45
    assert obtained[250,320]==0.
    assert obtained[100,270]==0.
    tone[245:255,155:165]=0.
    for patch,delta,weight in portrait_precision._diffuse_red_marks(lab,tone,tone,400.):
        local=tone[patch]
        assert np.all(weight[local==0.]==0.)


def test_native_texture_restores_real_fine_detail_excluding_red_and_erased_pixels():
    h=w=360
    y,x=np.indices((h,w),np.float32)
    fine=1.5*np.cos(x*1.7)*np.cos(y*1.6)
    L=65.+fine
    a=np.full((h,w),13.,np.float32)
    b=np.full((h,w),16.,np.float32)
    # Red source mark is not valid neutral pore detail.
    mark=np.exp(-.5*((x-248.)**2+(y-180.)**2)/4.**2)
    a+=24.*mark
    L-=10.*mark
    source=cv2.cvtColor(np.stack([L,a,b],axis=2),cv2.COLOR_Lab2RGB)
    edited=cv2.cvtColor(np.stack([65.+.20*fine,np.full_like(a,13.),b],axis=2),cv2.COLOR_Lab2RGB)
    weight=np.ones((h,w),np.float32);weight[:40]=0.
    result=portrait_scale.native_skin_texture(source,edited,weight,None,70.,lambda:None)
    labs=[cv2.cvtColor(v,cv2.COLOR_RGB2Lab) for v in (source,edited,result)]
    n=np.s_[90:230,90:180,0]
    assert labs[2][n].std()>labs[1][n].std()*1.4
    np.testing.assert_array_equal(result[:40],edited[:40])
    assert abs(labs[2][180,248,0]-labs[1][180,248,0])<.2
    assert np.array_equal(edited,portrait_scale.native_skin_texture(source,edited,weight,None,0.,lambda:None))
