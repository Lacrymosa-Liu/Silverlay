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
