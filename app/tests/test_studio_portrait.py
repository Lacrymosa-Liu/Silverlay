"""Studio portrait regression cases. No external photos or network required."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
from pathlib import Path
from weakref import ref

import cv2
import numpy as np
from PIL import Image
import pytest

from qingying import body_retouch, body_skin, engine, geometry, model_runtime
from qingying import people, portrait, portrait_features, pose, recipe, sync
from qingying.portrait_specs import (EXTRA_BODY, EXTRA_FACE, EXTRA_FEATURES, EXTRA_GEOMETRY,
    EXTRA_GROUPS, EXTRA_LABELS, EXTRA_RANGES, EXTRA_SKIN, POSE_KEYS, SIDE_PAIRS, pair_amounts)
from tests.test_portrait_features import synthetic_face


def _face(x=.5, y=.49, width=.59, count=1):
    face = synthetic_face(open_mouth=True)
    pts = np.asarray(face["landmarks"], np.float32)
    # Populate iris and mesh samples used by the extended controls.
    for start, cx in ((468, .38), (473, .62)):
        pts[start:start+5] = [(cx,.4),(cx-.025,.4),(cx,.375),(cx+.025,.4),(cx,.425)]
    for idx, xy in {
        4:(.5,.53), 168:(.5,.412), 9:(.5,.313), 152:(.5,.9),
        13:(.5,.664), 14:(.5,.715), 123:(.269,.56), 352:(.731,.56),
        159:(.38,.375), 145:(.38,.425), 386:(.62,.375), 374:(.62,.425),
    }.items():
        pts[idx] = xy
    pts = (pts - .5) * (width / .6) + np.array([x, y], np.float32)
    return {"bbox": [float(v) for v in (*pts.min(0), *np.ptp(pts, axis=0))],
            "landmarks": pts.tolist(), "face_count": count}


def _photo(edge=288):
    y, x = np.mgrid[:edge, :edge].astype(np.float32) / edge
    base = (.48 + .06 * np.cos(x*32) + .045*np.cos(y*240)
            + .017 * np.sin(x*232) + .026*np.cos(y*70+x*160))
    rgb = np.stack([base + .13, base, base - .06], axis=2).astype(np.float32)
    for centre in (.382,.618):
        # Low-chroma sclera with a little red, dark iris and reflected light.
        cx, cy = int(centre*edge), int(.392*edge)
        cv2.ellipse(rgb, (cx,cy), (int(.065*edge),int(.026*edge)), 0, 0, 360, (.86,.793,.78), -1)
        cv2.circle(rgb, (cx,cy), max(2,int(.022*edge)), (.23,.19,.17), -1)
        cv2.circle(rgb, (cx+2, cy-2), 1, (.86,.86,.84), -1)
    cv2.circle(rgb, (round(.53*edge),round(.57*edge)), 2, (.75,.22,.19), -1)
    return engine.Document("reference.png", engine.srgb_to_linear(rgb), metadata={"original_width":edge})


def _render(doc, params, face=None, **extra):
    return engine.render(doc, params, portrait_state={"face": _face() if face is None else face, **extra})


def test_studio_parameter_catalog_is_complete_and_defaults_are_neutral():
    keys = set(EXTRA_RANGES)
    assert keys == set(EXTRA_SKIN + EXTRA_FACE + EXTRA_GEOMETRY) == set(EXTRA_LABELS)
    assert set(sum(EXTRA_GROUPS.values(), ())) | set(sum(SIDE_PAIRS.values(), ())) == keys
    assert not set(POSE_KEYS).intersection(sync.group_keys(list(sync.GROUPS)))
    assert len(set(people.PERSON_KEYS)) == len(people.PERSON_KEYS)
    assert keys.issubset(people.PERSON_KEYS)
    assert not set(people.PERSON_KEYS).intersection({"exposure", "hairline_shift", "portrait_style"})
    props = recipe.parameter_schema()["properties"]
    defaults = recipe.default_params()
    for k, (lo, hi) in EXTRA_RANGES.items():
        assert (props[k]["minimum"], props[k]["maximum"], props[k]["default"]) == (lo, hi, 0)
        assert defaults[k] == 0
        for invalid in (lo-.1, hi+.1, True, float("nan")):
            with pytest.raises(ValueError):
                recipe.validate_params({k: invalid})


@pytest.mark.parametrize("key", sorted(set(EXTRA_GEOMETRY) - set(POSE_KEYS)))
def test_new_geometry_controls_move_only_a_local_area(key):
    photo = _photo()
    original = engine.render(photo, {})
    if key in ("jaw_flow_left", "jaw_flow_right"):
        np.testing.assert_array_equal(_render(photo,{key:80}),original)
        original = _render(photo, {"v_face":60})
        result = _render(photo, {"v_face":60,key:80})
    else:
        result = _render(photo, {key: 80})
    assert np.max(np.abs(result-original)) > .001
    np.testing.assert_array_equal(result[0], original[0])
    np.testing.assert_array_equal(result[:,0], original[:,0])
    assert np.isfinite(result).all()
    assert np.min(result) >= 0 and np.max(result) <= 1


@pytest.mark.parametrize("key", sorted(set(EXTRA_FEATURES + EXTRA_SKIN) - {"skin_guard","freckle_guard"}))
def test_every_new_facial_detail_control_has_a_real_effect(key):
    if key=="mark_guard":
        # A guard changes the residual of active skin work, never the raw
        # pixels by itself. Contrast loss only occurs on a relevant detail.
        photo=engine.Document("marks.png",np.full((608,608,3),(.44,.20,.15),np.float32))
        cv2.circle(photo.rgb,(230,345),3,(.15,.07,.05),-1)
        edit=dict(skin_blemish=92.,skin_dark_spots=71.,skin_smooth=62.)
        original=_render(photo,edit)
        result=_render(photo,dict(edit,mark_guard=83.))
    else:
        photo = _photo()
        original = engine.render(photo, {})
        result = _render(photo, {key: 83})
    assert np.max(np.abs(result-original)) > .0003
    np.testing.assert_array_equal(result[:7], original[:7])
    assert np.isfinite(result).all() and result.dtype == np.float32


@pytest.mark.parametrize("key", ("skin_texture","skin_gloss","face_key"))
def test_signed_skin_controls_are_bidirectional(key):
    doc = _photo()
    origin = engine.render(doc, {})
    low = _render(doc, {key: -67}) - origin
    high = _render(doc, {key: 67}) - origin
    assert np.sum(low * high) < -.01


@pytest.mark.parametrize("key", ("eye_white","eye_brighten","eye_detail","brow_define","eye_iris",
                                 "eye_catchlight","eye_size","eye_spacing","eye_width","brow_spacing"))
def test_independent_viewer_side_does_not_retarget_opposite_eye(key):
    photo = _photo()
    original = engine.render(photo, {})
    a = _render(photo, {key+"_left": 79})
    b = _render(photo, {key+"_right": 79})
    assert np.max(np.abs(a[:,:130]-original[:,:130])) > .001
    assert np.max(np.abs(b[:,158:]-original[:,158:])) > .001
    np.testing.assert_array_equal(a[:,158:], original[:,158:])
    np.testing.assert_array_equal(b[:,:130], original[:,:130])


def test_side_trim_does_not_change_legacy_other_eye_or_unrelated_skin():
    photo = _photo()
    params = {"eye_brighten": 53., "skin_blemish": 33., "skin_shine": 10.}
    old = _render(photo, params)
    left = _render(photo, {**params,"eye_brighten_left":-53.})
    np.testing.assert_allclose(left[:,150:], old[:,150:], atol=1.e-6)
    assert np.max(abs(left[:,:140] - old[:,:140])) > .001
    assert pair_amounts({"eye_brighten":33,"eye_brighten_left":-90,"eye_brighten_right":85},
                        "eye_brighten") == (0.,100.)
    assert pair_amounts({"face_width":-20,"face_width_right":-90},"face_width") == (-20.,-100.)


def test_closed_eye_and_absent_reflection_never_create_new_catchlights():
    doc = _photo()
    face = _face()
    pts = face["landmarks"]
    pts[159] = pts[145]
    pts[386] = pts[374]
    original = engine.render(doc, {})
    output = _render(doc, {"eye_iris":98, "eye_white":100, "eye_catchlight":98}, face)
    np.testing.assert_array_equal(output, original)
    grey = engine.Document("grey.png", np.full((288,288,3),.33,np.float32))
    np.testing.assert_array_equal(_render(grey, {"eye_catchlight":100}), engine.render(grey, {}))


def test_skin_and_illumination_mask_exclusion_is_exact_after_residual_scaling():
    doc = _photo(1280)
    mask = np.zeros(doc.rgb.shape[:2], np.float32)
    mask[130:1120,140:1140] = 1.
    mask[400:550,290:600] = 0
    previous = engine.render(doc, {})
    out = engine.render(doc, {"skin_even":62, "skin_red_spots":72, "face_shadow":65, "face_fill":50,
                              "skin_algorithm_version":3, "skin_brighten":32,"skin_smooth":71},
                        portrait_mask=mask, portrait_state={"face":_face()})
    assert np.max(np.abs(out-previous)) > .01
    np.testing.assert_array_equal(out[mask==0],previous[mask==0])


def test_studio_no_face_supports_hand_mask_but_never_guesses_feature_location():
    doc = _photo()
    p={"skin_rose":50, "skin_sculpt":50}
    stroke={"mode":"add","points":[[.3,.6]],"radius":.06}
    with pytest.raises(ValueError):
        engine.render(doc,p)
    rgb=engine.render(doc,p,portrait_state={"strokes":[stroke]})
    assert not np.array_equal(rgb,engine.render(doc,{}))
    with pytest.raises(ValueError):
        engine.render(doc,{"face_fill":40},portrait_state={"strokes":[stroke]})
    with pytest.raises(ValueError):
        engine.render(doc,{"eye_iris_left":12})


def test_people_switch_style_global_colour_brush_stability_and_round_trip(tmp_path):
    first, second = _face(.29,.43,.34,2), _face(.75,.48,.30,2)
    path = tmp_path/"双人合影.png"
    rgb = engine.render(_photo(450),{})
    Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(path)
    doc = engine.load_document(path)
    p = recipe.validate_params({"portrait_style":"cream_soft","portrait_style_amount":47,
                                "eye_size_left":15,"skin_even":42, "exposure":.12})
    stroke = {"mode":"erase","points":[[.33,.4]],"radius":.04}
    state=recipe.validate_portrait_state({"face":first,"strokes":[stroke],
              "local_strokes":[{"mode":"burn","points":[[.2,.53]],"radius":.018,"strength":.3}]})
    original=copy.deepcopy((p,state))
    a = engine.render(doc,p,portrait_state=state)
    q, other=people.select_person(p,state,second)
    assert (p,state)==original
    assert other["strokes"]==[] and other["people"][0]["strokes"]==[stroke]
    assert q["portrait_style"]=="none" and q["skin_even"]==0.
    assert other["face"]==second and other["local_strokes"]==state["local_strokes"]
    np.testing.assert_array_equal(a,engine.render(doc,q,portrait_state=other))
    q.update(skin_even=60., eye_size_right=30., face_shadow=66.)
    b = engine.render(doc,q,portrait_state=other)
    assert np.max(np.abs(b-a))>.003
    np.testing.assert_array_equal(a[:,:200],b[:,:200])
    left, both = people.select_person(q,other,first)
    assert left["skin_even"]==42 and left["eye_size_left"]==15
    assert both["people"][0]["params"]["skin_even"]==60
    np.testing.assert_array_equal(b,engine.render(doc,left,portrait_state=both))
    back = tmp_path/"合影.qingying.json"
    recipe.save_recipe(back,doc,left,both)
    loaded=recipe.load_recipe(back)
    assert loaded["version"]==5
    np.testing.assert_array_equal(b,engine.render(doc,loaded["params"],portrait_state=loaded["portrait_state"]))
    seen=people.photo_faces(loaded["portrait_state"],[_face(.294,.431,.34,2)])
    assert len(seen)==2 and seen[0]["landmarks"]==first["landmarks"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==doc.source_hash


@pytest.mark.parametrize("bad", [
    {"params":{"exposure":.2}}, {"params":{"body_skin_sync":"false"}},
    {"params":{"portrait_style":"cream_soft"}}, {"params":{"skin_even":101}},
    {"face":None}, {"people":[]}, {"params":{},"local_strokes":[]},
])
def test_inactive_person_rejects_global_unknown_and_invalid_fields(bad):
    one, two = _face(.25,.48,.32,2), _face(.72,.52,.34,2)
    with pytest.raises(ValueError):
        recipe.validate_portrait_state({"face":one, "people":[{"params":{},"face":two,**bad}]})


def test_people_limit_no_duplicates_and_no_recursive_payload():
    first=_face(.29,.43,.34,2)
    with pytest.raises(ValueError):
        recipe.validate_portrait_state({"face":first,"people":[{"face":first,"params":{}}]})
    with pytest.raises(ValueError):
        people.validate_people([{"face":first,"params":{}}]*5)
    with pytest.raises(ValueError):
        people.validate_people([{"face":first,"params":{"people":[]}}])


def _pose():
    pose_data = np.ones((33,4),np.float32)
    pose_data[:,:2] = .5
    for index,point in {0:(.5,.16),11:(.64,.30),12:(.36,.30),13:(.72,.44),14:(.28,.44),
                        23:(.59,.56),24:(.41,.56),25:(.58,.75),26:(.42,.75),
                        27:(.58,.92),28:(.42,.92)}.items():
        pose_data[index,:2]=point
    return pose_data


@pytest.mark.parametrize("key",POSE_KEYS)
def test_pose_controls_require_reliable_body_and_leave_head_and_ground_intact(key,monkeypatch):
    photo = _photo(380)
    face = _face(.50,.16,.116)
    single = _pose()
    monkeypatch.setattr(pose,"_detect",lambda _: (single,))
    out = _render(photo,{key:80},face)
    orig=engine.render(photo,{})
    assert np.max(abs(out-orig))>.01
    np.testing.assert_array_equal(out[:73],orig[:73])
    np.testing.assert_array_equal(out[-10:],orig[-10:])
    with pytest.raises(ValueError):
        _render(photo,{key:80},{**face,"face_count":2})
    single[11,2] = .05
    with pytest.raises(ValueError):
        _render(photo,{key:80},face)


def test_pose_rejects_missing_ankles_and_ambiguous_person(monkeypatch):
    doc=_photo()
    face=_face(.50,.16,.116)
    q=_pose(); q[27,1]=1.1
    monkeypatch.setattr(pose,"_detect",lambda _:(q,))
    with pytest.raises(ValueError,match="脚踝"):
        _render(doc,{"leg_length":70},face)
    monkeypatch.setattr(pose,"_detect",lambda _:(q,q))
    with pytest.raises(ValueError):
        _render(doc,{"waist_slim":40},face)


@pytest.mark.parametrize("key",EXTRA_BODY)
def test_body_processing_protects_eyes_face_and_manual_exclusions(key,monkeypatch):
    doc = _photo(320)
    face = _face(.50,.28,.32)
    def all_body(img,face,**kw):
        mask=np.zeros(img.shape[:2],np.float32)
        mask[:,40:-40]=1.
        return mask
    monkeypatch.setattr(body_skin, "normalized_body_mask", all_body)
    stroke={"mode":"erase","points":[[.49,.7]],"radius":.07}
    original=engine.render(doc,{})
    result = _render(doc,{key:83},face,strokes=[stroke])
    assert np.max(np.abs(result-original))>.001
    np.testing.assert_array_equal(result[50:118,132:187],original[50:118,132:187])
    np.testing.assert_array_equal(result[:,0:23],original[:,0:23])
    np.testing.assert_array_equal(result[220:227,152:159], original[220:227,152:159])


def test_reference_proxy_uses_same_immutable_source_and_weak_reference():
    d = _photo(950)
    d.source_hash=hashlib.sha256(d.rgb.tobytes()).hexdigest()
    ident=ref(d)
    small=engine.prepare_preview(d,420)
    tiny=engine.prepare_preview(small,260)
    original=model_runtime.analysis_image(d,800)
    assert original is model_runtime.analysis_image(tiny,800) and not original.flags.writeable
    del d
    gc.collect()
    assert ident() is None
    tiny_original=model_runtime.analysis_image(tiny,800)
    assert tiny_original.shape[:2]==(260,260)


def test_packaged_pose_manifest_matches_fixed_binary():
    manifest=json.loads(pose.MODEL_PATH.with_name("pose_landmarker_manifest.json").read_text())
    assert pose.MODEL_PATH.is_file()
    assert manifest["sha256"] == pose.MODEL_SHA256 == hashlib.sha256(pose.MODEL_PATH.read_bytes()).hexdigest()
    assert manifest["source"].startswith("https://storage.googleapis.com/mediapipe-models/pose_landmarker/")


def test_measured_contour_moves_jaw_in_either_direction_and_keeps_features():
    y, x = np.mgrid[:400,:400].astype(np.float32)
    grid = np.dstack([x,y,y*0])
    face = _face()
    points = np.rint(np.asarray(face["landmarks"]) * 399).astype(int)
    for amount, sign in ((100.,1.),(-100.,-1.)):
        output, _ = geometry.apply_geometry(grid, face, {"v_face":amount})
        moved = output-grid
        for i in (10,33,133,263,362,1,152):
            np.testing.assert_array_equal(moved[tuple(points[i,::-1])], 0.)
        assert sign*moved[points[172,1],points[172,0],0] < -5.
        assert sign*moved[points[397,1],points[397,0],0] > 5.
    output, _ = geometry.apply_geometry(grid,face,{"v_face_left":77,"facial_lift_left":75})
    np.testing.assert_array_equal(output[:,202:],grid[:,202:])
    np.testing.assert_array_equal(output[:120],grid[:120])
    np.testing.assert_array_equal(output[365:],grid[365:])
    assert np.max(output[...,1]-y) > 3.
    location = face["landmarks"][172]
    protected, _ = geometry.apply_geometry(grid,face,{"v_face":77},
                     protect=[{"mode":"add","radius":.08,"points":[location]}])
    index = tuple(points[172,::-1])
    np.testing.assert_array_equal(protected[index],grid[index])


@pytest.mark.parametrize("angle", (-41.,0.,28.))
def test_rotated_contour_bounds_do_not_crop_fractional_support(angle,monkeypatch):
    from qingying import contour, face_shape
    face = _face()
    rotation = cv2.getRotationMatrix2D((.5,.5),angle,.98)
    landmarks = np.asarray(face["landmarks"],np.float32)
    face["landmarks"] = cv2.transform(landmarks[None,:],rotation)[0].tolist()
    fields = face_shape.detail_fields(face,{"v_face_left":-84, "v_face_right":100,
                                           "facial_lift_right":90},459,437)
    assert len(fields)==2
    def render():
        dx = np.zeros((437,459),np.float32)
        dy = np.zeros_like(dx)
        geometry._add_fields(dx,dy,fields,459,437)
        return np.stack((dx,dy))
    bounded = render()
    monkeypatch.setattr(contour,"bounds",lambda field,w,h: (0,0,w,h))
    np.testing.assert_array_equal(bounded,render())


def test_precise_skin_mask_scales_soft_guide_but_replays_brush_at_source_size():
    shape = (1620,2420)
    face = _face()
    reference = portrait.make_skin_mask(shape, face, bounded=False)
    guide = portrait.make_skin_mask(shape, face)
    assert float(np.mean(np.abs(guide-reference))) < .002
    x,y = np.rint(np.asarray(face["landmarks"][468])*[2419,1619]).astype(int)
    assert guide[y,x] == 0.
    stroke = {"mode":"add","radius":.004,"points":[face["landmarks"][468]]}
    projected = portrait.make_skin_mask(shape,face,[stroke])
    portrait._stroke_mask(guide,stroke)
    np.testing.assert_array_equal(projected,guide)
    assert projected[y,x] > .95


def test_body_residual_protects_exclusions_and_retains_fine_texture():
    h,w = 527,2780
    y,x = np.mgrid[:h,:w].astype(np.float32)
    signal = np.where(x%2,.031,-.031).astype(np.float32)
    rgb = np.full((h,w,3),(.68,.46,.38),np.float32) + signal[...,None]
    mask = np.ones((h,w),np.float32)
    mask[:,1410:1580] = 0.
    skin = np.zeros_like(mask)
    params = recipe.validate_params({"body_tone":44,"body_brighten":55,
                                     "body_smooth":76,"body_uniform":63})
    result = body_retouch.apply_body(None,rgb,_face(),params,skin,mask,lambda: None)
    np.testing.assert_array_equal(result[mask==0],rgb[mask==0])
    assert float(np.max(abs(result-rgb)))>.015
    patch = result[:,350:900,1]
    assert float(np.mean(np.abs(np.diff(patch,axis=1)))) > .054
    assert float(np.max(np.abs(np.diff(patch,axis=0)))) < .001


def test_precision_combines_tone_only_once_and_preserves_single_pixel_exclusions():
    photo = _photo(540)
    mask = portrait.make_skin_mask((540,540),_face())
    mask[340:375,222:297] = 0.
    def run(tone):
        return engine.render(photo,{"skin_tone":tone,"face_fill":.3},
                             portrait_state={"face":_face()},portrait_mask=mask)
    warm,neutral,cool = (run(k) for k in (90.,0.,-90.))
    np.testing.assert_array_equal(warm[mask==0],neutral[mask==0])
    np.testing.assert_array_equal(cool[mask==0],neutral[mask==0])
    def mean_b(image):
        return cv2.cvtColor(image,cv2.COLOR_RGB2Lab)[...,2][mask>.92].mean()
    assert 2 < mean_b(warm)-mean_b(neutral) < 8.25
    assert 2 < mean_b(neutral)-mean_b(cool) < 7.25


def test_iris_and_sclera_do_not_accumulate_a_second_highlight_pass():
    face = _face()
    photo = _photo(400)
    image = engine.render(photo,{})
    params = {"eye_white":100.,"eye_brighten":100.,"eye_iris":90.}
    enhanced = portrait_features.apply_features(image,None,face,params)
    lab = cv2.cvtColor(image,cv2.COLOR_RGB2Lab)
    diff = cv2.cvtColor(enhanced,cv2.COLOR_RGB2Lab)-lab
    sclera = (lab[...,0] > 72.) & (np.abs(lab[...,1])<13.)
    assert np.count_nonzero(sclera)>100
    assert np.max(diff[...,0][sclera]) < 2.1
    assert np.min(diff[...,0]) > -.25


def test_lip_colour_preserves_saturated_makeup_and_rejects_adjacent_skin():
    from qingying import portrait_precision as precision
    previous = np.asarray([39.,35.],np.float32)
    target = np.asarray([24.,7.],np.float32)
    selected = precision.lip_ink("rose",target,previous)
    assert np.linalg.norm(selected) >= .98*np.linalg.norm(previous)
    np.testing.assert_array_equal(precision.lip_ink("custom",target,previous),target)
    lab = np.full((140,250,3),(60.,18.,22.),np.float32)
    mask = np.zeros(lab.shape[:2],np.float32)
    mask[42:98,42:206] = 1.
    lab[42:98,98:206] = (52.,39.,21.)
    matte = precision.lip_matte(lab,{"lips":mask,"mouth_inner":np.zeros_like(mask)},250.)
    assert float(matte[70,139]) > .90
    assert float(matte[70,52]) < .36
    assert np.all(matte[mask==0]==0.)


@pytest.mark.parametrize("key", ("eye_shadow","eye_liner","lower_lid_light","brow_tone","brow_tail"))
def test_cosmetic_sides_never_paint_the_opposite_brow_or_the_pupil(key):
    doc = _photo(420)
    face = _face()
    base = engine.render(doc,{})
    edited = _render(doc,{key+"_left":90.},face)
    np.testing.assert_array_equal(edited[:,224:],base[:,224:])
    np.testing.assert_array_equal(edited[240:],base[240:])
    assert np.max(np.abs(edited-base))>.001
    x,y = np.rint(np.asarray(face["landmarks"][468])*419).astype(int)
    np.testing.assert_array_equal(edited[y-1:y+2,x-1:x+2],base[y-1:y+2,x-1:x+2])


def test_eye_makeup_skips_closed_lids_and_photographed_frame_obstruction():
    from qingying.eye_makeup import eye_safety
    from qingying.portrait_specs import EYE_MAKEUP
    doc = _photo(500)
    rgb = engine.render(doc,{})
    all_on = dict.fromkeys(EYE_MAKEUP,100.)
    closed = _face()
    for a,b in ((159,145),(386,374)):
        closed["landmarks"][a] = closed["landmarks"][b]
    assert not eye_safety(rgb,closed)["eye_geometry_ok"]
    np.testing.assert_array_equal(_render(doc,all_on,closed),rgb)
    cv2.line(rgb,(80,235),(420,235),(.015,.015,.018),10)
    framed = engine.Document("frames.png",engine.srgb_to_linear(rgb))
    risk = eye_safety(rgb,_face())
    assert risk["eye_frame_risk"]>.9
    assert not risk["eye_geometry_ok"]
    np.testing.assert_array_equal(_render(framed,all_on),engine.render(framed,{}))


def test_brow_cool_warm_is_signed_and_uses_independent_trims():
    assert pair_amounts({"brow_tone":-27.,"brow_tone_left":-95.,"brow_tone_right":63.},
                        "brow_tone")==(-100.,36.)
    photo = _photo(360)
    low,mid,high = (_render(photo,{"brow_tone":v}) for v in (-84.,0.,84.))
    assert np.sum((low-mid)*(high-mid))<-.001


def test_precision_nostril_mask_preserves_nostrils_and_exposes_specular_tip():
    from qingying.portrait_pipeline import mask_for
    face = _face()
    p = np.asarray(face["landmarks"])
    for cx,ids in zip((.455,.545),portrait._NOSTRILS):
        arc = np.arange(len(ids))*2*np.pi/len(ids)
        p[ids,0] = cx + .020*np.cos(arc)
        p[ids,1] = .557 + .013*np.sin(arc)
    p[4] = (.5,.49)
    p[2] = (.5,.58)
    face["landmarks"]=p.tolist()
    legacy=mask_for((620,620),face,[],{})
    modern=mask_for((620,620),face,[],{"skin_guard":90})
    assert legacy[326,310]==0.
    assert modern[326,310]>.75
    for x in (282,337):
        assert modern[345,x]==0.
    erased = mask_for((620,620),face,[{"mode":"erase","points":[[.5,.525]],"radius":.03}],
                      {"skin_guard":90})
    assert erased[326,310] < 1.e-5


def test_obvious_reflection_recovers_surrounding_hue_without_neutral_grey():
    image = np.full((210,210,3),(.78,.50,.39),np.float32)
    cv2.circle(image,(105,105),5,(.94,.93,.92),-1)
    mask = np.ones(image.shape[:2],np.float32)
    result=portrait_features.apply_features(image,mask,None,{"skin_even":.1,"skin_shine":94.})
    assert float(result[105,105,1]) < .86
    assert float(result[105,105,0]-result[105,105,2])>.07
    np.testing.assert_allclose(result[:12],image[:12],atol=1.e-5)


def test_group_tile_candidates_require_a_second_local_confirmation():
    import time
    face = _face(.53,.44,.056)
    def same(a,b):
        return a["bbox"]==b["bbox"]
    def locate(box):
        return [face] if box[2]-box[0]>260 else []
    faces=[]
    portrait._recover_group(faces,1280,900,locate,same,time.monotonic()+1.)
    assert not faces
    portrait._recover_group(faces,1280,900,lambda box:[face],same,time.monotonic()+1.)
    assert faces==[face]
    portrait._recover_group(faces,1280,900,lambda box:[face],same,time.monotonic()+1.)
    assert len(faces)==1


def test_signed_intense_contour_retain_positive_jacobian_and_fixed_border():
    y,x = np.mgrid[:430,:470].astype(np.float32)
    source = np.dstack((x,y,np.zeros_like(x)))
    for sign in (-1.,1.):
        params = {"v_face":sign*99,"facial_lift":100.,"jaw_width":-90.,
                  "chin_length":75.,"cheekbone_width":100.,"eye_width":80.,"face_slim":100.}
        output,_=geometry.apply_geometry(source,_face(),params)
        yx,xx=np.gradient(output[...,0])
        yy,xy=np.gradient(output[...,1])
        assert float((xx*yy-xy*yx).min())>.02
        np.testing.assert_array_equal(output[[0,-1]],source[[0,-1]])
        np.testing.assert_array_equal(output[:,[0,-1]],source[:,[0,-1]])
