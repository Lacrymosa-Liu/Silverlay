"""Automatic finishing should leave manual edits and the other people alone."""
from __future__ import annotations
from copy import deepcopy

import pytest

from qingying import finish_meter

STATS={"skin":.62,"uneven":.014,"width_proxy":270.,"dot_density":8.,"micro_noise":.21,
       "teeth_light":90.,"smile_gap":.11,"lip_offset":11.2,"lip_luma":62.,"red_dots":0.}
KEYS=("skin_smooth skin_even skin_uniform skin_shine skin_red_spots eye_detail brow_define "
      "skin_gloss face_highlight nose_light complexion lip_tint lip_brighten lip_saturation "
      "skin_rose blush bloom subject_exposure skin_chroma skin_clarity_tone contrast whites "
      "teeth_whiten lip_lines eye_width jaw_width skin_texture v_face face_key")
PATCH={**dict.fromkeys(KEYS.split(),32.),"skin_detail":85.,"highlights":-16.,"subject_exposure":.10}


@pytest.mark.parametrize("key,value",[("dot_density",67.),("uneven",.03),("micro_noise",1.25),
    ("width_proxy",90.),("skin",.315),("red_dots",9.),("cut_face",True),("colour_lighting",.9),
    ("occluded_features",True),("face_overexposed",.66),("eye_frame_risk",1.),("light_pattern",.85)])
def test_one_bright_smooth_attribute_is_not_enough(key,value):
    m={**STATS,key:value}
    p=deepcopy(PATCH)
    finish_meter.balance(p,m,"signature","defined","auto")
    assert p==PATCH
    assert "smooth_surface" not in m


def test_only_proposed_fields_change_and_correction_keeps_features():
    p=deepcopy(PATCH)
    m=deepcopy(STATS)
    finish_meter.balance(p,m,"signature","defined","auto")
    assert p.keys()==PATCH.keys()
    assert m["smooth_surface"]>.95 and m["lip_light_guard"]>.93
    assert p["skin_smooth"]<16 and p["lip_tint"]<10 and p["skin_detail"]>94
    assert p["whites"]<PATCH["whites"] and p["highlights"]<PATCH["highlights"]
    for k in "eye_detail brow_define eye_width jaw_width v_face skin_texture skin_red_spots face_key".split():
        assert p[k]==PATCH[k]
    a={"skin_gloss":10.}
    finish_meter.balance(a,m,"hero","defined","auto")
    assert set(a)=={"skin_gloss"}


@pytest.mark.parametrize("look,makeup,subject,stats",[("signature","rose","auto",{}),
    ("signature","defined","f_polished",{}),("signature","soft","auto",{"lip_offset":25.}),
    ("velvet","defined","auto",{}),("petal","defined","auto",{})])
def test_explicit_or_high_pigment_looks_are_not_reinterpreted(look,makeup,subject,stats):
    p=deepcopy(PATCH)
    finish_meter.balance(p,{**STATS,**stats},look,makeup,subject)
    assert p["lip_tint"]==PATCH["lip_tint"]
    assert p["lip_saturation"]==PATCH["lip_saturation"]


def test_shared_exposure_not_changed_by_one_near_face():
    p=deepcopy(PATCH)
    finish_meter.balance(p,{**STATS,"multiple_faces":True},"signature","defined","auto")
    for k in "bloom complexion subject_exposure contrast highlights whites skin_chroma skin_clarity_tone".split():
        assert p[k]==PATCH[k]
    assert p["skin_gloss"]<PATCH["skin_gloss"] and p["lip_tint"]<PATCH["lip_tint"]


def test_no_complexion_measurement_no_intervention():
    assert finish_meter.evidence({})==0 and finish_meter.evidence(None)==0
    assert finish_meter.evidence({"skin":.70})==0
