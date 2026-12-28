from copy import deepcopy
from qingying import natural_finish,commercial,analysis,treatments

STATS={"skin":.53,"skin_peak":.75,"uneven":.04,"width_proxy":300.,
       "red_points":.022,"tear_trough":11.,"occlusion_hint":.005}
PATCH=dict(skin_smooth=60.,skin_even=48.,skin_detail=78.,skin_uniform=60.,
           skin_blemish=35.,skin_red_spots=45.,skin_gloss=10.,under_eye=30.,
           midface_volume=20.,face_fill=17.,eye_size=16.,jaw_width=-23.,
           bg_temperature=0.,exposure=.1,lip_tint=25.,skin_tone=-12.)

def test_natural_is_available_and_keeps_geometry_choice():
    assert "natural" in commercial.INTENTS and "natural" in analysis.INTENTS
    p=deepcopy(PATCH)
    natural_finish.polish(p,STATS,"f_polished",95,"soft")
    assert p.keys()==PATCH.keys()
    assert p["skin_detail"]>PATCH["skin_detail"]
    assert p["skin_smooth"]<PATCH["skin_smooth"]
    assert p["skin_blemish"]>PATCH["skin_blemish"]
    assert p["under_eye"]>PATCH["under_eye"]
    for k in ("eye_size","jaw_width","bg_temperature","exposure"):
        assert p[k]==PATCH[k]

def test_natural_zero_and_unreliable_face_are_neutral():
    for m,strength in ((STATS,0),({**STATS,"width_proxy":40.},95),
                       ({**STATS,"occlusion_hint":.08},95)):
        p=deepcopy(PATCH)
        natural_finish.polish(p,m,"f_polished",strength,"soft")
        assert p==PATCH

def test_natural_does_not_add_makeup_or_geometry():
    p={"skin_detail":80.0,"skin_smooth":30.0}
    natural_finish.polish(p,STATS,"natural_general",100,"none")
    assert set(p)=={"skin_detail","skin_smooth"}
    assert treatments.get("natural_general").palette=="none"
