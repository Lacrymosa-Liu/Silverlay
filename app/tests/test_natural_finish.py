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


def test_artistic_high_strength_makes_deliberate_shape_but_light_stays_separate():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.10}
    p=deepcopy(PATCH)
    assert natural_finish.artistic_finish(p,m,"f_polished","signature","vline",98,92,
                                          makeup="soft",include_light=False,include_scene=False)
    assert p["face_slim"]>45 and p["eye_size"]>30
    assert p["skin_even"]>65
    assert p["exposure"]==PATCH["exposure"] and p["bg_temperature"]==PATCH["bg_temperature"]
    assert "complexion" not in p


def test_artistic_shape_zero_and_contacts_are_respected():
    m={**STATS,"yaw_proxy":.13,"roll_proxy":.06}
    for shape,stats in ((0,m),(92,{**m,"hand_jaw":.7}),(92,{**m,"cut_eyes":True})):
        p=deepcopy(PATCH)
        did=natural_finish.artistic_finish(p,stats,"f_polished","signature","vline",98,shape,
                                           makeup="none",include_light=True,include_scene=True)
        assert not did and p["eye_size"]==PATCH["eye_size"]
        assert "face_slim" not in p


def test_artistic_profiles_different_and_group_color_independent():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.05,"multiple_faces":True}
    fp=deepcopy(PATCH);mp=deepcopy(PATCH)
    for p,subject,look in ((fp,"f_polished","signature"),(mp,"m_pop","men_warm")):
        assert natural_finish.artistic_finish(p,m,subject,look,"vline",100,94,
                                              makeup="soft",include_light=True,include_scene=True)
        assert "complexion" not in p and p["exposure"]==PATCH["exposure"]
    assert fp["v_face"]>mp["v_face"] and fp["jaw_width"]<mp["jaw_width"]


def test_strong_makeup_respects_zero_and_global_directions_are_distinct():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.05}
    bare={**PATCH,"lip_tint":0.,"lip_saturation":0.}
    natural_finish.artistic_finish(bare,m,"f_glam","velvet","vline",100,94,
                                    makeup="defined",makeup_strength=0,include_light=False,include_scene=False)
    assert bare["lip_tint"]==bare["lip_saturation"]==0
    soft=deepcopy(PATCH);glam=deepcopy(PATCH)
    for p,subject,look in ((soft,"f_soft","petal"),(glam,"f_glam","velvet")):
        natural_finish.artistic_finish(p,m,subject,look,"vline",100,94,
                                        makeup="defined",include_light=True,include_scene=True)
    assert soft["contrast"]<0<glam["contrast"]
    assert soft["saturation"]<glam["saturation"]


def test_masculine_defaults_keep_the_observed_bone_structure():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.05,"jaw_ratio":.84,"face_ratio":1.20}
    for subject,look in (("m_pop","men_warm"),("m_fresh","men_clear"),("m_business","men_business")):
        p={**PATCH,"lip_tint":25.,"blush":18.,"eye_spacing":20.,"eye_liner":34.,"temple_width":10.}
        assert natural_finish.artistic_finish(p,m,subject,look,"vline",100,94,
                                    makeup="defined",include_light=True,include_scene=True)
        assert p["face_slim"] <= 16 and p["jaw_width"]>=-5
        assert p["face_width"]>=-5 and p["v_face"]<=9
        assert p["lip_tint"] < 8 and p["blush"] < 7
        assert abs(p["eye_spacing"])<.1 and abs(p["temple_width"])<.1 and p["eye_liner"]<5


def test_global_light_independent_of_face_size_and_dark_subject_lift():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.05,"skin":.46,"skin_peak":.68,"median":.23}
    dark=deepcopy(PATCH); bright=deepcopy(PATCH); small=deepcopy(PATCH); local=deepcopy(PATCH)
    def run(p,stats,light):
        return natural_finish.artistic_finish(p,stats,"m_fresh","men_clear","vline",100,94,
                                        makeup="none",include_light=light,include_scene=False)
    run(dark,m,True)
    run(bright,{**m,"skin":.69,"skin_peak":.88,"median":.50},True)
    assert dark["exposure"]>bright["exposure"]+.22
    assert not run(small,{**m,"width_proxy":65.},True)
    assert small["exposure"]>PATCH["exposure"] and small["jaw_width"]==PATCH["jaw_width"]
    assert not run(local,{**m,"width_proxy":65.},False)
    assert local["exposure"]==PATCH["exposure"]


def test_natural_male_side_light_prefers_clear_not_stylized():
    from qingying.person_style import recommend_mens
    m={**STATS,"hard_side_light":.85}
    assert recommend_mens("natural",m)["id"]=="men_clear"
    assert recommend_mens("cover",m)["id"]=="men_slate"


def test_neutral_fallback_does_not_reshape_uncertain_presentations():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.05,"jaw_ratio":.84}
    p={**PATCH,"eye_spacing":20.,"eye_liner":0.,"temple_width":10.}
    assert natural_finish.artistic_finish(p,m,"natural_general","per_photo","vline",100,94,
                                        makeup="none",include_light=True,include_scene=True)
    assert p["jaw_width"]>=-4 and p["face_slim"]<=12
    assert p["v_face"]<=5 and abs(p["eye_spacing"])<.1 and abs(p["temple_width"])<.1
    assert p["skin_even"]>PATCH["skin_even"]


def test_legacy_general_id_is_not_suggested_or_visible():
    assert "natural_general" not in dict(treatments.CHOICES)
    assert "neutral" not in dict(treatments.CHOICES)
    assert "adaptive" in dict(treatments.CHOICES)
    assert treatments.get("natural_general")==treatments.get("adaptive")==treatments.get("neutral")


def test_existing_colored_makeup_preserves_smooth_surface():
    m={**STATS,"yaw_proxy":.12,"roll_proxy":.05,"existing_pigment":.7,
       "smooth_surface":.91,"skin_detail_span":8.,"red":25.,"yellow":5.,
       "eye_visibility_left":.06,"eye_visibility_right":.06}
    p={**PATCH,"skin_brighten":40.,"face_highlight":30.,"lip_tint":25.}
    natural_finish.artistic_finish(p,m,"adaptive","signature","vline",100,94,
                                    makeup="none",include_light=True,include_scene=True)
    assert p["skin_smooth"]<30 and p["skin_detail"]>88
    assert p["skin_brighten"]<18 and p["complexion"]<22
    assert p["lip_tint"]<12


def test_harmony_protects_source_makeup_without_changing_geometry():
    stats={**STATS,"eye_pigment":.95,"lip_density":57.,"lip_offset":33.,
           "skin_detail_span":32.,"chroma_median":34.,"uneven":.024}
    p={**PATCH,"eye_shadow":65.,"lip_tint":44.,"lip_saturation":36.,
       "vibrance":12.,"saturation":5.,"complexion":42.,
       "subject_exposure":.18,"contrast":18.,"skin_yellow":32.}
    normal=deepcopy(p);painted=deepcopy(p)
    natural_finish.finish_harmony(normal,STATS,"auto","hero",96,
        include_light=True,include_scene=True,makeup="soft")
    natural_finish.finish_harmony(painted,stats,"auto","hero",96,
        include_light=True,include_scene=True,makeup="soft")
    for k in ("eye_shadow","lip_tint","lip_saturation","vibrance","saturation","complexion"):
        assert painted[k]<normal[k]
    for k in ("eye_size","jaw_width","exposure"):
        assert painted[k]==p[k]


def test_harmony_is_local_when_requested_and_limits_patterned_surface():
    p={**PATCH,"eye_shadow":44.,"vibrance":10.,"complexion":42.,"subject_exposure":.18}
    old=deepcopy(p)
    natural_finish.finish_harmony(p,{**STATS,"repeated_texture":.9,"skin_detail_span":45.},
        "m_pop","men_warm",96,include_light=False,include_scene=False,makeup="none")
    assert p["skin_even"]<old["skin_even"] and p["skin_detail"]>old["skin_detail"]
    for k in ("exposure","vibrance","complexion","subject_exposure","jaw_width"):
        assert p[k]==old[k]
    zero=deepcopy(old)
    natural_finish.finish_harmony(zero,STATS,"auto","signature",0,
        include_light=True,include_scene=True,makeup="none")
    assert zero==old


def test_eye_pigment_uses_local_hue_contrast_not_skin_tone():
    import numpy as np
    import cv2
    from qingying import portrait_meter,eye_makeup
    from tests.test_studio_portrait import _face
    face=_face();h=w=400
    point=np.asarray(face["landmarks"],np.float32)*[w-1,h-1]
    lab=np.full((h,w,3),(64.,16.,21.),np.float32)
    cheek=[np.array([64.,16.,21.],np.float32)]*2
    assert portrait_meter.eye_pigment(lab,point,cheek)==0.
    for i in range(2):
        c,a,d,span=eye_makeup._basis(point,i)
        pts=np.array([c+x*span*a+y*span*d for x,y in
                       ((-.48,-.40),(.48,-.40),(.48,-.14),(-.48,-.14))])
        cv2.fillConvexPoly(lab,np.rint(pts).astype(np.int32),(65.,-24.,51.))
    assert portrait_meter.eye_pigment(lab,point,cheek)>.6


def test_hair_auto_uses_real_available_controls_and_does_not_change_dye(monkeypatch):
    from types import SimpleNamespace
    from qingying import hair_auto,hair_part,stray_skin,stray_auto,hair_colour
    from tests.test_studio_portrait import _face
    face=_face();doc=SimpleNamespace(width=1200,height=1600)
    monkeypatch.setattr(hair_part,"inspect",lambda *_:{"status":"ok","width_px":18.})
    monkeypatch.setattr(stray_skin,"inspect",lambda *_:{"status":"ok","traces":4})
    monkeypatch.setattr(stray_auto,"inspect",lambda *_:{"status":"skip"})
    monkeypatch.setattr(hair_colour,"inspect",lambda *_:{"status":"ok"})
    p,r=hair_auto.plan(doc,face,[],{"hair_median":.22,"hair_p90":.45},96)
    assert p["hair_part_fill"]>40 and p["hair_stray_face"]>70
    assert p["hair_lustre"]>42 and p["hair_silk"]>40 and p["hair_strand"]>40
    assert "hair_stray_background" not in p and "hair_dye" not in p
    assert r["hair_part_available"] and not r["hair_stray_background_available"]
    skipped,reason=hair_auto.plan(doc,{**face,"face_count":2},[],{},96)
    assert not skipped and reason["hair_unassigned_people"]
