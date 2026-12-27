"""Local recommendation routing, opt-out and cross-person isolation."""
from __future__ import annotations

import hashlib
import json
import numpy as np
import pytest

from qingying import batch,beauty,engine,face_contact,people,person_style,recipe,style_router as router
from tests.test_personal_fit import mesh
from tests.test_studio_portrait import _face,_photo


@pytest.mark.parametrize("scores,title",[
    ([.03]*6,"women"),([.995]*6,"men"),([.8]*6,"neutral"),([.5]*6,"neutral"),
    ([.999]*5+[.33],"neutral"),([.012]*5+[.55],"neutral"),([.95]*5,"neutral"),
    ([.1]*5+[np.nan],"neutral"),([1.01]*6,"neutral")])
def test_views_require_strong_consistent_evidence(scores,title):
    assert router.decide(scores).family==title


def test_local_onnx_branch_hash_batch_and_restart():
    manifest=json.loads(router.MODEL.with_name("style_router_manifest.json").read_text(encoding="utf8"))
    assert manifest["size_bytes"]==router.MODEL.stat().st_size
    assert router.verify()["sha256"]==hashlib.sha256(router.MODEL.read_bytes()).hexdigest()
    assert router._net.getUnconnectedOutLayersNames()==("prob",)
    samples=np.random.default_rng(42).random((6,62,62,3),dtype=np.float32)
    a=router._run(samples)
    router.close()
    b=np.concatenate([router._run(img[None]) for img in samples])
    assert a.shape==(6,2) and np.max(abs(a-b))<2.e-5


def test_unavailable_or_corrupt_model_preserves_the_source(tmp_path,monkeypatch):
    d=_photo(384)
    face,_=mesh()
    router.close()
    monkeypatch.setattr(router,"MODEL",tmp_path/"changed.onnx")
    for broken in (False,True):
        if broken:
            router.MODEL.write_bytes(b"corrupt")
        assert router.suggest(d,face).family=="neutral"
        with pytest.raises((ValueError,OSError)):
            router.verify()
        assert router._net is None


def test_mirrored_crops_limits_and_memory_only_memo(monkeypatch):
    d=_photo(384)
    f,_=mesh()
    d.source_hash="c"*64
    calls=[]
    def classify(inputs):
        calls.append(inputs)
        return np.tile([.97,.03],(len(inputs),1))
    monkeypatch.setattr(router,"_run",classify)
    router.close()
    assert router.suggest(d,f).family=="women"
    assert router.suggest(d,f).family=="women" and len(calls)==1
    a=calls[0]
    assert a.shape==(6,62,62,3) and np.array_equal(a[:3,:,::-1],a[3:])
    f["landmarks"][1][0]+=.005
    assert router.suggest(d,f).family=="women" and len(calls)==2
    for i in (33,133,263,362):
        f["landmarks"][i][0]=0.
    assert router.suggest(d,f).family=="neutral"
    assert router.suggest(d,None).family=="neutral" and len(calls)==2
    router.close()
    assert not router._recent


FULL=dict(intent="cover",look="per_photo",shape=74,strength=92,
          include_light=False,include_detail=False,include_hair=False,include_scene=False)


def test_group_neutral_skips_all_inference_but_respects_manual_choices(monkeypatch):
    monkeypatch.setattr(router,"suggest",lambda *_:pytest.fail("classification during opt-out"))
    monkeypatch.setattr(face_contact,"inspect",lambda *_:{})
    d=_photo(452)
    a,b=_face(.26,width=.40,count=2),_face(.74,width=.39,count=2)
    p,s,report=batch.auto_pair(d,{},{"face":a},[a,b],subject="neutral",all_people=True,**FULL)
    assert p["subject_treatment"]==s["people"][0]["params"]["subject_treatment"]=="neutral"
    assert report["treatment"]==report["other_people"][0]["treatment"]=="neutral"
    assert not p["lip_tint"] and not s["people"][0]["params"].get("lip_tint")
    s["people"][0]["params"]["subject_treatment"]="m_business"
    _,_,r=batch.auto_pair(d,p,s,[a,b],subject="neutral",all_people=True,**FULL)
    assert r["other_people"][0]["subject"]=="m_business"
    _,_,r=batch.auto_pair(d,p,s,[a,b],subject="neutral",all_people=True,
                          individual={batch.person_key(b):("f_auto",False)},**FULL)
    assert r["other_people"][0]["subject"]=="f_auto"


def test_automatic_group_suggests_each_face_and_selector_stays_independent(monkeypatch):
    monkeypatch.setattr(face_contact,"inspect",lambda *_:{})
    def classify(d,f):
        return router.Suggestion("women" if f["bbox"][0]<.4 else "men","test",.985)
    monkeypatch.setattr(router,"suggest",classify)
    d=_photo(450)
    a,b=_face(.26,width=.4,count=2),_face(.74,width=.39,count=2)
    p,s,report=batch.auto_pair(d,{},{"face":a},[a,b],all_people=True,**FULL)
    other=report["other_people"][0]
    assert report["style_route"]["family"]=="women" and other["style_route"]["family"]=="men"
    assert other["direction"]["look"] in beauty.MENS_LOOKS
    assert p["subject_treatment"]=="auto"
    assert not s["people"][0]["params"].get("subject_treatment")
    assert all(k not in json.dumps([p,s]) for k in ("style_route","confidence","gender","suggestion"))
    switched,state=people.select_person(p,s,b)
    assert switched["exposure"]==p["exposure"]==0
    assert np.array_equal(engine.render(d,p,portrait_state=s),engine.render(d,switched,portrait_state=state))


def test_without_cosmetics_and_global_grade_different_directions_still_edit_differently(monkeypatch):
    monkeypatch.setattr(face_contact,"inspect",lambda *_:{})
    d=_photo(384)
    face,_=mesh()
    digests=set()
    textures=set()
    proportions=set()
    for look in beauty.LOOKS:
        p,s,report=batch.auto_pair(d,{},{"face":face},makeup="none",**{**FULL,"look":look})
        assert p["filter_style"]=="none" and not p["film_enabled"] and not p["lut_path"]
        assert not (set(report["patch"])-set(people.PERSON_KEYS))
        for key in ("blush","lip_tint","eye_shadow","eye_liner","brow_tone"):
            assert not p[key]
        digests.add(hashlib.sha256(engine.render(d,p,portrait_state=s).tobytes()).digest())
        textures.add(tuple(p[k] for k in ("skin_smooth","skin_detail","skin_shine","eye_bags")))
        proportions.add(tuple(p[k] for k in beauty.SHAPE_KEYS))
    assert len(digests)==len(beauty.LOOKS)==12
    assert len(textures)>=9 and len(proportions)>=6


def test_manual_lip_locked_independent_of_recommendation(monkeypatch):
    monkeypatch.setattr(face_contact,"inspect",lambda *_:{})
    p={"lip_color":"original","lip_tint":9.,"lip_brighten":11.,"lip_saturation":12.,"lip_lines":10.}
    for value in ("m_auto","f_auto","neutral"):
        q,s,r=batch.auto_pair(_photo(376),p,{"face":mesh()[0]},subject=value,**FULL)
        assert p.items()<=q.items()
        assert set(p).isdisjoint(r["patch"])
        assert recipe.validate_params(q)==q
