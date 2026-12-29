"""The two automatic interior sliders share one directional measurement."""
from types import SimpleNamespace

import numpy as np
import pytest

from qingying import hair_auto, hair_colour as hair, hair_part, hair_view, stray_auto, stray_skin
from tests.test_studio_portrait import _face, _photo


def _rgb(light):
    return np.repeat(light[..., None], 3, axis=-1).astype(np.float32)


@pytest.mark.parametrize("kind", ["straight", "wave", "curl", "ring"])
def test_smooth_bends_are_distinct_from_transverse_interruptions(kind):
    y, x = np.indices((252, 310), dtype=np.float32)
    path = dict(straight=x, wave=x + 18*np.sin(y*.032), curl=x + 10*np.sin(y*.08),
                ring=np.hypot(x-150, y-130))[kind]
    clear = .32 + .052*np.cos(path*.93)
    interrupted = clear + .18*np.exp(-.5*((y+.28*x) % 39 - 16)**2)
    matte = np.full(x.shape, 255, np.uint8)
    baseline = hair._texture(_rgb(clear), matte, 320.)
    broken = hair._texture(_rgb(interrupted), matte, 320.)
    assert baseline[0] < .003 and baseline[1] < .0002
    assert broken[0] > .008 and broken[1] > .006
    rotated = hair._texture(_rgb(np.rot90(interrupted)), np.rot90(matte), 320.)
    assert rotated == pytest.approx(broken, abs=1.e-5)


def test_texture_requires_supported_interior_and_rejects_exterior_colours():
    rng = np.random.default_rng(0)
    gray = rng.uniform(.25, .32, (351, 450)).astype(np.float32)
    matte = np.zeros(gray.shape, np.uint8)
    matte[34:85, 21:46] = 255
    assert hair._texture(_rgb(gray), matte, 590.) is None
    matte[28:320, 31:242] = 255
    measured = hair._texture(_rgb(gray), matte, 590.)
    assert max(measured) < .002
    gray[matte == 0] = 1.
    assert hair._texture(_rgb(gray), matte, 590.) == measured
    assert hair._texture(_rgb(gray*0), matte, 590.) == (0., 0.)


def test_detached_hair_cannot_bias_measurements_or_receive_automatic_gloss(monkeypatch):
    source = _photo(384)
    source.source_hash = ""
    data = np.full((384, 384, 3), .19, np.float32)
    y, x = np.indices((384, 384))
    detached = np.uint8(x >= 100)
    data[detached != 0] = .93
    matte = np.full(x.shape, 255, np.uint8)
    support = SimpleNamespace(frame=SimpleNamespace(photo=lambda _: data, unit=320.),
                              rect=(0, 0, 384, 384), matte=matte, ends=None, luminance=(.93, .93))
    monkeypatch.setattr(hair, "_support", lambda *_: support)
    monkeypatch.setattr(hair, "_groom_exclusion", lambda *_: detached)
    for module in (hair_part, stray_auto, stray_skin):
        monkeypatch.setattr(module, "inspect", lambda *_: {"status": "skip"})
    face = _face()
    initial = hair.inspect(source, face)
    data[detached != 0] = _rgb(.45 + .25*np.cos(x*.17 + y*.76))[detached != 0]
    assert initial == hair.inspect(source, face)
    assert initial["person_hair_p90"] == pytest.approx(.19)
    assert initial["person_hair_disorder"] == 0.
    values, report = hair_auto.plan(source, face, [], {}, 92)
    assert report["hair_lustre_unassigned"] is True
    assert set(values) == {"hair_silk", "hair_strand"}
    assert np.all(matte == 255)


def test_automatic_amounts_are_separate_and_strength_is_linear(monkeypatch):
    source, face = _photo(), _face()
    for module in (hair_part, stray_auto, stray_skin):
        monkeypatch.setattr(module, "inspect", lambda *_: {"status": "skip"})

    def plan(disorder, crossings, strength=100):
        monkeypatch.setattr(hair, "inspect", lambda *_: {
            "status": "ok", "person_hair_disorder": disorder,
            "person_hair_crossings": crossings, "person_hair_median": .22, "person_hair_p90": .34})
        return hair_auto.plan(source, face, [], {}, strength)[0]

    clean = plan(0., 0.)
    frizz, lines = plan(.013, 0.), plan(0., .015)
    assert frizz["hair_silk"] > lines["hair_silk"] == clean["hair_silk"]
    assert lines["hair_strand"] > frizz["hair_strand"] == clean["hair_strand"]
    assert frizz["hair_lustre"] == lines["hair_lustre"] == clean["hair_lustre"]
    assert plan(.013, 0., 50) == pytest.approx({k: .5*v for k, v in frizz.items()})


def test_paired_propagates_worker_errors_and_handles_unavailable_threads(monkeypatch):
    monkeypatch.setattr(hair_view.os, "cpu_count", lambda: 4)
    invocations = []

    def fail():
        invocations.append(True)
        raise RuntimeError("analysis error")

    with pytest.raises(RuntimeError, match="analysis error"):
        hair_view.paired(fail, lambda: 3)
    assert len(invocations) == 1

    def unavailable(**_):
        raise RuntimeError("no threads")

    monkeypatch.setattr(hair_view, "ThreadPoolExecutor", unavailable)
    assert hair_view.paired(lambda: 2, lambda: 3) == (2, 3)
