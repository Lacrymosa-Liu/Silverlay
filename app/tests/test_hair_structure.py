"""Check the composed source-space treatment as well as its CPU reference."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from qingying import (engine, gpu, hair_colour as hair, hair_gpu, hair_part, hair_pipeline,
                      hair_structure as structure, hair_view, stray_auto)
from tests.test_hair_groom import _interrupted_group


def _planes(light, unit=400., mask=None, scalp=None):
    neutral = np.dstack((light, light*0, light*0))
    if mask is None:
        mask = np.full(light.shape, 255, np.uint8)
    rgb = cv2.cvtColor(neutral, cv2.COLOR_Lab2RGB)
    maps = structure.analyse(rgb, mask, unit, scalp)
    return maps, cv2.split(maps[-1].astype(np.float32)/128.)


def _apply(light, settings, planes):
    lab = np.dstack((light, light*0, light*0))
    hair._flow(lab, np.ones_like(light), 1., settings, material=planes)
    return lab[..., 0]


@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("silk", [0., 100.])
def test_no_second_crossing_or_reverse_ghost_after_an_earlier_edit(sign, silk):
    y, x = np.indices((224, 256), np.float32)
    base = 40.+10.*np.cos(.34*x)
    line = np.exp(-.5*((y-80.-.25*x)/.85)**2)
    original = base+sign*12.*line
    maps, planes = _planes(original)
    assert maps[3].max() > 170
    for remaining in (0., .5, 1.):
        current = base+sign*12.*remaining*line
        result = _apply(current, {"hair_silk": silk, "hair_strand": 100.}, planes)
        error = np.abs(result-base)[line > .70]
        assert error.max() < (1.1 if remaining else .02)


@pytest.mark.parametrize("scale, angle", [(.68, .37), (1., -.8)])
def test_interrupted_hair_reconnects_without_losing_the_underlying_fibres(scale, angle):
    clean, src, body, fibres = _interrupted_group(scale, angle)
    _, material = _planes(src, 420.*scale)
    settings = {"hair_silk": 100.}
    core = np.s_[34:-34, 34:-34]
    reference = _apply(src, settings, None)
    result = _apply(src, settings, material)
    error = (result-clean)[core]
    assert np.std(error) < .98*np.std((reference-clean)[core])
    for signal in (body[core], fibres[core]):
        assert abs(np.mean(error*signal)) < .10*np.mean(signal**2)


def test_matte_and_verified_scalp_veto_unrelated_donors():
    y, x = np.indices((170, 217), np.float32)
    tone = 34.+8.*np.sin(.51*x+.19*y)+4.*np.cos(.13*x)
    alpha = np.uint8((x > 27) & (y < 160))*255
    scalp = np.float32((x > 80) & (x < 91))
    maps, _ = _planes(tone, 310., alpha, scalp)
    other, _ = _planes(np.where(alpha, tone, 96.), 310., alpha, scalp)
    for a, b in zip(maps, other):
        assert not a.flags.writeable
        np.testing.assert_array_equal(a, b)
    assert not maps[-1][(alpha == 0) | (scalp == 1), :3].any()
    assert maps[-1][..., 0].any() and maps[-1][..., 2].any()


def test_head_cache_is_shared_between_preview_and_export_but_not_neighbours(monkeypatch):
    h, w = 149, 1037
    y, x = np.indices((h, w), np.float32)
    light = .12+.09*np.cos(x*.5+.05*y)
    doc = engine.Document("private.png", np.dstack((light, light, light)), source_hash="d"*64)
    frame = hair_view.Frame(w, h, (0, 0, w, h), w, h, None, None, 355.)
    matte = np.full((h, w), 255, np.uint8)
    d = hair.Support(frame, (0, 0, w, h), matte, matte, np.float32([32., 0., 0.]),
                     np.float32([2., 0., 0.]), h*w, (.2, .6))
    monkeypatch.setattr(hair, "_support", lambda *_: d)
    monkeypatch.setattr(hair, "_groom_exclusion", lambda *args: np.uint8(x > 990))
    monkeypatch.setattr(hair_part, "crown_support", lambda *args: None)
    face = {"landmarks": np.zeros((478, 2), np.float32)}
    neighbour = {"landmarks": np.ones((478, 2), np.float32)}
    structure.source_map.clear()
    preview = engine.prepare_preview(doc, 510)
    data = structure.source_map(preview, face)
    assert data is structure.source_map(doc, face)
    assert data is not structure.source_map(doc, face, [neighbour])
    assert max(data.alpha.shape) == 960
    assert data.detached and not data.alpha[:, -15:].any()
    size = 263, 1851
    whole = data.tile(size, (0, 0, 1851, 263))
    for a, b, r, t in ((0, 0, 917, 241), (730, 17, 1851, 263)):
        piece = data.tile(size, (a, b, r, t))
        for left, right in zip(piece, whole):
            np.testing.assert_array_equal(left, right[b:t, a:r])
    image = frame.photo(doc)
    treated = hair.finish(doc, image, face, {"hair_lustre": 90., "hair_silk": 80.})
    np.testing.assert_array_equal(treated[:, 991:], image[:, 991:])
    assert np.max(abs(treated-image)) > .002
    structure.source_map.clear()
    monkeypatch.setattr(structure, "source_map", lambda *_: pytest.fail("root-only analysis"))
    hair.finish(doc, image, face, {"hair_root_balance": 80.})


def test_crown_projection_uses_the_actual_pixel_centres(monkeypatch):
    source = SimpleNamespace(width=6000, height=4000)
    frame = hair_view.Frame(6000, 4000, (1570, 648, 5506, 4000), 1330, 1133, None, None, 824.)
    part = hair_part._Part("ok", "", np.full((15, 9, 2), .5, np.float32), 236, 414)
    monkeypatch.setattr(hair_part, "_plan", lambda *args: part)
    centre = np.float64([3538.2, 1716.4])
    monkeypatch.setattr(hair_part, "_frame", lambda *args: (centre, np.eye(2), 824., None))
    field = hair_part.crown_support(source, {}, [], frame, (540, 220, 751, 472))
    y, x = np.indices(field.shape)
    actual = np.array([np.average(x, weights=field), np.average(y, weights=field)])
    expected = (centre-[1570,648]+.5)*[1330./3936, 1133./3352]-.5-[540,220]
    np.testing.assert_allclose(actual, expected, atol=.16)


def test_cleaned_background_cannot_inherit_hair_colour(monkeypatch):
    settings = dict(hair_part_fill=0., hair_stray_background=80., hair_stray_face=0., hair_lustre=90.)
    monkeypatch.setattr(hair_pipeline, "_settings", lambda *_: [({}, settings, [])])
    image = np.full((534, 89, 3), .15, np.float32)

    def clean(_, rgb, *args):
        out = rgb.copy()
        out[255:258, 34:61, 1] = .42
        return out

    monkeypatch.setattr(stray_auto, "apply", clean)
    monkeypatch.setattr(hair, "finish", lambda _, rgb, *args: rgb+.23)
    result = hair_pipeline.surface(None, image, {}, {}, lambda: None)
    expected = image+.23
    expected[255:258, 34:61] = [.15, .42, .15]
    np.testing.assert_array_equal(result, expected)


def test_five_radius_donors_use_real_opencl_when_available(monkeypatch):
    if not gpu.enabled():
        pytest.skip("OpenCL disabled")
    pytest.importorskip("pyopencl")
    try:
        with gpu._LOCK:
            gpu._init()
    except Exception as error:
        pytest.skip(f"No GPU runtime: {error}")
    y, x = np.indices((262, 273), dtype=np.float32)
    tone = 42.+6.*np.cos(x*.45+y*.23)+8.*np.exp(-.5*(y-58.-.23*x)**2)
    weights = np.uint8(255*((x >= 11) & (y > 7)))
    with monkeypatch.context() as patch:
        patch.setenv("QINGYING_GPU", "0")
        baseline = _planes(tone, 405., weights)[1]
    current = _planes(tone, 405., weights)[1]
    assert gpu.STATUS["last_operation"] == "hair_trace"
    np.testing.assert_allclose(current, baseline, atol=1./128.)
    assert hair_gpu.trace(x, y, tone, weights, np.ones(5, np.float32)) is None


def test_fit_proof_shows_source_corrections_and_only_skips_native_detail(monkeypatch):
    y, x = np.indices((110, 172), np.float32)
    tone = 40.+7.*np.cos(.39*x)+10.*np.exp(-.5*(y-30.-.33*x)**2)
    _, material = _planes(tone, 280.)
    with monkeypatch.context() as patch:
        patch.setattr(hair, "_silk_plan", lambda *_: pytest.fail("duplicate full search"))
        draft = np.dstack((tone, tone*0, tone*0))
        hair._flow(draft, np.ones_like(tone), .68, {"hair_silk": 85.}, material=material, proof=True)
    final = _apply(tone, {"hair_silk": 85.}, material)
    assert np.mean(abs(draft[..., 0]-tone)) > .05
    assert np.mean(abs(draft[..., 0]-final)) < .5


def test_trace_falls_back_if_a_device_call_fails(monkeypatch):
    y, x = np.indices((263, 256), np.float32)
    tone = .44*x+5.*np.cos(x*.16+y*.2)
    monkeypatch.setattr(gpu, "enabled", lambda: False)
    reference = _planes(tone)[1]
    errors = []
    monkeypatch.setattr(gpu, "enabled", lambda: True)
    monkeypatch.setattr(gpu, "failed", errors.append)

    def fail(*args):
        raise RuntimeError("device lost")

    monkeypatch.setattr(hair_gpu, "_run", fail)
    np.testing.assert_array_equal(_planes(tone)[1], reference)
    assert len(errors) == 1
