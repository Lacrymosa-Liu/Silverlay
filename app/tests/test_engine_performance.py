"""Numerical/ownership contracts for allocation and cancellation optimizations."""
import numpy as np
import pytest

from qingying import engine


def test_transfer_functions_keep_exact_float32_values_and_source_ownership():
    rng = np.random.default_rng(9)
    source = rng.uniform(-.2, 2, (71, 63, 3)).astype(np.float32)[::2, ::2]
    source[0, :4, 0] = [0, .0031308, .04045, 1]
    before = source.copy()
    source.flags.writeable = False
    encoded = np.where(source <= .0031308, source*12.92,
                       1.055*np.power(np.maximum(source, 0), 1/2.4)-.055).astype(np.float32)
    decoded = np.where(source <= .04045, source/12.92,
                       np.power(np.maximum((source+.055)/1.055, 0), 2.4)).astype(np.float32)
    for actual, expected in [(engine.linear_to_srgb(source), encoded),
                             (engine.srgb_to_linear(source), decoded)]:
        np.testing.assert_array_equal(actual, expected)
        assert actual.flags.c_contiguous and actual.flags.writeable
        assert not np.shares_memory(actual, source)
    np.testing.assert_array_equal(source, before)


def test_neutral_render_owns_result_and_never_mutates_document():
    source = np.linspace(0, 1.4, 16*24*3, dtype=np.float32).reshape(16, 24, 3)
    original = source.copy()
    doc = engine.Document("test.png", source)
    result = engine.render(doc, {})
    np.testing.assert_array_equal(result, np.clip(engine.linear_to_srgb(source), 0, 1))
    result[:] = 0
    np.testing.assert_array_equal(source, original)


def test_superseded_render_stops_before_later_filters_and_keeps_source(monkeypatch):
    from qingying import portrait
    source = np.full((32, 48, 3), .18, dtype=np.float32)
    original = source.copy()
    doc = engine.Document("test.png", source)
    with pytest.raises(engine.RenderCancelled):
        engine.render_with_alpha(doc, {}, cancel_check=lambda: True)
    converted = False
    transfer = engine.linear_to_srgb

    def mark_converted(rgb):
        nonlocal converted
        output = transfer(rgb)
        converted = True
        return output

    def must_not_run(*args, **kwargs):
        pytest.fail("Superseded preview continued into a later expensive filter")

    monkeypatch.setattr(engine, "linear_to_srgb", mark_converted)
    monkeypatch.setattr(portrait, "apply_skin", must_not_run)
    with pytest.raises(engine.RenderCancelled):
        engine.render_with_alpha(doc, {"exposure": 1, "skin_smooth": 30},
                                 portrait_mask=np.ones(source.shape[:2], np.float32),
                                 cancel_check=lambda: converted)
    assert converted
    np.testing.assert_array_equal(source, original)


def test_hair_fill_precedes_geometry(monkeypatch):
    from qingying import geometry, hair, hair_fill, hair_geometry
    source = np.full((32, 48, 3), .18, dtype=np.float32)
    calls = []

    def cleanup(rgb, state, alpha, protected=None):
        assert state["hair_cleanup"][0]["strength"] == pytest.approx(.4)
        calls.append("cleanup")
        return rgb.copy()

    def fill(rgb, state, alpha, protected=None):
        assert state["hair_fill"][0]["strength"] == pytest.approx(.15)
        calls.append("fill")
        return rgb.copy()

    def line(rgb, guide, amount, alpha):
        calls.append("hairline")
        return rgb.copy(), alpha

    def face_geometry(rgb, face, params, liquify, alpha):
        assert params.get("head_size", 0) == 0
        calls.append("face_geometry")
        return rgb.copy(), alpha

    monkeypatch.setattr(hair, "apply_hair_cleanup", cleanup)
    monkeypatch.setattr(hair_fill, "apply_hair_fill", fill)
    monkeypatch.setattr(hair_geometry, "apply_hairline", line)
    monkeypatch.setattr(geometry, "apply_geometry", face_geometry)
    state = {"face": {"landmarks": [[.5, .5]]*478, "bbox": [.3, .3, .4, .4]},
             "hairline": {"points": [[.3, .2], [.7, .2]], "radius": .05},
             "hair_cleanup": [{"points": [[.2, .2]], "radius": .005, "strength": .8}],
             "hair_fill": [{"points": [[.3, .2]], "source": [.2, .2], "radius": .005, "strength": .5}],
             # The stub face has no usable features; the user accepted that.
             "hair_protect": {"faces": [], "allow_unprotected": True}}
    engine.render(engine.Document("test.png", source),
                  {"hair_cleanup_amount": 50, "hair_fill_amount": 30,
                   "hairline_shift": 10, "face_width": 5},
                  portrait_state=state)
    assert calls == ["cleanup", "fill", "hairline", "face_geometry"]


def test_unready_head_operator_is_not_available():
    with pytest.raises(ValueError,match="head_size"):
        engine.render(engine.Document("test.png",np.full((24,32,3),.2,np.float32)),{"head_size":-25})


def test_cached_colour_preserves_live_skin_controls_and_owned_results(monkeypatch):
    rng=np.random.default_rng(12)
    source=rng.uniform(.03,.6,(96,128,3)).astype(np.float32)
    doc=engine.Document("source.png",source);before=source.copy()
    mask=np.ones(source.shape[:2],np.float32)
    cache=engine.RenderCache();calls=[];original=engine._render_color
    def counted(*args):calls.append(1);return original(*args)
    monkeypatch.setattr(engine,"_render_color",counted)
    params={"exposure":.1,"vibrance":20,"contrast":5,"skin_smooth":30}
    first=engine.render_with_alpha(doc,params,mask,cache=cache)[0]
    first[:]=0
    changed={**params,"skin_smooth":85,"skin_shine":60}
    actual=engine.render_with_alpha(doc,changed,mask,cache=cache)[0]
    assert len(calls)==1 and cache.hits==1
    expected=engine.render(doc,changed,mask)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(source,before)
    assert not np.shares_memory(actual,source)


@pytest.mark.parametrize("change",[{"exposure":.4},{"temperature":15},{"tint":-5},
    {"highlights":10},{"shadows":9},{"whites":5},{"blacks":-10},{"contrast":10},
    {"saturation":15},{"vibrance":30},{"curve":[[0,0],[.5,.6],[1,1]]},
    {"hsl":{"red":{"h":10,"s":20,"l":4}}}])
def test_colour_changes_invalidate_prefix_cache(change):
    source=np.linspace(.01,.5,30*40*3,dtype=np.float32).reshape(30,40,3)
    doc=engine.Document("source.png",source);cache=engine.RenderCache()
    engine.render_with_alpha(doc,{},cache=cache)
    actual=engine.render_with_alpha(doc,change,cache=cache)[0]
    np.testing.assert_array_equal(actual,engine.render(doc,change))
    assert cache.hits==0 and cache.misses==2 and len(cache.entries)==1


def test_prefix_budget_eviction_source_replacement_and_cancellation():
    size=30*40*3*4;cache=engine.RenderCache(max_bytes=size*2)
    docs=[engine.Document(str(i),np.full((30,40,3),.1+i*.02,np.float32)) for i in range(4)]
    for doc in docs:engine.render_with_alpha(doc,{},cache=cache)
    assert cache.nbytes==size*2 and len(cache.entries)==2
    doc=docs[-1];doc.rgb=np.full_like(doc.rgb,.6)
    actual=engine.render_with_alpha(doc,{},cache=cache)[0]
    np.testing.assert_array_equal(actual,engine.render(doc,{}))
    assert cache.hits==0
    big=engine.Document("big",np.full((100,100,3),.2,np.float32))
    engine.render_with_alpha(big,{},cache=cache)
    assert cache.nbytes<=cache.max_bytes and id(big) not in cache.entries
    with pytest.raises(engine.RenderCancelled):
        engine.render_with_alpha(doc,{},cache=cache,cancel_check=lambda:True)
    cache.clear();assert cache.nbytes==0
