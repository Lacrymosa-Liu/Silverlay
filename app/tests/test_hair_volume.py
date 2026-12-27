"""Contour protection, ownership, projection and replay without a model download."""
from __future__ import annotations

import hashlib
import weakref

import numpy as np
import pytest

from qingying import engine, hair_volume as hair, hairline_auto, projection, recipe, segmentation


@pytest.fixture(autouse=True)
def clear():
    hair.close()
    hairline_auto.close()
    yield
    hair.close()
    hairline_auto.close()


def scene(monkeypatch, *, mode="clear", span=256, centers=(350,), level=382, tilt=0.):
    """A textured hair ring around a fixed face with ears and a visible part."""
    height, width = 721, 701
    y, x = np.indices((height, width), dtype=np.float32)
    theta = np.deg2rad(tilt)
    right = np.array([np.cos(theta), np.sin(theta)])
    down = np.array([-right[1], right[0]])
    parts = np.zeros((height, width), np.uint8)
    gray = np.full((height, width), .78, np.float32)
    faces = []
    for cx in centers:
        u = ((x-cx)*right[0]+(y-level)*right[1])/span
        v = ((x-cx)*down[0]+(y-level)*down[1])/span
        mass = (u/.72)**2 + ((v+.147)/.765)**2 < 1.
        skin = (u/.506)**2 + ((v-.096)/.594)**2 < 1.
        ears = ((np.abs(u)-.542)/.078)**2 + ((v-.08)/.13)**2 < 1.
        locks = mass & ~skin & ~ears & ((v < .05) | (np.abs(u) > .52))
        if mode == "none":
            locks[:] = False
        parts[locks] = 1
        parts[skin] = 3
        parts[ears] = 2
        gray[locks] = (.19+.073*np.sin(84.*u+29.*v))[locks]
        gray[skin | ears] = .57
        if mode == "ornament":
            gem = ((u+.19)/.095)**2 + ((v+.731)/.138)**2 < 1.
            parts[gem] = 5
            gray[gem] = .96
        if mode == "veil":
            band = (abs(u+.2)<.15) & (abs(v+.825)<.08)
            parts[band] = 4
            gray[band] = .96
        if mode == "arm":
            sleeve = (abs(u)<.52) & (abs(v+.96)<.125)
            parts[sleeve] = 2
            gray[sleeve] = .56
        if mode == "wall":
            gray[abs(u+.852)<.008] = .025
        if mode == "overhead":
            gray[(abs(v+1.)<.009) & (u<.19)] = .025
        mesh = np.zeros((478, 2))
        mesh[[33, 133, 263, 362], 0] = [-.302, -.148, .302, .148]
        mesh[[234, 454]] = [(-.5, .09), (.5, .09)]
        mesh[[10, 151, 9, 152], 1] = [-.425, -.26, -.13, .66]
        mesh[hairline_auto._LEFT_BROW+hairline_auto._RIGHT_BROW, 1] = -.135
        # A point beyond the usual oval on a turned face must also be pinned.
        mesh[468] = [.497, -.24]
        mesh = (mesh @ np.stack([right, down])*span+[cx, level])/[width-1, height-1]
        faces.append({"landmarks":mesh.tolist(),
                      "bbox":[*mesh.min(axis=0).tolist(), *np.ptp(mesh, axis=0).tolist()],
                      "face_count":len(centers)})
    semantic = np.eye(6, dtype=np.uint8)[parts]*255
    calls = []
    def segment(doc):
        calls.append(doc.width)
        return semantic, gray
    monkeypatch.setattr(segmentation, "_semantic", segment)
    rgb = np.dstack((gray, gray*.79, gray*.63))
    alpha = None
    if mode == "cutout":
        alpha = np.clip((x-163.)/5., 0., 1.)
    token = hashlib.sha256(rgb.tobytes()+mode.encode()).hexdigest()
    doc = engine.Document("volume.png", engine.srgb_to_linear(rgb), alpha, source_hash=token)
    grid = np.dstack((x, y, np.zeros_like(x)))
    return doc, grid, faces, calls, parts


def test_skip_invalid_owners_and_zero_are_exact_noops(monkeypatch):
    doc, grid, (face,), calls, _ = scene(monkeypatch)
    assert hair.apply(doc, grid, face, {}) is grid
    assert hair.inspect(doc, None)["status"] == "no_face"
    assert hair.inspect(doc, {"landmarks":[[0, 0]]})["status"] == "invalid"
    assert hair.apply(doc, grid, None, {"hair_crown":75}) is grid
    for value in (np.nan, np.inf, True, np.bool_(True), -100.1, 100.1, "1", None):
        with pytest.raises(ValueError):
            hair.apply(doc, grid, face, {"hair_crown":value})
    assert not calls
    segment = segmentation._semantic
    def missing(_):
        raise FileNotFoundError
    monkeypatch.setattr(segmentation, "_semantic", missing)
    assert hair.inspect(doc, face)["status"] == "unavailable"
    assert hair.apply(doc, grid, face, {"hair_crown":100}) is grid
    monkeypatch.setattr(segmentation, "_semantic", segment)
    assert hair.inspect(doc, face)["available"] == hair.KEYS
    assert hair.inspect(doc, face, [{}])["status"] == "overlap"


@pytest.mark.parametrize(("options", "reason"), [
    ({"mode":"ornament"}, "accessory"), ({"mode":"veil"}, "accessory"),
    ({"mode":"none"}, "hair"),
    ({"span":51}, "small"), ({"tilt":63}, "pose"),
])
def test_unreliable_contours_never_warp(monkeypatch, options, reason):
    doc, grid, (face,), _, _ = scene(monkeypatch, **options)
    info = hair.inspect(doc, face)
    assert info["status"] == reason and info["message"]
    assert not info["available"] and set(info["reasons"]) == set(hair.KEYS)
    assert hair.apply(doc, grid, face, dict.fromkeys(hair.KEYS, 100)) is grid


def test_crown_modes_have_distinct_reach_and_signed_strength(monkeypatch):
    doc, grid, (face,), calls, parts = scene(monkeypatch)
    original = grid.copy()
    whole, top, left, right = [
        hair.apply(doc, grid, face, {key:100})-grid for key in hair.KEYS]
    # Inverse map reads further down when the visible crown rises.
    assert .047 < whole[148, 350, 1]/256 < .07
    assert .087 < top[148, 350, 1]/256 < .114
    assert whole[268, 183, 0] > 3.5 and whole[268, 517, 0] < -3.5
    assert np.max(np.abs(top[:, :190])) == np.max(np.abs(top[:, 510:])) == 0.
    assert left[:, :, 0].max() > 9. and right[:, :, 0].min() < -9.
    assert not left[:, 350:].any() and not right[:, :350].any()
    for key in hair.KEYS:
        positive = hair.apply(doc, grid, face, {key:83})-grid
        negative = hair.apply(doc, grid, face, {key:-83})-grid
        assert np.sum(positive*negative) < 0.
        assert np.count_nonzero(positive) > 3000
        for mask in (parts==2, parts==3):
            assert not np.any(positive[mask])
        assert not np.any(positive[257:264, 325:375])
    assert calls == [doc.width]
    np.testing.assert_array_equal(grid, original)


def test_clipped_top_and_screen_side_skip_independently(monkeypatch):
    doc, grid, (face,), _, _ = scene(monkeypatch, level=231)
    info = hair.inspect(doc, face)
    assert info["available"] == hair.KEYS[2:]
    assert "上沿" in info["reasons"]["hair_crown"]
    assert hair.apply(doc, grid, face, {"hair_crown_top":-100}) is grid
    assert hair.apply(doc, grid, face, {"hair_volume_left":40}) is not grid
    doc, grid, (face,), _, _ = scene(monkeypatch, centers=(164,))
    info = hair.inspect(doc, face)
    assert "hair_volume_left" in info["reasons"] and "hair_volume_right" in info["available"]
    assert hair.apply(doc, grid, face, {"hair_volume_left":100}) is grid


def test_neighbour_and_wall_are_reserved(monkeypatch):
    doc, grid, (face,), calls, _ = scene(monkeypatch, mode="wall")
    separate = {"bbox":[.70,.31,.16,.25]}
    both = {"hair_volume_left":100, "hair_volume_right":100}
    assert hair.inspect(doc, face)["available"] == hair.KEYS
    info = hair.inspect(doc, face, [separate])
    assert "hair_volume_left" in info["available"]
    assert "hair_volume_right" in info["reasons"]
    delta = hair.apply(doc, grid, face, both, [separate])-grid
    assert not delta[:, 466:].any()
    assert np.abs(delta[235:351, 130:134]).max()<.004
    assert delta[:, :350, 0].max() > 2.
    assert len(calls) == 2


def test_overhead_line_limits_the_entire_crown_without_local_peaks(monkeypatch):
    doc, grid, (face,), _, _ = scene(monkeypatch, mode="overhead")
    assert set(hair.KEYS[:2]).issubset(hair.inspect(doc, face)["available"])
    for amount in (100, -100):
        moved = hair.apply(doc, grid, face, {"hair_crown":amount})-grid
        band = moved[148, 304:397, 1]
        assert 2. < abs(np.mean(band)) < 12. and np.ptp(band)<2.
        assert not moved[125:128, 244:374].any()


def test_hand_over_the_head_leaves_only_the_sides_available(monkeypatch):
    doc, grid, (face,), _, parts = scene(monkeypatch, mode="arm")
    info = hair.inspect(doc, face)
    assert info["available"] == hair.KEYS[2:]
    assert "遮挡" in info["reasons"]["hair_crown_top"]
    delta = hair.apply(doc, grid, face, dict.fromkeys(hair.KEYS, 100))-grid
    assert not delta[parts==2].any() and np.max(delta[..., 0]) > 5.


def test_scalar_grid_projection_and_preview_share_one_plan(monkeypatch):
    doc, grid, (face,), calls, _ = scene(monkeypatch, mode="cutout", tilt=17)
    params = dict(zip(hair.KEYS, (56, 42, 65, -82)))
    project = projection.projector(doc, recipe.validate_params(params), {"face":face})
    preview = engine.prepare_preview(doc, 361)
    small = projection.sampling_grid(351, 361, project)
    manual = hair.apply(preview, grid[::2, ::2], face, params)
    whole = hair.apply(doc, grid, face, params)
    np.testing.assert_allclose(manual, small*[700.,720.,1.], atol=.00015)
    np.testing.assert_allclose(manual, whole[::2, ::2], atol=.00015)
    np.testing.assert_allclose(hair.apply(doc, grid[..., 1], face, params),
                               whole[..., 1], atol=.00008)
    assert np.max(np.abs(whole-grid)) > 5.
    assert not np.any((whole-grid)[:, :168])
    np.testing.assert_array_equal(hair.apply(doc, doc.alpha, face, params), doc.alpha)
    assert len(calls) == 1


@pytest.mark.parametrize("signs", [(1,1,1,1), (-1,-1,-1,-1), (1,-1,-1,1)])
def test_extreme_combinations_do_not_fold_or_drag_features(monkeypatch, signs):
    doc, grid, (face,), _, _ = scene(monkeypatch, tilt=-24.)
    warp = hair.apply(doc, grid, face, dict(zip(hair.KEYS, np.multiply(100, signs))))
    y, x = np.gradient(warp[..., 0])
    v, u = np.gradient(warp[..., 1])
    jacobian = x*v-y*u
    assert .22 < jacobian.min() < 1. < jacobian.max() < 3.8
    indices = np.rint(np.array(face["landmarks"])*[700, 720]).astype(int)
    assert not np.any((warp-grid)[indices[:, 1], indices[:, 0]])
    for band in (warp[:22]-grid[:22], warp[-68:]-grid[-68:], warp[:, :22]-grid[:, :22]):
        assert not band.any()


def test_cancelled_tile_does_not_change_source_or_poison_cache(monkeypatch):
    doc, grid, (face,), _, _ = scene(monkeypatch)
    params = dict.fromkeys(hair.KEYS, 75)
    before = grid.copy()
    expected = hair.apply(doc, grid, face, params)
    for stop in (1, 3, 5):
        count = 0
        def cancel():
            nonlocal count
            count += 1
            if count == stop:
                raise engine.RenderCancelled
        with pytest.raises(engine.RenderCancelled):
            hair.apply(doc, grid, face, params, checkpoint=cancel)
    np.testing.assert_array_equal(grid, before)
    monkeypatch.setenv("SILVERLAY_NATIVE", "0")
    np.testing.assert_allclose(hair.apply(doc, grid, face, params), expected, atol=.00015)


def test_cached_fields_are_bounded_and_do_not_keep_documents(monkeypatch):
    doc, grid, (face,), _, _ = scene(monkeypatch)
    for i in range(8):
        frame = engine.Document(str(i), doc.rgb, source_hash=f"{i:064x}")
        held = weakref.ref(frame)
        assert hair.apply(frame, grid[::4, ::4], face, {"hair_crown":40}) is not None
        del frame
        assert held() is None
    used = sum(a.nbytes for plan in hair._cache.values() for a in plan.weights)
    used += sum(flow.nbytes for flow, _ in hair._flows.values())
    assert 0 < used < 30*1024**2


def test_two_people_recipe_replay_and_source_ownership(monkeypatch, tmp_path):
    doc, _, (left, right), _, _ = scene(monkeypatch, centers=(175,525), span=151)
    base = engine.render(doc, {})
    state = {"face":left, "people":[{"face":right, "params":{"hair_crown_top":-55}}]}
    params = {"hair_crown":65}
    recipe.save_recipe(tmp_path/"volume.json", doc, params, state)
    item = recipe.load_recipe(tmp_path/"volume.json")
    both = engine.render(doc, params, portrait_state=state)
    replay = engine.render(doc, item["params"], portrait_state=item["portrait_state"])
    only = engine.render(doc, params, portrait_state={"face":left})
    np.testing.assert_array_equal(both, replay)
    np.testing.assert_array_equal(base[:, 350:], only[:, 350:])
    np.testing.assert_array_equal(both[:, :350], only[:, :350])
    assert np.max(abs(only-base)[:, :350]) > .15
    assert np.max(abs(both-base)[:, 350:]) > .15


@pytest.mark.parametrize(("first", "second"), [
    ((100,100,100,100,0), (-100,-100,-100,-100,0)),
    ((-70,45,20,90,0), (0,0,0,0,0)),
    ((40,20,36,-24,0), (40,20,36,-24,95)),
    ((0,0,0,0,100), (0,0,0,0,-100)),
    ((55,-5,-40,80,93), (55,-5,-40,80,-95)),
])
def test_temporary_motion_samples_the_original_resolved_pixels(monkeypatch, first, second):
    doc, _, (face,), _, _ = scene(monkeypatch, tilt=11.)
    keys = (*hair.KEYS, "hairline_auto")
    before, after = (dict(zip(keys, row)) for row in (first, second))
    def canonical(values):
        image = engine.render(doc, values, portrait_state={"face":face})
        return np.uint8(np.rint(image*255.))
    source = canonical(before)
    expected = canonical(after)
    assert not np.array_equal(expected, source)
    source.flags.writeable = False
    clip = (84,25,550,411)
    a,b,c,d = clip
    def estimate(box):
        return hair.feedback(doc,source,box,face,before,after,lambda:None)
    patch = estimate(clip)
    assert patch is not None and patch.dtype==np.uint8
    assert np.abs(expected[b:d,a:c].astype(float)-patch).mean()<.55
    # Native views must agree at the same pixel after panning. The display
    # overlay never becomes the input to the next slider update.
    full = estimate((0,0,doc.width,doc.height))
    np.testing.assert_array_equal(full[b:d,a:c],patch)
    np.testing.assert_array_equal(patch,estimate(clip))
    np.testing.assert_array_equal(full[346:500,280:410],source[346:500,280:410])


def test_gesture_requires_unchanged_post_geometry_and_one_sitter(monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QRectF
    from qingying import display_color
    from qingying.canvas import rgb_image
    from qingying.live_preview import DragFeedback

    doc, _, (face,), _, _ = scene(monkeypatch)
    p = recipe.default_params()
    state = recipe.validate_portrait_state({"face":face})
    image = rgb_image(engine.render(doc,p,portrait_state=state))
    held = image.copy()
    canvas = SimpleNamespace(source_after=image, width=lambda:doc.width, height=lambda:doc.height,
                             image_rect=lambda:QRectF(0,0,doc.width,doc.height),
                             loading_name="", show_mask=False)
    def attempt(params=p, selection=state):
        canvas.precise_origin = doc, params, selection, doc
        gesture = DragFeedback(canvas,doc)
        mode = gesture.plan({**params,"hair_crown":65},selection)
        return gesture, mode
    gesture, mode = attempt()
    assert mode=="hair_shape"
    changed = {**p,"hair_crown":65}
    patch = gesture.estimate(mode,changed,state,display_color.Profile(),"off",lambda:False)
    assert patch.image!=held and canvas.source_after==held and patch.image.size()==held.size()
    with pytest.raises(engine.RenderCancelled):
        gesture.estimate(mode,changed,state,display_color.Profile(),"off",lambda:True)
    assert gesture.plan({**p,"hairline_auto":35},state)==mode
    assert gesture.plan({**changed,"skin_smooth":5},state) is None
    assert gesture.plan({**changed,"hairline_auto":35},state) is None
    assert gesture.plan({**p,"hair_stray_face":25},state) is None
    assert gesture.plan({**p,"hair_stray_face":20},state) is None
    for option in ({"lens_distortion":5},{"face_slim":20},{"film_border":"black"},
                   {"hairline_shift":20}):
        assert attempt({**p,**option})[1] is None
    for option in ({"frame":{"bounds":[0,.1,.9,.8]}},{"liquify":[{}]},
                   {"face":{**face,"face_count":2}},{"people":[{}]}):
        assert attempt(selection={**state,**option})[1] is None
