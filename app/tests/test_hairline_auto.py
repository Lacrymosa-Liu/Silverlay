"""Exercise hair roots, source/preview agreement, and per-person projection.

The fixture replaces only the model's semantic map. Actual field estimation,
colour conversion, resampling, engine rendering and recipe replay run locally.
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np
import pytest

from qingying import engine, hairline_auto as hair, projection, recipe, segmentation


@pytest.fixture(autouse=True)
def _clear_profiles():
    hair.close()
    yield
    hair.close()


def _scene(monkeypatch, *, tilt=0., mode="clear", width=641, centers=(.5,), span=.48):
    edge = width-1
    angle = np.deg2rad(tilt)
    axis = np.array([np.cos(angle), np.sin(angle)])
    down = np.array([-axis[1], axis[0]])
    y, x = np.indices((width, width), dtype=np.float32) / edge
    sem = np.zeros((width, width, 6), np.uint8)
    sem[..., 0] = 255
    gray = np.full_like(x, .53)
    faces = []
    for cx in centers:
        cy = .53
        a = ((x-cx)*axis[0] + (y-cy)*axis[1]) / span
        b = ((x-cx)*down[0] + (y-cy)*down[1]) / span
        # A visible, slightly asymmetric hairline, independent of mesh point 10.
        root = (-.50 if mode != "bangs" else -.232) + .36*a*a + .032*a
        root += .017 * np.exp(-.5 * (a/.045)**2)
        if mode == "swept":
            root -= .057
        mass = (np.abs(a) < .49) & (b >= -.747) & (b < .65)
        strand = mass & (b < root)
        if mode == "bald":
            strand[:] = False
        sem[mass] = 0
        sem[..., 1][strand] = 255
        sem[..., 3][mass & ~strand] = 255
        gray[mass] = (.74+.024*np.sin(a*75 + b*63))[mass]
        gray[strand] = (.22+.06*np.sin(a*113+b*37))[strand]
        if mode == "accessory":
            gem = (np.abs(a) < .072) & (b < -.40) & (b > -.65)
            sem[gem] = 0
            sem[..., 5][gem] = 255
        if mode == "fringe":
            for pos in (-.12, -.071, -.021, .05, .089, .123):
                gray[(np.abs(a-pos) < .006) & (b > root-.04) & (b < root+.075)] = .07
        if mode == "shadow":
            gray[(np.sin(a*51) > 0) & (b < -.12)] *= .28
        if mode == "gap":
            mask = np.abs(a) < .054
            sem[mask] = 0
            sem[..., 0][mask] = 255
        p = np.zeros((478, 2))
        p[[33, 133, 263, 362], 0] = [-.305, -.105, .305, .105]
        p[[234, 454]] = [(-.5, .09), (.5, .09)]
        p[[10, 9, 151, 152, 1], 1] = [-.43, -.135, -.25, .68, .205]
        p[hair._LEFT_BROW + hair._RIGHT_BROW, 1] = -.135
        p = p @ np.stack([axis, down]) * span + [cx, cy]
        faces.append({"landmarks": p.tolist(),
                      "bbox": [*p.min(0).tolist(), *np.ptp(p, axis=0).tolist()],
                      "face_count": len(centers)})
    calls = []
    def segment(doc):
        calls.append(doc.width)
        return sem, gray
    monkeypatch.setattr(segmentation, "_semantic", segment)
    rgb = np.stack([gray, gray*.94, gray*.87], axis=-1).astype(np.float32)
    doc = engine.Document("hairline.png", engine.srgb_to_linear(rgb),
                          source_hash=hashlib.sha256(rgb.tobytes()).hexdigest())
    return doc, rgb, faces, calls


def test_disabled_and_unavailable_never_move_pixels(monkeypatch):
    doc, rgb, (face,), calls = _scene(monkeypatch)
    assert hair.apply(doc, rgb, face, 0) is rgb
    assert hair.inspect(doc, None)["status"] == "no_face"
    assert hair.apply(doc, rgb, None, 100) is rgb
    for bad in (True, np.bool_(False), np.nan, np.inf, -101, 101, "5", None):
        with pytest.raises(ValueError):
            hair.apply(doc, rgb, face, bad)
    assert not calls
    original = segmentation._semantic
    def missing(_):
        raise FileNotFoundError
    monkeypatch.setattr(segmentation, "_semantic", missing)
    assert hair.inspect(doc, face)["status"] == "unavailable"
    assert hair.apply(doc, rgb, face, 80) is rgb
    monkeypatch.setattr(segmentation, "_semantic", original)
    assert hair.inspect(doc, face)["status"] == "ok"


@pytest.mark.parametrize(("mode", "expected"), [
    ("accessory","accessory"), ("bald","no_hair"), ("bangs","covered"),
    ("fringe","covered"), ("shadow","covered"), ("gap","covered"),
])
def test_occluded_or_missing_hair_is_untouched(monkeypatch, mode, expected):
    doc, rgb, (face,), _ = _scene(monkeypatch, mode=mode)
    result = hair.inspect(doc, face)
    assert result["status"] == expected and result["message"]
    assert "points" not in result
    for amount in (-100, 100):
        assert hair.apply(doc, rgb, face, amount) is rgb


def test_face_size_pose_and_frame_limits(monkeypatch):
    doc, _, (face,), calls = _scene(monkeypatch, span=.12)
    assert hair.inspect(doc, face)["status"] == "small"
    assert not calls
    doc, rgb, (face,), calls = _scene(monkeypatch)
    oblique = copy.deepcopy(face)
    oblique["landmarks"][1][0] += .17
    assert hair.inspect(doc, oblique)["status"] == "pose"
    assert not calls
    edge = copy.deepcopy(face)
    edge["landmarks"] = (np.array(face["landmarks"]) - [0, .27]).tolist()
    assert hair.inspect(doc, edge)["status"] == "cropped"
    assert hair.apply(doc, rgb, edge, 77) is rgb
    assert hair.inspect(doc, {"landmarks":[[0.,0.]]*468})["status"] == "no_face"


@pytest.mark.parametrize("strength", [-100, -35, 35, 100])
def test_measured_root_moves_with_the_correct_sign_and_anchors(monkeypatch, strength):
    doc, rgb, (face,), calls = _scene(monkeypatch)
    old = rgb.copy()
    result = hair.inspect(doc, face)
    assert result["status"] == "ok" and len(result["points"]) == 41
    assert .05 < result["travel_ratio"] <= .057
    warped = hair.apply(doc, rgb, face, strength)
    center = doc.width//2
    def root(pixels):
        return int(np.flatnonzero(pixels[95:250, center, 0] > .60)[0]) + 95
    assert abs(root(rgb)-root(warped)-strength*.01*result["max_pixels"]) <= 1.2
    assert len(calls) == 1
    assert not np.shares_memory(rgb, warped)
    np.testing.assert_array_equal(rgb, old)
    np.testing.assert_array_equal(warped[:110], rgb[:110])
    np.testing.assert_array_equal(warped[284:], rgb[284:])
    np.testing.assert_array_equal(warped[:, :167], rgb[:, :167])
    np.testing.assert_array_equal(warped[:, 474:], rgb[:, 474:])
    assert warped.min() >= old.min() and warped.max() <= old.max()


def test_root_follows_the_image_instead_of_a_fixed_forehead_template(monkeypatch):
    doc, _, (face,), _ = _scene(monkeypatch)
    base = np.array(hair.inspect(doc, face)["points"])
    other, _, (same,), _ = _scene(monkeypatch, mode="swept")
    assert face == same
    shifted = np.array(hair.inspect(other, same)["points"])
    assert .021 < np.median(base[:, 1]-shifted[:, 1]) < .032


@pytest.mark.parametrize("tilt", [-27., 0., 31.])
@pytest.mark.parametrize("strength", [-100, 100])
def test_monotone_field_follows_the_head_and_agrees_with_overlay(monkeypatch, tilt, strength):
    doc, rgb, (face,), _ = _scene(monkeypatch, tilt=tilt)
    assert hair.inspect(doc, face)["status"] == "ok"
    p = recipe.validate_params({"hairline_auto": strength})
    state = recipe.validate_portrait_state({"face":face})
    project = projection.projector(doc, p, state)
    field = projection.sampling_grid(doc.width, doc.height, project)
    y, x = np.indices(rgb.shape[:2], dtype=np.float32)
    dx = field[..., 0]*(doc.width-1)-x
    dy = field[..., 1]*(doc.height-1)-y
    axis, down = hair._frame(face, doc.width, doc.height)[1]
    assert (strength * (dx*down[0]+dy*down[1])).max() > 1200
    assert np.max(np.abs(dx*axis[0]+dy*axis[1])) < .0002
    uy, ux = np.gradient(dx)
    vy, vx = np.gradient(dy)
    determinant = (1.+ux)*(1.+vy)-uy*vx
    assert .55 < determinant.min() <= determinant.max() < 1.95
    plane = hair.apply(doc, rgb[..., 1], face, strength)
    pair, _ = project(rgb)
    np.testing.assert_array_equal(plane, pair[..., 1])


def test_cached_measurement_never_bypasses_alpha_or_neighbour_guards(monkeypatch):
    doc, rgb, (face,), calls = _scene(monkeypatch)
    assert hair.inspect(doc, face)["status"] == "ok"
    near = [{"bbox":[.46, .29, .11, .22]}]
    assert hair.inspect(doc, face, near)["status"] == "overlap"
    assert hair.apply(doc, rgb, face, -100, near) is rgb
    assert hair.inspect(doc, face, [{"bbox":[.01,.75,.11,.22]}])["status"] == "ok"
    doc.alpha = np.ones(rgb.shape[:2], np.float32)
    doc.alpha[:9, :8] = 0.
    assert hair.apply(doc, doc.alpha, face, 100) is doc.alpha
    assert hair.apply(doc, rgb, face, 100) is not rgb
    doc.alpha[193, 320] = .70
    assert hair.inspect(doc, face)["status"] == "alpha"
    assert hair.apply(doc, rgb, face, 100) is rgb
    assert hair.inspect(engine.prepare_preview(doc, 370), face)["status"] == "alpha"
    assert len(calls) == 1


def test_small_preview_and_current_toning_reuse_the_unedited_original(monkeypatch):
    doc, rgb, (face,), calls = _scene(monkeypatch)
    small = engine.prepare_preview(doc, 321)
    a = hair.inspect(small, face)
    b = hair.inspect(doc, face)
    assert a["status"] == b["status"] == "ok"
    assert a["travel_ratio"] == b["travel_ratio"]
    np.testing.assert_allclose(a["points"], b["points"], atol=1e-7)
    colored = np.float32(rgb*.65+.10)
    ref = hair.apply(doc, rgb, face, 92)
    other = hair.apply(doc, colored, face, 92)
    np.testing.assert_allclose(other, ref*.65+.10, atol=5e-7)
    assert len(calls) == 1
    hair.close()
    assert hair.inspect(doc, face)["status"] == "ok"
    assert len(calls) == 2


def test_large_tiled_sampling_matches_full_grid_even_at_row_joins(monkeypatch):
    from qingying import resample
    doc, rgb, (face,), _ = _scene(monkeypatch, width=1351, span=.59, tilt=17)
    result = hair._plan(doc, face, ())
    frame = hair._frame(face, doc.width, doc.height)
    box = hair._bounds(result.profile, frame)
    x0, y0, x1, y1 = box
    assert y1-y0 > 320
    distance = hair._distance(frame, result.profile, -100, box)
    yy, xx = np.indices((y1-y0, x1-x0), np.float32)
    normal = frame[1][1].astype(np.float32)
    whole = resample.sample(np.ascontiguousarray(rgb[y0:y1, x0:x1]),
                            xx+distance*normal[0], yy+distance*normal[1])
    tiles = hair.apply(doc, rgb, face, -100)
    np.testing.assert_allclose(tiles[y0:y1, x0:x1], whole, atol=5e-5)


def test_superseded_render_does_not_mutate_input(monkeypatch):
    doc, rgb, (face,), _ = _scene(monkeypatch)
    before = rgb.copy()
    def checkpoint():
        checkpoint.count += 1
        if checkpoint.count == 3:
            raise engine.RenderCancelled
    checkpoint.count = 0
    with pytest.raises(engine.RenderCancelled):
        hair.apply(doc, rgb, face, 100, (), checkpoint)
    np.testing.assert_array_equal(before, rgb)


def test_replay_and_per_person_ownership_in_the_real_engine(monkeypatch, tmp_path):
    doc, _, (face, second), calls = _scene(monkeypatch, centers=(.25,.75), span=.32)
    state = {"face":face, "people":[{"face":second,"params":{"hairline_auto":85}}]}
    p = {"hairline_auto":-90}
    recipe.save_recipe(tmp_path/"people.json", doc, p, state)
    item = recipe.load_recipe(tmp_path/"people.json")
    assert item["params"]["hairline_auto"] == -90
    assert item["portrait_state"]["people"][0]["params"]["hairline_auto"] == 85
    ref = engine.render(doc, {})
    direct = engine.render(doc, p, portrait_state=state)
    replay = engine.render(doc, item["params"], portrait_state=item["portrait_state"])
    np.testing.assert_array_equal(replay, direct)
    first = engine.render(doc, p, portrait_state={"face":face})
    assert np.max(np.abs(ref[:, :320]-first[:, :320])) > .4
    assert np.max(np.abs(ref[:, 320:]-direct[:, 320:])) > .4
    np.testing.assert_array_equal(first[:, 320:], ref[:, 320:])
    np.testing.assert_array_equal(first[:, :320], direct[:, :320])
    assert len(calls) == 2
