"""Hardware-neutral hand model, source-space matte and edit integration tests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from qingying import engine, hand_masks, local_masks, model_runtime

PHOTOS = Path(__file__).resolve().parents[2] / "samples" / "photos"


@pytest.fixture(scope="module")
def original():
    return engine.load_document(_portrait_fixture("external-hand-b.jpg"))


def _portrait_fixture(name):
    path = PHOTOS / name
    if not path.is_file():
        pytest.skip("Requires an external portrait fixture excluded from distribution")
    return path


def test_hand_asset_and_license_integrity():
    root = hand_masks.MODEL_PATH.parent
    spec = json.loads((root / "hand_landmarker_manifest.json").read_text(encoding="utf-8"))
    assert spec["license"] == "Apache-2.0"
    assert spec["sha256"] == hand_masks.MODEL_SHA256
    assert spec["size_bytes"] == hand_masks.MODEL_PATH.stat().st_size
    for name, digest in (("file", "sha256"), ("license_file", "license_sha256"),
                         ("model_card_file", "model_card_sha256")):
        if name == "model_card_file" and not (root / spec[name]).exists():
            # Only the upstream documentation link is distributed.
            assert spec["model_card_source"].startswith("https://huggingface.co/")
            assert spec[digest] == "43127ff8a92e22717f0d8c30dab3efef4641a29cbf50b15ae3de001be94ab76b"
            continue
        assert hashlib.sha256((root / spec[name]).read_bytes()).hexdigest() == spec[digest]


@pytest.mark.parametrize(("filename", "hand", "avoid"), [
    ("external-hand-a.jpg", (.55, .85), ((.5, .35), (.85, .50), (.15, .85))),
    ("external-hand-b.jpg", (.59, .73), ((.5, .49), (.25, .65), (.88, .73))),
])
def test_real_landmarks_matte_and_protected_pixels(filename, hand, avoid):
    doc = engine.load_document(_portrait_fixture(filename))
    preview = engine.prepare_preview(doc, 480)
    points = hand_masks.detect(preview)
    assert len(points) == 1
    assert points[0].shape == (21, 2)
    assert np.isfinite(points[0]).all()
    assert 0. <= points[0].min() < points[0].max() <= 1.
    matte = hand_masks.mask(preview)
    assert matte.shape == (preview.height, preview.width) and matte.dtype == np.float32
    assert 0. <= matte.min() < matte.max() <= 1.
    assert .012 < float(matte.mean()) < .16

    def sample(xy):
        x, y = np.rint(np.float32(xy) * [preview.width, preview.height]).astype(int)
        return float(matte[y, x])

    assert sample(hand) > .8
    for xy in avoid:
        assert sample(xy) < .02
    assert np.array_equal(hand_masks.detect(doc)[0], points[0])
    full = hand_masks.mask(doc)
    assert full.shape == doc.rgb.shape[:2]
    resized = cv2.resize(full, (preview.width, preview.height), interpolation=cv2.INTER_AREA)
    assert np.abs(matte-resized).mean() < .001


def test_cached_values_are_independent_and_close_releases_native_task(original, monkeypatch):
    hand_masks.close()
    calls = []
    start = hand_masks._proposals

    def traced(doc, image):
        calls.append(image.shape)
        return start(doc, image)

    monkeypatch.setattr(hand_masks, "_proposals", traced)
    doc = engine.prepare_preview(original, 420)
    with ThreadPoolExecutor(max_workers=3) as workers:
        hands = list(workers.map(hand_masks.detect, [doc, original, doc]))
    assert len(calls) == 1 and len(hands[0]) == 1
    hands[0][0][:] = 0.
    assert np.array_equal(hands[1][0], hands[2][0]) and np.any(hands[2][0])
    matte = hand_masks.mask(doc)
    matte[:] = 0.
    assert np.any(hand_masks.mask(doc)) and len(calls) == 1
    assert hand_masks.close in model_runtime._registered
    hand_masks.close()
    assert hand_masks._model is None and not hand_masks._points and not hand_masks._mattes


def test_model_errors_are_not_treated_as_an_empty_hand(original, tmp_path, monkeypatch):
    hand_masks.close()
    path = tmp_path / "broken.task"
    monkeypatch.setattr(hand_masks, "MODEL_PATH", path)
    with pytest.raises(RuntimeError, match="手部模型"):
        hand_masks.detect(original)
    path.write_bytes(b"wrong asset")
    with pytest.raises(RuntimeError, match="校验"):
        hand_masks.mask(original)


def test_real_no_hand_does_not_become_a_global_edit():
    source = engine.load_document(PHOTOS / "garden.jpg")
    doc = engine.prepare_preview(source, 384)
    assert hand_masks.detect(doc) == []
    assert not np.any(hand_masks.mask(doc))
    layers = [dict(local_masks.new_mask("hands"), inverse=True)]
    for op in local_masks.COMBINE:
        layers.append(dict(local_masks.new_mask("radial"), qualifier="hands", combine=op))
    for m in layers:
        m["adjust"]["exposure"] = 2.
        with pytest.raises(ValueError, match="手部"):
            local_masks.apply_layers(doc, doc.rgb, [m])
        m["enabled"] = False
        assert local_masks.apply_layers(doc, doc.rgb, [m]) is doc.rgb


def test_hand_layer_schema_brush_feather_and_visible_output(original):
    doc = engine.prepare_preview(original, 600)
    info = local_masks.schema()["items"]["properties"]
    assert all("hands" in info[k]["enum"] for k in ("kind", "qualifier"))
    m = local_masks.validate_masks([{"kind": "hands", "adjust": {"exposure": .65}}])[0]
    matte = local_masks.weight(doc, m)
    rgb = engine.linear_to_srgb(doc.rgb)
    unchanged = rgb.copy()
    edited = local_masks.apply_layers(doc, rgb, [m])
    assert np.array_equal(rgb, unchanged)
    assert np.array_equal(edited[matte == 0.], unchanged[matte == 0.])
    assert np.mean(edited[matte > .9]-unchanged[matte > .9]) > .02
    brush = {"mode": "erase", "points": [[.59, .73]], "radius": .05, "strength": 1.}
    erased = local_masks.weight(doc, dict(m, brushes=[brush]))
    assert np.sum(matte-erased) > 30
    assert not np.array_equal(matte, local_masks.weight(doc, dict(m, feather=90)))
    assert np.allclose(local_masks.weight(doc, dict(m, opacity=50)), matte*.5)
    assert np.array_equal(matte, hand_masks.mask(doc))
    transparent = replace(doc, alpha=np.zeros(matte.shape, np.float32))
    assert not np.any(hand_masks.mask(transparent))
    with pytest.raises(ValueError, match="手部"):
        local_masks.weight(transparent, dict(m, inverse=True))


@pytest.mark.parametrize("combine", ["intersect", "subtract", "union"])
def test_hands_as_a_qualifier_use_same_area_without_mutating_cache(original, combine):
    doc = engine.prepare_preview(original, 420)
    primary = local_masks.new_mask("radial")
    mask = local_masks.weight(doc, primary)
    area = hand_masks.mask(doc)
    combined = local_masks.validate_masks([dict(primary, qualifier="hands", combine=combine)])[0]
    expected = {"subtract": mask*(1.-area), "intersect": mask*area,
                "union": np.maximum(mask, area)}[combine]
    assert np.allclose(local_masks.weight(doc, combined), expected)
    assert np.array_equal(hand_masks.mask(doc), area)


def test_only_a_wide_visible_gap_can_veto_a_skin_bridge():
    lab = np.zeros((220, 220, 3), np.float32)
    lab[:, :, 0] = 40.
    p = np.zeros((21, 2), np.float32)
    for start, x in ((5, 40), (9, 65), (13, 140), (17, 165)):
        p[start:start+4, 0] = x
        p[start:start+4, 1] = [180, 130, 90, 57]
    # Separation alone must not punch holes through interlaced fingers.
    assert hand_masks._finger_gaps(lab, p, 110.) is None
    lab[:, 87:118, 0] = 66.
    gap = hand_masks._finger_gaps(lab, p, 110.)
    assert gap is not None and gap[90, 102] > .9
    assert gap[90, 65] < .01 and gap[90, 140] < .01
    p[13:17, 0] -= 46
    assert hand_masks._finger_gaps(lab, p, 110.) is None


def test_real_stdio_hands_masks_undo_and_empty_selection(tmp_path):
    _portrait_fixture("external-hand-b.jpg")
    import base64
    import io
    from PIL import Image
    from tests.test_mcp_server import StdioRPC

    server = StdioRPC()
    try:
        server.initialize()

        def render(name, revision, **options):
            result = server.call(name, dict(expected_revision=revision, max_edge=480, **options))
            image = next(block for block in result["content"] if block["type"] == "image")
            with Image.open(io.BytesIO(base64.b64decode(image["data"]))) as im:
                assert im.format == "PNG"
                return np.array(im)

        def update(revision, layer, error=False):
            args = dict(expected_revision=revision, patch=dict(masks=[layer]))
            return server.call("set_retouch_state", args, expect_error=error)

        source = PHOTOS / "external-hand-b.jpg"
        opened = server.structured("open_photo", {"path": str(source), "expected_revision": 0})
        rev = opened["revision"]
        area = render("render_mask", rev, kind="hands")
        before = render("render_preview", rev)
        assert area.ndim == 2 and np.any(area == 255)
        result = update(rev, {"kind": "hands", "adjust": {"exposure": .45}})
        rev = result["structuredContent"]["revision"]
        edited = render("render_preview", rev)
        assert np.array_equal(area, render("render_mask", rev, layer_index=0))
        assert np.any(edited[area > 200] != before[area > 200])
        assert np.array_equal(edited[:100], before[:100])
        path = tmp_path / "hands.qingying.json"
        server.structured("save_recipe", dict(path=str(path), expected_revision=rev))
        assert json.loads(path.read_text(encoding="utf-8"))["portrait_state"]["masks"][0]["kind"] == "hands"
        patch = {"kind": "radial", "qualifier": "hands", "combine": "subtract"}
        result = update(rev, patch)
        rev = result["structuredContent"]["revision"]
        combined = render("render_mask", rev, layer_index=0)
        assert np.max(combined[area == 255]) == 0 and combined.max() > 200
        rev = server.structured("undo", dict(expected_revision=rev))["revision"]
        assert np.array_equal(render("render_preview", rev), edited)
        absent = PHOTOS / "garden.jpg"
        rev = server.structured("open_photo", dict(path=str(absent), expected_revision=rev))["revision"]
        initial = server.structured("get_retouch_state")
        server.call("render_mask", dict(kind="hands", expected_revision=rev), expect_error=True)
        update(rev, {"kind": "hands", "inverse": True}, error=True)
        update(rev, patch, error=True)
        state = server.structured("get_retouch_state")
        assert state == initial and state["revision"] == rev
        assert not state["retouch_state"].get("masks")
    finally:
        server.close()
