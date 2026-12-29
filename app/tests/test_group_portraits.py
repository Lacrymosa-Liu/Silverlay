"""A confirmed group gets a bounded, load-independent search for more faces."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from qingying import portrait


def _image(box, *circles):
    x, y, edge = box
    angles = np.linspace(0., 2*np.pi, 478, endpoint=False)
    meshes = [[SimpleNamespace(x=(cx+r*np.cos(a)-x)/edge, y=(cy+r*np.sin(a)-y)/edge)
               for a in angles] for cx, cy, r in circles]
    return SimpleNamespace(face_landmarks=meshes)


def _find(monkeypatch, step):
    empty = SimpleNamespace(face_landmarks=[])
    # Two clear sitters in the initial frame, then a smaller third subject
    # in the centre tile, the recentered view and its independent check.
    seed = _image((0, 0, 1000), (180, 500, 110), (820, 500, 110))
    extra = (500, 440, 40)
    views = [_image(box, extra) for box in [(340, 340, 320), (384, 324, 232), (423, 363, 154)]]
    clock = Mock(side_effect=[step * k for k in range(200)])
    detector = Mock(side_effect=[seed, *views] + [empty]*24)
    monkeypatch.setattr(portrait, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(portrait, "_get_detector", lambda: SimpleNamespace(detect=detector))
    found = portrait.detect_faces(np.zeros((1000, 1000, 3), np.float32))
    assert detector.call_count == 28
    return found


def test_loaded_and_idle_clocks_recover_the_same_confirmed_sitter(monkeypatch):
    found = _find(monkeypatch, 5.)
    assert found == _find(monkeypatch, 0.)
    assert len(found) == 3 and all(f["face_count"] == 3 for f in found)
    np.testing.assert_allclose(found[2]["bbox"], [.46, .4, .08, .08], atol=.0001)


def test_rejected_candidates_use_up_the_group_budget():
    calls = []
    seed = [{"bbox": [.10, .2, .16, .2]}, {"bbox": [.7, .2, .18, .20]}]
    candidate = {"bbox": [.46, .4, .08, .08], "landmarks": [[.5, .45]]*478}

    def clutter(box):
        calls.append(box)
        # Each recentering fails, even though the tile produced many hits.
        return [candidate]*60 if box[2]-box[0] == 320 else []

    portrait._recover_group(seed, 1000, 1000, clutter, lambda *_: False, None)
    assert len(seed) == 2 and len(calls) == 34


def _full_frame(monkeypatch, meshes):
    detector = Mock(return_value=meshes)
    monkeypatch.setattr(portrait, "_get_detector", lambda: SimpleNamespace(detect=detector))
    faces = portrait.detect_faces(np.zeros((500, 500, 3), np.float32))
    assert detector.call_count == 1
    return faces


def test_rejects_neighbours_iris_before_clipping_to_photo(monkeypatch):
    meshes = _image((0, 0, 500), (108, 240, 90), (370, 240, 90))
    meshes.face_landmarks[0][473].x = -.3
    # Clipping to x = 0 would hide this outlier just beyond the own-face box.
    faces = _full_frame(monkeypatch, meshes)
    assert len(faces) == 1
    np.testing.assert_allclose(faces[0]["bbox"], [.56, .30, .36, .36], atol=.0001)


def test_coincident_features_keep_first_mesh_but_overlapping_sitters_survive(monkeypatch):
    a = (180, 200, 90)
    b = (241, 200, 90)
    # The first and last boxes overlap by over a third. Their facial
    # anchors are distinct, unlike the near-duplicate middle detection.
    meshes = _image((0, 0, 500), a, (182, 200, 90), b)
    found = _full_frame(monkeypatch, meshes)
    assert len(found) == 2
    assert found == _full_frame(monkeypatch, _image((0, 0, 500), a, b))


def test_tile_seam_is_only_a_hint_after_both_uncut_checks():
    def candidate(cx, clipped=False):
        return {"bbox": [cx-.075, .04, .15, .17], "_crop_edge": clipped,
                "landmarks": [[cx, .12]] * 478}

    def same(a, b):
        return abs(a["bbox"][0]-b["bbox"][0]) < .04

    for succeeds in (False, True):
        seed = [candidate(.6), candidate(.83)]
        # The left edge of this tile cuts through the candidate.
        hint = candidate(.243, True)
        full = candidate(.246)

        def locate(box):
            size = box[2]-box[0]
            if size == 320:
                return [hint] if box == (170, 0, 490, 320) else []
            if size == 493:
                return [full]
            return [candidate(.248, not succeeds)]

        portrait._recover_group(seed, 1000, 1000, locate, same, None)
        assert len(seed) == (3 if succeeds else 2)
        assert hint not in seed
        if succeeds:
            assert seed[-1] is full
