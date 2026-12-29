"""Primary portrait detection must survive load without trusting a cut mesh."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from qingying import portrait


def _timed_out(monkeypatch, responses):
    clock = Mock(side_effect=iter(range(0, 500, 5)))
    monkeypatch.setattr(portrait, "time", SimpleNamespace(monotonic=clock))
    empty = SimpleNamespace(face_landmarks=[])
    detector = SimpleNamespace(detect=Mock(side_effect=[r or empty for r in responses]))
    monkeypatch.setattr(portrait, "_get_detector", lambda: detector)
    faces = portrait.detect_faces(np.zeros((1000, 1000, 3), np.float32))
    assert detector.detect.call_count == len(responses)
    return faces


def _mesh(bounds):
    x, y, width, height = bounds
    # Bounds touch the centre crop's left edge but are well inside the
    # full image. The local detector sees the same face uncut.
    angles = np.linspace(0., 2*np.pi, 478, endpoint=False)
    points = [SimpleNamespace(x=(300+50*np.cos(a)-x)/width,
                              y=(450+50*np.sin(a)-y)/height) for a in angles]
    return SimpleNamespace(face_landmarks=[points])


@pytest.mark.parametrize("confirmed", [True, False])
def test_clipped_tile_requires_local_confirmation_despite_clock(monkeypatch, confirmed):
    center = _mesh((250,250,500,500))
    checks = [_mesh((192,334,216,216))] if confirmed else [None]*3
    faces = _timed_out(monkeypatch,[None,center,None,None,None,None]+checks)
    if confirmed:
        assert len(faces) == 1 and faces[0]["face_count"] == 1
        np.testing.assert_allclose(faces[0]["bbox"], [.25,.4,.1,.1], atol=.0001)
        assert "_crop_edge" not in faces[0]
    else:
        assert not faces


def test_timeout_still_limits_the_optional_group_scan(monkeypatch):
    assert not _timed_out(monkeypatch, [None]*6)
