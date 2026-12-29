"""A large semantic face needs two independent observations, even near a frame edge."""
import numpy as np
import pytest

from qingying import portrait


REGION = (.57, .22, .37, .42)


def _mesh(dx=0., **extra):
    angle = np.linspace(0., 2*np.pi, 478, endpoint=False)
    points = np.column_stack((.77 + dx + .20*np.cos(angle), .44 + .17*np.sin(angle)))
    return dict(landmarks=points.tolist(), bbox=[.57 + dx, .27, .4, .34], **extra)


def _observe(faces, hints, observations):
    calls = []

    def locate(box):
        calls.append(box)
        return observations[len(calls)-1]

    def same_face(a, b):
        return abs(a["bbox"][0] - b["bbox"][0]) < .15

    portrait._recover_regions(faces, hints, 850, 1280, locate, same_face)
    return calls


def test_short_edge_limited_profile_needs_a_second_view():
    # At the ordinary scales the proposal and both checks would be the
    # same 850 px square. Keep the original observed mesh after validation.
    candidate, faces = _mesh(), []
    calls = _observe(faces, [REGION], [[candidate], [], [_mesh(.005)]])
    assert len(set(calls)) == len(calls) == 3
    assert all(0 <= x < r <= 850 and 0 <= y < b <= 1280 for x, y, r, b in calls)
    assert faces == [candidate] and faces[0] is candidate
    assert not _observe(faces, [REGION], [])


@pytest.mark.parametrize("checks", [[], [_mesh(.09)], [_mesh(_crop_edge=True)]])
def test_unconfirmed_profile_is_not_added(checks):
    faces = []
    calls = _observe(faces, [REGION], [[_mesh()], checks, checks])
    assert not faces and len(calls) == 3


def test_no_tight_profile_retries_in_an_existing_group():
    existing = _mesh(-.4)
    faces = [existing]
    calls = _observe(faces, [REGION], [[_mesh()]])
    assert len(calls) == 1 and faces == [existing]
