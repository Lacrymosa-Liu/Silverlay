"""Scale and support checks for secondary strands on a person."""

import cv2
import numpy as np
import pytest

from qingying import engine, hair_view, stray_detail, stray_lines, stray_skin


@pytest.mark.parametrize('sign', [-1., 1.])
def test_native_window_maps_pixel_centres_and_stops_at_a_veto(sign):
    y, x = np.indices((760, 970), np.float32)
    seed = (y > 179) & (y < 450)
    tip = (y > 283) & (y < 318)
    field = (seed*30.*np.exp(-.5*((x-302.)/1.2)**2)
             + tip*14.*np.exp(-.5*((x-319.25)/.66)**2))
    image = np.repeat((.55-sign*field[..., None]/255.), 3, axis=2)
    doc = engine.Document('', engine.srgb_to_linear(image))
    frame = hair_view.Frame(970, 760, (81, 67, 859, 706), 505, 415,
                            np.float32([300, 260]), np.float32([1., 0.]), 502.)
    gray = cv2.cvtColor(frame.photo(doc), cv2.COLOR_RGB2GRAY)*255.
    allowed = np.ones(gray.shape, np.uint8)
    paths = [stray_lines.profile(gray, q, s)
             for q, s in stray_lines.trace(gray, allowed, 100.) if s == sign]
    assert len(paths) == 1 and paths[0] is not None
    anchors = [(paths[0], 1)]
    found = list(stray_detail.companions(doc, frame, allowed, anchors, gray))
    assert found
    kind, line, pixel, distance = found[0]
    assert kind == 1 and line.sign == sign
    assert abs(pixel-.65) < .002 and 16. < distance < 18.
    center = (line.points.mean(0)+.5)*[778/505, 639/415]+[80.5, 66.5]
    np.testing.assert_allclose(center, [319.25, 300.5], atol=.6)
    allowed[:, 148:150] = 0
    assert not list(stray_detail.companions(doc, frame, allowed, anchors, gray))


def test_deduplicate_overlapping_scales_but_keep_an_intersection():
    t = np.arange(60, dtype=np.float32)
    q = np.column_stack((t+8, t+9))
    crossing = np.column_stack((t+8, 68-t))

    def path(points):
        return stray_skin._Path(points, np.ones(len(points)), 2., 1., 2)

    first, other = path(q), path(crossing)
    values = [path(q[4:-5]+.3), first, other]
    assert list(stray_detail.distinct(values, (80, 80))) == [first, other]
