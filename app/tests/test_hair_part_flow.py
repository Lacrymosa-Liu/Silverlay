"""Scalp exposure, illuminated hair and broken paths on an eye-aligned patch."""
import cv2
import numpy as np
import pytest

from qingying import hair_part as part


def _scene(kind):
    y, x = np.indices((part._H, part._W), dtype=np.float32)
    u = x - part._CX - .09 * (y - 128.)
    scalp = np.exp(-.5 * (u / 8.) ** 2)
    hair = (y >= 45) & (y < 212)
    sem = np.zeros((part._H, part._W, 4), np.uint8)
    sem[hair, 0] = 255
    sem[y >= 212, 1] = 255
    sem[y < 45, 3] = 255
    if kind == "ribbon":
        # Equally warm and bright, but the direction continues through the
        # entire strip. The fibres are oblique to the path on both sides.
        texture = 6. * np.cos(.52 * u + .34 * y)
    elif kind == "grain":
        texture = np.random.default_rng(37).normal(0., 4., y.shape)
    else:
        texture = 5. * np.cos(.31 * u + np.where(u < 0., .51, -.51) * y)
    if kind == "broken":
        scalp[(y > 111) & (y < 135)] = 0.
    rgb = np.float32([40., 34., 32.]) + texture[..., None] + scalp[..., None] * [80., 58., 56.]
    rgb[y >= 212] = [184., 134., 122.]
    rgb[y < 45] = 90.
    return np.uint8(rgb), sem


def test_warm_reflection_and_diffuse_grain_lack_separating_flows():
    assert part._fit(*_scene("split")).status == "ok"
    for kind in ("ribbon", "grain"):
        assert part._fit(*_scene(kind)).field is None


@pytest.mark.parametrize("kind, expected", [("split", True), ("broken", False)])
def test_check_includes_the_dark_rows_skipped_by_the_path(kind, expected):
    rgb, _ = _scene(kind)
    gray = part._blur(cv2.cvtColor(np.float32(rgb), cv2.COLOR_RGB2GRAY), 1.45)
    y = np.r_[58:110:2, 136:200:2]
    x = np.rint(part._CX + .09 * (y - 128.)).astype(int)
    assert part._separated(gray, x, y) == expected
