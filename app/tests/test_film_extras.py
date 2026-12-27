import numpy as np
import pytest

from qingying import film_extras as fx


def test_print_balance_directions_and_monotone_extremes():
    rgb = np.full((3, 3, 3), .45, np.float32)
    assert fx.print_balance(rgb, 0, 0, 0) is rgb
    warm = fx.print_balance(rgb, 50, 0, 0)[0, 0]
    magenta = fx.print_balance(rgb, 0, 50, 0)[0, 0]
    assert warm[0] > warm[1] > warm[2]
    assert magenta[0] > magenta[1] and magenta[2] > magenta[1]
    ramp = np.broadcast_to(np.linspace(0, 1, 512, dtype=np.float32)[:, None], (512, 3))
    extreme = fx.print_balance(ramp, 100, 100, 100)
    assert np.diff(extreme, axis=0).min() >= -1e-6


@pytest.mark.parametrize("shape", [(300, 600), (600, 300), (1, 1), (6, 3), (7, 25)])
@pytest.mark.parametrize("style", fx.BORDERS)
def test_finishing_is_non_destructive_and_composable(shape, style):
    original = np.random.default_rng(8).random((*shape, 3), dtype=np.float32)
    src = original.copy()
    src.flags.writeable = False
    settings = dict(film_border=style, film_leak=35, film_leak_seed=23, film_date=True)
    date = "'26 12 27"
    got = fx.finish(src, settings, date)
    offset = min(shape) * {"135": .13, "none": 0., "black": .045, "white": .045}[style]
    expected = fx.date_stamp(fx.border(fx.light_leak(src, 35, 23), style), date, offset)
    np.testing.assert_array_equal(src, original)
    np.testing.assert_array_equal(got, expected)
    assert np.isfinite(got).all() and got.min() >= 0 and got.max() <= 1.
    assert fx.finish(src, {}) is src
    assert fx.finish(src, {"film_date": True}, "") is src


def test_frame_properties():
    src = np.full((200, 350, 3), .5, np.float32)
    assert fx.border(src, "none") is src
    assert fx.date_stamp(src, "") is src
    assert fx.light_leak(src, 0) is src
    with pytest.raises(ValueError, match="边框"):
        fx.border(src, "unknown")
    for style in ("black", "white", "135"):
        framed = fx.border(src, style)
        np.testing.assert_array_equal(framed[45:-45, 50:-50], src[45:-45, 50:-50])
        assert np.max(np.abs(framed[:20] - src[:20])) > .3
    a = fx.light_leak(src, 80, 43)
    b = fx.light_leak(src, 80, 44)
    assert np.mean(np.abs(a - b)) > .01
    np.testing.assert_array_equal(a, fx.light_leak(src, 80, 43))
