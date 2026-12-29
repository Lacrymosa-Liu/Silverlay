"""Ridge comparisons must not depend on where the site batches end."""

import numpy as np
import pytest

from qingying import stray_lines


@pytest.mark.parametrize("fine_sign", [None, 1., -1.])
def test_peak_batches_preserve_coordinates_polarity_and_order(monkeypatch, fine_sign):
    y, x = np.indices((315, 367), dtype=np.float32)
    dark = np.exp(-.5*((x - 6.3 - .38*y)/.79)**2)
    bright = np.exp(-.5*((y - 304.8 + .61*x)/.7)**2)
    gray = 132. + .013*x - 32.*dark + 40.*bright
    # Irregular gaps, a cropped side, and sites at the six-pixel inset.
    domain = ((x < 348) & ((x + 3*y) % 49 != 0))
    gray.flags.writeable = domain.flags.writeable = False
    assert np.count_nonzero(domain) > stray_lines._PEAK_BATCH
    monkeypatch.setattr(stray_lines, "_PEAK_BATCH", gray.size)
    expected = stray_lines._peaks(gray, domain, fine_sign)
    assert expected is not None and len(expected[0]) > 150
    for batch in (65_536, 1_021):
        monkeypatch.setattr(stray_lines, "_PEAK_BATCH", batch)
        actual = stray_lines._peaks(gray, domain, fine_sign)
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(before, after, strict=True)
