"""The photographic check must detect a phase error and brightness-only edits."""
import json

import numpy as np
import pytest

from tests.hair_groom_locks import inspect, measure_lock


def test_shifted_fibres_cannot_pass_on_texture_strength_alone():
    y, x = np.mgrid[:144, :180].astype(np.float32)
    band = 15. + 18. * np.exp(-((y - 72.) / 22.) ** 2)
    texture = 4. * np.cos(2. * np.pi * (x + 2. * np.sin(y * .05)) / 5.)
    src = band + texture
    identity = measure_lock(src, src)
    for key in ("fibre", "fibre_corr", "edge", "edge_corr", "along", "along_corr", "bright_links"):
        assert identity[key] == pytest.approx(1.)
    shifted = measure_lock(src, band - texture)
    assert shifted["fibre"] == pytest.approx(1., abs=.002)
    assert shifted["fibre_corr"] < -.97
    cut = src.copy()
    cut[65:78] -= 12.
    assert measure_lock(src, cut)["bright_links"] < .8
    assert measure_lock(src, src + 5.)["dL"] == pytest.approx(5.)
    flat = np.zeros_like(src)
    missing = measure_lock(flat, flat)
    assert missing["fibre_corr"] is None and missing["bright_links"] is None


@pytest.mark.parametrize("edge, extra", [(1280, {}), (0, {"hair_lustre": 1}), (0, {"hair_part_fill": 1})])
def test_lock_comparison_requires_native_isolated_silk(tmp_path, edge, extra):
    looks = {"silk50": {"hair_silk": 50}, "silk": {"hair_silk": 100, **extra}}
    (tmp_path / "settings.json").write_text(json.dumps({"looks": looks, "edge": edge}))
    with pytest.raises(ValueError, match="edge 0"):
        list(inspect(tmp_path))


def test_line_recovery_scores_the_original_phase_and_neighbouring_fibres():
    from tests.hair_groom_recovery import _occlusion, _score

    y, x = np.indices((116, 157), np.float32)
    source = 42. + 4.3 * np.sin(.87 * x + .1 * y)
    changed, core, side = _occlusion(source, 32, .78, 1)
    assert core.sum() > 100 and side.sum() > 100 and not (core & side).any()
    reference = _score(source, source, core, side)
    assert reference["core_L"] == reference["side97_L"] == 0.
    assert reference["phase"] == pytest.approx(1.)
    assert _score(source, changed, core, side)["core_L"] > 9.
    # Restoring the centre at the cost of an adjacent shadow must be visible.
    dark = source.copy()
    dark[side] -= 6.
    error = _score(source, dark, core, side)
    assert error["core_L"] == 0.
    assert error["side97_L"] == pytest.approx(6.)


def test_recovery_includes_both_polarities_without_changing_input():
    from tests.hair_groom_recovery import assess

    y, x = np.indices((78, 94), np.float32)
    source = 47. + np.cos(.9 * x + .16 * y)
    original = source.copy()
    rows = list(assess(source, 1.))
    np.testing.assert_array_equal(source, original)
    assert len(rows) == 8
    assert {r["sign"] for r in rows} == {-1, 1}
    for raw, silk in zip(rows[::2], rows[1::2]):
        assert (raw["silk"], silk["silk"]) == (0, 100)
        assert raw["angle"] == silk["angle"] and raw["sign"] == silk["sign"]
        assert silk["core_L"] < raw["core_L"] * .45
