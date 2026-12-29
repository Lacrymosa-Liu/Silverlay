"""Reuse the same repair when only the strength of silk has changed."""
from types import SimpleNamespace
import weakref

import cv2
import numpy as np
import pytest

from qingying import hair_colour as hair, hair_view


@pytest.fixture
def portrait(monkeypatch):
    h, w = 96, 131
    y, x = np.indices((h, w), np.float32)
    light = .22 + .04 * np.cos(.56 * (x + 5. * np.cos(.056 * y)))
    gap = .2 * np.exp(-.5 * np.square(y - 40. - .16 * x))
    rgb = np.dstack((light + gap, light * .81 + gap, light * .62 + .84 * gap))
    matte = np.full((h, w), 255, np.uint8)
    matte[:, :13] = 0
    matte[50:, 28:37] = 113
    frame = hair_view.Frame(w, h, (0, 0, w, h), w, h, None, None, 485.)
    support = SimpleNamespace(frame=frame, rect=(0, 0, w, h), ends=None,
                              matte=matte, progress=np.zeros_like(matte))
    monkeypatch.setattr(hair, "_support", lambda *args: support)
    hair._clear_silk()
    yield rgb, support
    hair._clear_silk()


def test_strength_changes_share_the_search_and_keep_the_same_render(portrait, monkeypatch):
    rgb, support = portrait
    values = [
        {"hair_silk": 50.},
        {"hair_silk": 100.},
        {"hair_silk": 65.5},
        {"hair_silk": 71.4, "hair_lustre": 30., "hair_strand": 80.},
        {"hair_silk": 56., "hair_lustre": 94., "hair_strand": 12.},
        {"hair_silk": 75.},
    ]
    mask = np.float32(support.matte) / 255.
    direct = [hair._tile(rgb, mask, None, support, v, 1.) for v in values]
    assert np.max(abs(direct[0] - direct[1])) > .03
    assert not hair._silk_plans

    original = hair._bundle_field
    calls = []

    def count(*args):
        calls.append(1)
        return original(*args)

    strand_calls = []
    search = hair._cross_flow

    def strands(*args):
        strand_calls.append(1)
        return search(*args)

    monkeypatch.setattr(hair, "_bundle_field", count)
    monkeypatch.setattr(hair, "_cross_flow", strands)
    doc = SimpleNamespace(alpha=None)
    for v, expected in zip(values, direct):
        actual = hair.finish(doc, rgb.copy(), {}, v)
        np.testing.assert_allclose(actual, expected, atol=2.e-6)
        np.testing.assert_array_equal(actual[mask == 0], rgb[mask == 0])
    assert len(calls) == len(strand_calls) == 1
    plan, = hair._silk_plans.values()
    assert all(a.shape[0] == (mask > 0).sum() and not a.flags.writeable for a in plan)


def test_changing_a_donor_mask_exclusion_or_scale_invalidates_the_search(portrait):
    rgb, support = portrait
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    mask = np.float32(support.matte) / 255.
    settings = {"hair_silk": 100.}

    def run(scale=1., exclude=None):
        out = image.copy()
        hair._flow(out, mask, scale, settings, exclude, reuse=True)
        expected = image.copy()
        hair._flow(expected, mask, scale, settings, exclude)
        np.testing.assert_allclose(out, expected, atol=1.e-5)
        return out

    initial = run()
    image[35:62, 55:76, 2] -= 17.
    colour = run()
    assert np.max(abs((initial - colour)[..., 2])) > 5.
    mask[42:56, 22:39] *= .86
    run()
    excluded = np.zeros_like(mask, bool)
    excluded[38:59, 64:90] = True
    final = run(exclude=excluded)
    np.testing.assert_array_equal(final[excluded], image[excluded])
    run(1.1, excluded)
    assert len(hair._silk_plans) == 5


def test_only_bounded_previews_retain_silk_and_release_their_input(portrait, monkeypatch):
    rgb, support = portrait
    doc = SimpleNamespace(alpha=None)
    silk = {"hair_silk": 50.}
    hair.finish(doc, rgb, {}, {"hair_silk": 0.})
    hair.finish(doc, rgb, {}, {"hair_strand": 50.})
    hair.finish(doc, rgb, {}, {"hair_lustre": 75.})
    wide = np.pad(rgb, ((0, 0), (0, 1801 - rgb.shape[1]), (0, 0)))
    h, w = wide.shape[:2]
    frame = support.frame
    support.frame = hair_view.Frame(w, h, (0, 0, w, h), w, h, None, None, 485.)
    hair.finish(doc, wide, {}, silk)
    support.frame = frame
    assert not hair._silk_plans

    monkeypatch.setattr(hair, "_SILK_BYTES", 5 * 4 * rgb.shape[0] * rgb.shape[1])
    src = rgb.copy()
    ref = weakref.ref(src)
    hair.finish(doc, src, {}, silk)
    del src
    assert ref() is None
    first, = hair._silk_plans
    hair.finish(doc, rgb * .8, {}, silk)
    assert len(hair._silk_plans) == 1 and first not in hair._silk_plans
    hair._clear_silk()
    assert not hair._silk_plans


def test_inflight_render_cannot_repopulate_a_cleared_plan(portrait, monkeypatch):
    rgb, _ = portrait
    field = hair._bundle_field

    def clear_during_search(*args):
        hair._clear_silk()
        return field(*args)

    monkeypatch.setattr(hair, "_bundle_field", clear_during_search)
    out = hair.finish(SimpleNamespace(alpha=None), rgb, {}, {"hair_silk": 100.})
    assert np.max(abs(out - rgb)) > .03
    assert not hair._silk_plans
