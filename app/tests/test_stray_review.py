"""Review suggestions must survive confirmation and real brush rendering."""
import numpy as np
import pytest

from qingying import hair, hair_candidates, stray_lines


def _source(kind, sign):
    y, x = np.mgrid[:250, :388].astype(np.float32)
    base = .64+.015*x/380.+.025*np.sin(y/42.)
    grain = np.random.default_rng(61).normal(0., .004, base.shape).astype(np.float32)
    off = y-122.-26.*np.sin(x/85.)
    span = (x > 42) & (x < 330)
    opacity = np.exp(-.5*(off/.72)**2)
    if kind == 'crease':
        opacity = np.exp(-.5*(off/3.2)**2)+.36*np.tanh(off/5.)
    if kind == 'halo':
        opacity -= .27*np.exp(-.5*((abs(off)-2.3)/.53)**2)
    if kind == 'fringe':
        opacity = sum(np.exp(-.5*((off+shift)/.91)**2) for shift in range(-64, 65, 8))
    if kind == 'edge':
        opacity += .77*np.tanh(off/2.)
    clean = np.repeat((base+grain)[..., None], 3, axis=2)
    if kind == 'chroma':
        clean += np.tanh(off/2.)[..., None]*np.float32([.12, -.08, .097])
    amplitude = .039 if kind == 'faint' else .18
    src = clean-(sign*opacity*span*amplitude)[..., None]
    if kind == 'pair':
        other = y-43.-.42*x
        src -= .15*(np.exp(-.5*(other/1.15)**2)*span)[..., None]
    return clean, src


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind', ['faint', 'halo', 'pair'])
def test_positive_review_and_confirmation(kind, sign):
    clean, src = _source(kind, sign)
    original = src.copy()
    proposals = hair_candidates.propose_strokes(src, (0, 0, 388, 250), polarity='both')
    expected = ['dark' if sign > 0 else 'bright']
    if kind == 'pair':
        expected.append('dark')
    assert sorted(item['polarity'] for item in proposals) == sorted(expected)
    strokes = [p['stroke'] for p in proposals]
    out = hair.apply_hair_cleanup(src, {'hair_cleanup': strokes})
    affected = abs(src-clean).max(2) > 3./255.
    assert abs(out[affected]-clean[affected]).mean() < .2*abs(src[affected]-clean[affected]).mean()
    np.testing.assert_array_equal(src, original)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind', ['fringe', 'edge', 'crease', 'chroma'])
def test_preserve_folds_material_boundaries_and_parallel_highlights(kind, sign):
    _, src = _source(kind, sign)
    assert not hair_candidates.propose_strokes(src, (0, 0, 388, 250), polarity='both')


def test_wide_color_strip_uses_full_coordinate_range_and_replicates_border():
    img = np.zeros((20, 35000, 3), np.float32)
    img[:, -4:] = np.float32([.51, .29, .68])
    center = np.float32([[34995.5, 5.], [34998., 8.5]])
    normal = np.float32([[1., 0.], [1., 0.]])
    samples = stray_lines.sample(img, center, normal, [-2, 0, 5])
    np.testing.assert_allclose(samples[0, 1], img[0, -1]*.5, atol=1.e-6)
    np.testing.assert_array_equal(samples[0, 0], np.zeros(3))
    np.testing.assert_array_equal(samples[1, 2], img[0, -1])
