"""No photographic assets or network access required by the measurement tests."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from tools import check_flyaways, flyaway_measure as measure


def _target(sign):
    y, x = np.mgrid[:40, :100].astype(np.float32)
    before = .5+sign*.08*np.exp(-.5*((y-20.)/.97)**2)
    points = np.float32([[10, 20], [39, 20], [90, 20]])
    return np.repeat(before[..., None], 3, axis=-1), points


@pytest.mark.parametrize('sign,polarity', [(-1, 'dark'), (1, 'bright')])
def test_measured_center_recovery_requires_movement_toward_reference(sign, polarity):
    source, points = _target(sign)
    measurements = measure.describe(source, points, polarity)
    assert measurements['length'] == 80.
    assert measurements['contrast'] == pytest.approx(20.4, abs=.01)
    assert 2.1 < measurements['fwhm'] < 2.6
    reference = np.full_like(source, .5)
    assert measure.recovery(source, source, reference, points, polarity)['recovered'] == 0.
    reverse = 2.*source-reference
    assert measure.recovery(source, reverse, reference, points, polarity)['recovered'] == 0.
    assert measure.recovery(source, reference, reference, points, polarity)['recovered'] == 1.
    part = source.copy()
    part[:, :51] = reference[:, :51]
    score = measure.recovery(source, part, reference, points, polarity)
    assert score == dict(eligible=81, samples=81, recovered=.5062)
    assert measure.recovery(source, part, source, points, polarity)['recovered'] is None


def test_unresolved_marks_and_protected_paths_stay_in_denominators():
    path = dict(length=20., fwhm=None, contrast=8., polarity='dark', region='neck')
    rows = [dict(remove=dict(a=dict(**path, recovered=None), b=dict(**path, recovered=.51)),
                 protect=dict(c=dict(**path, changed=0), d=dict(**path, changed=2)))]
    groups = measure.by_group(rows)
    expected = dict(targets=2, hit=1, unresolved=1, controls=2, retained=1)
    for group in groups.values():
        assert list(group.values()) == [expected]


@pytest.mark.parametrize('file_name', ['fine.json', 'cloth.json', 'texture.json', 'structure.json', 'light.json'])
def test_fine_annotations_are_unique_in_scope_and_cannot_straddle_splits(file_name):
    data = Path(__file__).resolve().parents[2] / 'docs' / 'validation' / 'flyaways'
    ids, digests = {}, set()
    for file in ('sources.csv', 'fine_sources.csv', 'texture_sources.csv', 'light_sources.csv'):
        with (data/file).open(encoding='utf8') as f:
            for row in csv.DictReader(f):
                assert row['id'] not in ids and row['sha256'] not in digests
                assert row['author'] and row['license'] and row['split'] in ('dev', 'holdout')
                ids[row['id']] = row['split']
                digests.add(row['sha256'])
    labels = json.loads((data/file_name).read_text(encoding='utf8'))
    if file_name in ('texture.json', 'light.json'):
        with (data/(Path(file_name).stem+'_sources.csv')).open(encoding='utf8') as f:
            assert set(labels) == {r['id'] for r in csv.DictReader(f) if r['split'] == 'dev'}
    for key, sample in labels.items():
        assert key in ids
        boxes = {}
        for name, rect in sample.get('keep', []):
            x0, y0, x1, y1 = rect
            assert name not in boxes and 0 <= x0 < x1 and 0 <= y0 < y1
            boxes[name] = rect
        tags = set()
        for tag, sign, radius, path in sample.get('remove', [])+sample.get('protect', []):
            assert tag not in tags and sign in ('bright', 'dark') and radius > 0
            tags.add(tag)
            q = np.asarray(path)
            assert q.ndim == 2 and q.shape[1] == 2 and len(q) >= 2
            assert np.all(np.isfinite(q)) and q.min() >= 0
            assert np.all(np.linalg.norm(np.diff(q, axis=0), axis=1) > 0)
        assert tags == set(sample.get('regions', {}))


def test_separate_custom_selection_respects_the_split_and_old_benchmarks():
    get = check_flyaways._sources
    labels = {'07': {}, '101': {}, '151': {}, '152': {}, '202': {}, '204': {}}
    assert set(get('dev', labels, fine=True, custom=True)) == {'07', '101', '151', '202'}
    assert set(get('holdout', labels, fine=True, custom=True)) == {'152', '204'}
    assert len(get('dev', {}, fine=False, custom=False)) == 34
    assert len(get('dev', labels, fine=True, custom=False)) == 16
    assert '151' not in get('dev', labels, fine=True, custom=False)


@pytest.mark.parametrize('edit', [True, False])
def test_audit_covers_every_change_once_with_unmarked_rgb_margins(tmp_path, edit):
    before = np.random.default_rng(5).random((23, 29, 3), dtype=np.float32)
    after = before.copy()
    if edit:
        after[[0, 6, 7, 7, 22], [0, 6, 6, 7, 28]] = 1.
    changed = check_flyaways._changed(before, after)
    count = check_flyaways._audit(tmp_path, 'example', before, after, changed, tile=7, margin=2)
    folder = tmp_path/'example-audit'
    index = json.loads((folder/'tiles.json').read_text(encoding='utf8'))
    assert count == len(index) == (4 if edit else 0)
    assert sum(t['changed'] for t in index) == int(changed.sum())
    pixels = np.rint(np.stack((before, after))*255).astype(np.uint8)
    visited = np.zeros_like(changed, np.int32)
    for t in index:
        a, b, c, d = t['crop']
        x, y, u, v = t['core']
        visited[y:v, x:u] += 1
        assert a <= x < u <= c and b <= y < v <= d
        with Image.open(folder/t['file']) as pair:
            np.testing.assert_array_equal(pair, np.hstack(pixels[:, b:d, a:c]))
    assert np.all(visited[changed] == 1)
    with Image.open(folder/'frame.png') as frame:
        np.testing.assert_array_equal(frame, np.hstack(pixels))
