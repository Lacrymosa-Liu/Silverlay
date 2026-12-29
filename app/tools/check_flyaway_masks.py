"""Offline stroke-proposal audit against independently corrected hair masks.

See docs/validation/flyaways/README.md for data provenance. Only the two
PNG series in the local archive are read. No extraction or model download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from qingying import hair, hair_candidates


CONTENT = '2529149669f7d52b4afa4897f02b4edce68111c01861c177501aff257e6059cd'


def _index(archive):
    index = {}
    for entry in archive.infolist():
        p = PurePosixPath(entry.filename)
        if p.suffix != '.png' or p.parent.name not in ('dermoscopic_image', 'hair_mask'):
            continue
        key = p.parent.name+'/'+p.name
        if key in index or entry.file_size > 2_000_000:
            raise ValueError(f'Unexpected archive entry {key}')
        index[key] = entry
    digest = hashlib.sha256()
    for key in sorted(index):
        digest.update((key+'\n').encode())
        digest.update(hashlib.sha256(archive.read(index[key])).digest())
    if digest.hexdigest() != CONTENT:
        raise ValueError('Unexpected source data. Use the unmodified v2 PNG pairs.')
    return index


def _measure(rgb, truth, crops=None):
    h, w = truth.shape
    candidates = hair_candidates.propose_strokes(rgb, (0, 0, w, h), polarity='both')
    core = np.zeros_like(truth)
    ink = np.zeros_like(truth)
    matched = 0
    for item in candidates:
        stroke = item['stroke']
        points = np.asarray(stroke['points'], np.float32)
        line = np.rint(points*[w-1, h-1]).astype(np.int32)
        center = np.zeros_like(truth, np.uint8)
        cv2.polylines(center, [line], False, 1, 1)
        core |= center > 0
        matched += int(truth[center > 0].mean() >= .75)
        (a, b, c, d), coverage, _ = hair._stroke_coverage(truth.shape, points, stroke['radius'])
        ink[b:d, a:c] |= coverage >= .5

    if crops is not None:
        overlay = np.rint(255*rgb).astype(np.uint8)
        overlay[truth] = overlay[truth]//2+[0, 36, 91]
        overlay[core] = [245, 65, 23]
        overlay[core & truth] = [57, 250, 135]
        crops.write_bytes(cv2.imencode('.png', overlay[..., ::-1])[1].tobytes())
    return dict(curves=len(candidates), matched=matched, annotated=int(truth.sum()),
                centers=int(core.sum()), on_hair=int((core & truth).sum()),
                footprint=int(ink.sum()), covered=int((ink & truth).sum()))


def _summary(rows):
    keys = ('curves', 'matched', 'annotated', 'centers', 'on_hair', 'footprint', 'covered')
    counts = {key: sum(row[key] for row in rows) for key in keys}

    def ratio(n, d):
        return round(n/d, 5) if d else None

    return dict(photos=len(rows), with_proposal=sum(row['curves'] > 0 for row in rows),
                **counts,
                center_precision=ratio(counts['on_hair'], counts['centers']),
                footprint_precision=ratio(counts['covered'], counts['footprint']),
                coverage=ratio(counts['covered'], counts['annotated']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'holdout'], default='dev')
    parser.add_argument('--crops', action='store_true', help='Save local verification overlays')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    rows = []
    print('Proposals', Path(hair_candidates.__file__).resolve(), flush=True)
    with ZipFile(args.archive) as archive:
        index = _index(archive)

        def decode(path, mode):
            content = archive.read(index[path])
            return cv2.imdecode(np.frombuffer(content, np.uint8), mode)

        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out/'scores.jsonl').open('w', encoding='utf8') as log:
            for key in sorted(index):
                if not key.startswith('hair_mask/'):
                    continue
                name = PurePosixPath(key).name
                dev = hashlib.sha256(name.encode()).digest()[0] < 52
                if dev != (args.split == 'dev'):
                    continue
                rgb = decode('dermoscopic_image/'+name, cv2.IMREAD_COLOR)[..., ::-1]
                truth = decode(key, cv2.IMREAD_GRAYSCALE) > 127
                crop = args.out/name if args.crops else None
                row = dict(name=name, **_measure(rgb.astype(np.float32)/255., truth, crop))
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
    summary = _summary(rows)
    print(summary)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
