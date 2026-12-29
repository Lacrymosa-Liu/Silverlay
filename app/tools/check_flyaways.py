"""Offline photo checks for flyaway repair. Inputs and all crops stay local."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageOps

APP = Path(__file__).resolve().parents[1]
DATA = APP.parent / 'docs' / 'validation' / 'flyaways'
# Explicit PYTHONPATH lets one checker evaluate an unmodified baseline worktree.
sys.path.append(str(APP))

from qingying import batch, engine, hair, hair_candidates, hair_masks, model_runtime, stray_auto, stray_skin
from tools import flyaway_measure


@contextmanager
def _input(path):
    """Some Commons JPEGs are multi-picture objects, unsupported by Silverlay."""
    with Image.open(path) as source:
        if source.format != 'MPO':
            yield path
            return
        with tempfile.TemporaryDirectory() as tmp:
            selected = Path(tmp) / 'primary.png'
            upright = ImageOps.exif_transpose(source).convert('RGB')
            upright.save(selected, icc_profile=source.info.get('icc_profile'))
            with Image.open(selected) as decoded:
                np.testing.assert_array_equal(np.asarray(decoded), np.asarray(upright))
            del upright
            yield selected


def _crop(pts, width, height):
    low = np.maximum(0, np.floor(pts.min(axis=0) - 30)).astype(int)
    high = np.minimum([width, height], np.ceil(pts.max(axis=0) + 31)).astype(int)
    return np.s_[low[1]:high[1], low[0]:high[0]]


def _agreement(original, edited, reference, selected):
    # Score only what the marked stroke visibly corrected. Extra edits elsewhere
    # are audited independently, so selecting a very broad area cannot help.
    delta = abs(reference - original)
    active = selected & (delta.max(axis=2) > 2 / 255)
    if not active.any():
        return None
    error = abs(edited[active] - reference[active]).sum()
    return round(float(1 - error / delta[active].sum()), 4)


def _selected(shape, crop, stroke):
    """Keep other marked strands in the same crop out of this strand's score."""
    bounds, coverage, _ = hair._stroke_coverage(
        shape, np.array(stroke['points'], np.float32), stroke['radius'])
    x0, y0, x1, y1 = bounds
    y, x = crop
    out = np.zeros((y.stop - y.start, x.stop - x.start), bool)
    left, right = max(x.start, x0), min(x.stop, x1)
    top, bottom = max(y.start, y0), min(y.stop, y1)
    out[top-y.start:bottom-y.start, left-x.start:right-x.start] = (
        coverage[top-y0:bottom-y0, left-x0:right-x0] > 0)
    return out


def _changed(before, after):
    # Do not allocate another 3-channel float image on a camera-sized source.
    result = np.empty(before.shape[:2], bool)
    for start in range(0, len(before), 384):
        s = slice(start, start + 384)
        result[s] = abs(after[s] - before[s]).max(axis=2) > 2 / 255
    return result


def _audit(out, key, before, after, changed, *, tile=192, margin=24):
    """Save unmarked comparisons for the full frame and every changed region."""
    folder = out / f'{key}-audit'
    folder.mkdir()
    h, w = changed.shape
    ratio = min(1., 1800. / max(h, w))
    size = max(1, round(w*ratio)), max(1, round(h*ratio))
    def pair(a, b):
        return np.rint(np.clip(np.concatenate((a, b), axis=1), 0., 1.)*255).astype(np.uint8)

    _save(folder/'frame.png', pair(*(cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                                      for image in (before, after))))
    # The cores partition the image, including partial tiles at its edges. The
    # margin provides context only. Never duplicate edits in the pixel counts.
    index = []
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            bottom, right = min(h, top+tile), min(w, left+tile)
            n = int(np.count_nonzero(changed[top:bottom, left:right]))
            if not n:
                continue
            a, b = max(0, left-margin), max(0, top-margin)
            c, d = min(w, right+margin), min(h, bottom+margin)
            filename = f'{left}-{top}.png'
            _save(folder/filename, pair(before[b:d, a:c], after[b:d, a:c]))
            index.append(dict(file=filename, changed=n, core=[left, top, right, bottom],
                              crop=[a, b, c, d]))
    (folder/'tiles.json').write_text(json.dumps(index, indent=2)+'\n', encoding='utf8')
    return len(index)


def _review_box(points, width, height):
    # A user frames a neighbourhood, not a path. Use a fixed margin relative
    # to the frame, including nearby competing detail. No candidate is applied.
    margin = int(np.clip(round(max(width, height)*.058), 70, 230))
    a, b = np.maximum(0, np.floor(points.min(0)-margin)).astype(int)
    c, d = np.minimum([width, height], np.ceil(points.max(0)+margin+1)).astype(int)
    return a, b, c, d


def _review_coverage(rgb, points, polarity, alpha, protected):
    h, w = rgb.shape[:2]
    a, b, c, d = _review_box(points, w, h)
    if (c-a)*(d-b) > 1_000_000:
        return None
    candidates = hair_candidates.propose_strokes(
        rgb, (a, b, c, d), alpha, protected, polarity='both')
    covered = np.zeros((d-b, c-a), np.uint8)
    marked = np.zeros_like(covered)
    cv2.polylines(marked, [np.rint(points-[a, b]).astype(np.int32)], False, 1)
    for item in candidates:
        if item['polarity'] == polarity:
            xy = np.asarray(item['stroke']['points'])*[w-1, h-1]
            cv2.polylines(covered, [np.rint(xy-[a, b]).astype(np.int32)], False, 1)
    # Fixed two-pixel centreline tolerance, independent of proposed brush size.
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return round(float(cv2.dilate(covered, disk)[marked > 0].mean()), 4)


def _score(key, photo, marks, args):
    source = engine.load_document(photo)
    doc = engine.prepare_preview(source, args.edge) if args.edge else source
    faces = batch._detect(source)
    result = dict(id=key, faces=len(faces), size=[doc.width, doc.height])
    if not faces:
        result['unanalysed_targets'] = len(marks.get('remove', []))
        return result
    selected, others = faces[0], faces[1:]
    state = dict(face=selected, people=[dict(face=f, params={}, strokes=[]) for f in others])
    for name, module in (('person', stray_skin), ('background', stray_auto)):
        result[name] = module.inspect(doc, selected, others)['status']

    before = engine.render(doc, {})
    params = dict(hair_stray_face=args.strength, hair_stray_background=args.strength)
    after = engine.render(doc, params, portrait_state=state)
    changed = _changed(before, after)
    result['changed'] = int(changed.sum())
    if args.audit:
        result['audit_tiles'] = _audit(args.out, key, before, after, changed)
    protected, status = hair_masks.face_protect_mask(changed.shape, faces)
    result['features'] = int(changed[protected > 0].sum()) if status == 'ok' else None
    scale = np.asarray([doc.width / source.width, doc.height / source.height])
    result['keep'] = {}
    result['proposals_on_keep'] = {}
    if args.fine:
        result['protect'] = {}
        for name, polarity, radius, points in marks.get('protect', []):
            norm = np.asarray(points) / [source.width-1, source.height-1]
            pts = norm * [doc.width-1, doc.height-1]
            crop = _crop(pts, doc.width, doc.height)
            stroke = dict(points=norm, radius=radius/source.width)
            target = _selected(changed.shape, crop, stroke)
            local = pts - [crop[1].start, crop[0].start]
            info = flyaway_measure.describe(before[crop], local, polarity)
            result['protect'][name] = dict(
                polarity=polarity, region=marks['regions'][name], **info,
                changed=int((changed[crop] & target).sum()), pixels=int(target.sum()))
    for name, rect in marks.get('keep', []):
        x0, y0, x1, y1 = np.rint(rect * np.tile(scale, 2)).astype(int)
        if not (0 <= x0 < x1 <= doc.width and 0 <= y0 < y1 <= doc.height):
            raise ValueError(f'{key} {name} outside frame')
        result['keep'][name] = int(changed[y0:y1, x0:x1].sum())
        if (x1-x0)*(y1-y0) <= 1_000_000:
            items = hair_candidates.propose_strokes(
                before, (x0, y0, x1, y1), doc.alpha, protected, polarity='both')
            result['proposals_on_keep'][name] = len(items)
    if args.crops:
        # A locator, never an aesthetic comparison. The PNG crops below are
        # unannotated and include only the renderer's actual output pixels.
        magnification = min(1., 2200. / max(changed.shape))
        scaled = cv2.resize(before, None, fx=magnification, fy=magnification, interpolation=cv2.INTER_AREA)
        locator = np.rint(scaled * 255).astype(np.uint8)
        edits = cv2.resize(changed.astype(np.float32), locator.shape[1::-1], interpolation=cv2.INTER_AREA)
        locator[cv2.dilate(edits, np.ones((5, 5), np.uint8)) > 0] = [255, 0, 90]
        _save(args.out / f'{key}-map.png', locator)
        del locator, edits, scaled
    lines = marks.get('remove', [])
    if not lines:
        return result

    strokes = []
    for _, _, radius, points in lines:
        pts = np.asarray(points) / [source.width - 1, source.height - 1]
        strokes.append(dict(points=pts.tolist(), radius=radius/source.width, strength=1.))
    marked = engine.render(doc, {'hair_cleanup_amount': 100},
                           portrait_state={**state, 'hair_cleanup': strokes})
    result['remove'] = {}
    for (name, polarity, _, _), stroke in zip(lines, strokes):
        pts = np.array(stroke['points']) * [doc.width-1, doc.height-1]
        crop = _crop(pts, doc.width, doc.height)
        a, b, ref = before[crop], after[crop], marked[crop]
        selected = _selected(changed.shape, crop, stroke)
        stem = f'{key}-{name}'
        images = [a]
        score = dict(polarity=polarity)
        if args.review and status == 'ok':
            score['proposal_coverage'] = _review_coverage(before, pts, polarity, doc.alpha, protected)
        if args.baseline:
            with np.load(args.baseline / f'{stem}.npz') as previous:
                np.testing.assert_array_equal(a, previous['original'])
                images.append(previous['automatic'])
                # Hold the reference fixed when testing different renderers.
                ref = previous['manual']
                score['previous'] = _agreement(a, images[-1], ref, selected)
        score['agreement'] = _agreement(a, b, ref, selected)
        if args.fine:
            local = pts - [crop[1].start, crop[0].start]
            score.update(region=marks['regions'][name])
            score.update(flyaway_measure.describe(a, local, polarity))
            score.update(flyaway_measure.recovery(a, b, ref, local, polarity))
        result['remove'][name] = score
        if args.crops:
            np.savez_compressed(args.out / f'{stem}.npz', original=a, automatic=b, manual=ref)
            strip = np.concatenate([*images, b, ref], axis=1)
            _save(args.out / f'{stem}.png', np.rint(strip * 255).astype(np.uint8))
    return result


def _save(path, rgb):
    path.write_bytes(cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes())


def _summary(rows):
    valid = [row for row in rows if row['faces']]
    values = [strand['agreement'] for row in valid for strand in row.get('remove', {}).values()
              if strand['agreement'] is not None]
    result = dict(photos=len(rows), analysed=len(valid),
                  no_face=[row['id'] for row in rows if not row['faces']],
                  missing_guards=[row['id'] for row in valid if row['features'] is None],
                  feature_pixels=sum(row['features'] or 0 for row in valid),
                  strands=len(values), improved=sum(x > 0 for x in values),
                  mean_agreement=round(float(np.mean(values)), 4) if values else None)
    for key in ('keep', 'proposals_on_keep'):
        counts = [n for row in valid for n in row[key].values()]
        result[key] = dict(boxes=len(counts), touched=sum(n > 0 for n in counts), count=sum(counts))
    proposals = [strand['proposal_coverage'] for row in valid for strand in row.get('remove', {}).values()
                 if strand.get('proposal_coverage') is not None]
    if proposals:
        result['review'] = dict(strands=len(proposals), half_covered=sum(n >= .5 for n in proposals),
                                mean_coverage=round(float(np.mean(proposals)), 4))
    return result


def _sources(split, marks, *, fine, custom):
    """Adding a stress set must never enlarge an established benchmark."""
    tables = [('sources.csv', not fine)]
    if fine:
        tables.append(('fine_sources.csv', not custom))
    if custom:
        tables.append(('texture_sources.csv', False))
        tables.append(('light_sources.csv', False))
    photos = {}
    for filename, entire in tables:
        with (DATA / filename).open(encoding='utf8') as f:
            for row in csv.DictReader(f):
                key = row['id']
                if row['split'] == split and (entire or key in marks):
                    photos[key] = row
    return photos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory of local ID.jpg files')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['dev', 'holdout'], default='dev')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--edge', type=int, default=0, help='Preview long edge, 0 for native')
    parser.add_argument('--strength', type=int, default=100, choices=range(101), metavar='0..100')
    parser.add_argument('--crops', action='store_true', help='Save private inspection images')
    parser.add_argument('--audit', action='store_true',
                        help='Save private full-frame pairs and native crops of every edit')
    parser.add_argument('--review', action='store_true', help='Also score positive review boxes')
    parser.add_argument('--fine', action='store_true',
                        help='Additional short, faint, crossing and preservation annotations')
    parser.add_argument('--annotations', type=Path,
                        help='Use a separate fine-format selection on registered sources')
    parser.add_argument('--baseline', type=Path, help='Previous --crops directory at the same size')
    args = parser.parse_args()
    if args.edge < 0:
        parser.error('Preview edge must be positive or zero')
    args.fine = args.fine or args.annotations is not None
    labels = args.annotations or DATA / ('fine.json' if args.fine else 'marks.json')
    marks = json.loads(labels.read_text(encoding='utf8'))
    photos = _sources(args.split, marks, fine=args.fine, custom=args.annotations is not None)
    if not photos:
        parser.error('No registered sources in this split and annotation set')
    ids = args.ids or list(photos)
    if len(set(ids)) != len(ids):
        parser.error('Duplicate photo ID')
    if set(ids) - photos.keys():
        parser.error('Unknown ID for this split')
    args.out.mkdir(exist_ok=False, parents=True)
    print('Engine', Path(engine.__file__).resolve(), flush=True)
    cv2.setNumThreads(2)
    rows = []
    try:
        with (args.out / 'scores.jsonl').open('w', encoding='utf8') as log:
            for key in ids:
                file = args.root / f'{key}.jpg'
                digest = photos[key]['sha256']
                if engine.hash_file(file) != digest:
                    raise ValueError(f'{key} source hash mismatch')
                with _input(file) as decoded:
                    result = _score(key, decoded, marks.get(key, {}), args)
                    if decoded != file:
                        result['input'] = 'MPO primary image decoded to RGB PNG'
                if engine.hash_file(file) != digest:
                    raise ValueError(f'{key} source changed')
                print(json.dumps(dict(strength=args.strength, **result)), file=log, flush=True)
                print(key, result.get('changed'), result.get('remove', {}), flush=True)
                rows.append(result)
        summary = _summary(rows)
        print(summary)
        if args.fine:
            summary['unanalysed_targets'] = sum(r.get('unanalysed_targets', 0) for r in rows)
            summary['groups'] = flyaway_measure.by_group(rows)
            print(summary['groups']['all'])
        (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    finally:
        model_runtime.close_all()


if __name__ == '__main__':
    main()
