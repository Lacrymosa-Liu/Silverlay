"""Compare repaired material with known real-photo pixels under a simulated strand."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.append(str(APP))

from qingying import engine, hair

# Identical curves on crops in oriented source pixels. No photograph is embedded.
SAMPLES = (('07', 'skin', 1860, 1110), ('07', 'brick', 1210, 575),
           ('34', 'grain', 1930, 571), ('45', 'dark', 2780, 2040),
           ('50', 'cheek', 1190, 1660), ('80', 'neck', 1470, 2685),
           ('80', 'knit', 1265, 3190))


def _compare(clean, value):
    h, w = clean.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    center = .5*w+.26*(y-h*.5)+.17*w*np.sin(4.6*y/h)
    blend = .55*np.exp(-.5*((x-center)/1.2)**2)*(y > 18)*(y < h-20)
    damaged = clean+(value-clean)*blend[..., None]
    points = np.column_stack((center[18:-18:3, 0]/(w-1), y[18:-18:3, 0]/(h-1)))
    stroke = dict(points=points.tolist(), radius=4/w, strength=1.)
    restored = hair.apply_hair_cleanup(damaged, {'hair_cleanup': [stroke]})
    core = blend > .12

    def energy(image):
        return float(np.linalg.norm(cv2.Laplacian(image, cv2.CV_32F)[core]))

    error = abs(restored-clean)[core]*255
    metrics = dict(mae=float(error.mean()), p95=float(np.percentile(error, 95)),
                   detail=energy(restored)/max(.001, energy(clean)))
    return metrics, np.hstack([clean, damaged, restored])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--crops', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with (APP.parent/'docs/validation/flyaways/sources.csv').open(encoding='utf8') as f:
        hashes = {r['id']: r['sha256'] for r in csv.DictReader(f) if r['split'] == 'dev'}
    print('Engine', Path(engine.__file__).resolve())
    cv2.setNumThreads(2)
    previous = None
    with (args.out/'scores.csv').open('w', newline='', encoding='utf8') as f:
        log = csv.DictWriter(f, fieldnames=['id', 'material', 'polarity', 'mae', 'p95', 'detail'])
        log.writeheader()
        for key, name, x, y in SAMPLES:
            if key != previous:
                photo = args.root/f'{key}.jpg'
                if engine.hash_file(photo) != hashes[key]:
                    raise ValueError(f'{key} source hash mismatch')
                rgb = engine.render(engine.load_document(photo), {})
                previous = key
            sample = rgb[y:y+180, x:x+224]
            for polarity, value in [('dark', .02), ('bright', .98)]:
                result, strip = _compare(sample, value)
                log.writerow(dict(id=key, material=name, polarity=polarity, **result))
                print(key, name, polarity, round(result['mae'], 3), round(result['detail'], 3))
                if args.crops:
                    image = np.rint(strip[:, :, ::-1]*255).astype(np.uint8)
                    path = args.out/f'{key}-{name}-{polarity}.png'
                    path.write_bytes(cv2.imencode('.png', image)[1].tobytes())


if __name__ == '__main__':
    main()
