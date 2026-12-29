"""Inspect annotated crossings in a native hair_groom_matrix directory.

Each line is marked once in original sensor pixels. Track a brightness ridge
in a narrow strip on the original. Never recenter it on the edited picture.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RECORDS = Path(__file__).resolve().parents[2] / "docs" / "validation"


def measure_line(original, marks):
    x, y = marks.T
    distance = np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    grid = np.arange(round(distance[-1]))
    x, y = (np.float32(np.interp(grid, distance, a)) for a in (x, y))
    u, v = -np.gradient(y), np.gradient(x)

    def sample(light, offset):
        cols = np.float32(x[:, None] + u[:, None] * offset)
        rows = np.float32(y[:, None] + v[:, None] * offset)
        return cv2.remap(light, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def contrast(light, offset):
        left, right = sample(light, offset - 2.8), sample(light, offset + 2.8)
        return sample(light, offset) - .5 * (left + right)

    # Refine the hand annotations once, allowing up to 6 px of uncertainty.
    offsets = np.arange(-6., 6.01, .5)
    level = contrast(original, offsets)
    score = np.clip(level / np.maximum(1., np.mean(abs(level), axis=1, keepdims=True)), -1., 3.)
    score -= .035 * offsets**2
    back = np.zeros(score.shape, np.int32)
    cost = 2.2 * (offsets[None, :] - offsets[:, None])**2
    for i in range(1, len(grid)):
        prior = score[i-1] - cost
        back[i] = prior.argmax(1)
        score[i] += prior.max(1)
    path = np.zeros(len(grid), np.int32)
    path[-1] = score[-1].argmax()
    for i in range(len(path) - 1, 0, -1):
        path[i-1] = back[i, path[i]]
    offset = offsets[path, None]
    baseline = contrast(original, offset)
    valid = baseline > .45
    assert np.any(valid), "No visible ridge along this source line"

    def retained(light):
        ratio = contrast(light, offset)[valid] / baseline[valid]
        return float(np.minimum(abs(ratio), 1.5).mean())

    return int(valid.sum()), retained


def inspect(folder, looks):
    with (RECORDS / "hair-groom-sources.csv").open(encoding="utf-8") as stream:
        cases = {case: row["file_sha256"] for row in csv.DictReader(stream) for case in row["cases"].split()}
    with (RECORDS / "hair-groom-lines.tsv").open(encoding="utf-8") as stream:
        lines = list(csv.DictReader(stream, delimiter="\t"))
    if json.loads((folder / "settings.json").read_text())["edge"]:
        raise ValueError("Supply a native matrix rendered with --edge 0")
    for result in sorted(folder.glob("*/result.json")):
        record = json.loads(result.read_text())
        selected = [r for r in lines if cases[r["case"]] == record["source_sha256"]]
        if not selected:
            continue
        points = [np.array([p.split(",") for p in r["points"].split()], np.float32) for r in selected]
        all_points = np.vstack(points)
        x, y = np.maximum(0, all_points.min(0).astype(int) - 12)
        x1, y1 = all_points.max(0).astype(int) + 13

        def crop(name):
            with Image.open(result.parent / (name + ".png")) as im:
                a = np.float32(im.crop((x, y, x1, y1)).convert("RGB")) / 255.
            return cv2.cvtColor(a, cv2.COLOR_RGB2Lab)[..., 0]

        src = crop("original")
        edited = [crop(name) for name in looks]
        for row, marks in zip(selected, points):
            n, measure = measure_line(src, marks - np.float32([x, y]))
            yield [row["case"], row["target"], row["label"], n, *(round(measure(a), 3) for a in edited)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--looks", default="silk50,silk")
    args = parser.parse_args()
    names = args.looks.split(",")
    print("case", "target", "label", "samples", *names, sep="\t")
    for record in inspect(args.folder, names):
        print(*record, sep="\t")
