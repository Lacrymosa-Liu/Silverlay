"""Functional checks for the offline contact-sheet measurements."""
from __future__ import annotations

import json
from pathlib import Path
import threading

import cv2
import numpy as np
from PIL import Image
import pytest

from qingying import culling, engine, portrait


def scene(seed=1):
    rng = np.random.default_rng(seed)
    canvas = np.full((440, 680, 3), (145, 162, 180), np.uint8)
    for i in range(90):
        p = rng.integers([0,0],[675,430])
        c = tuple(int(x) for x in rng.integers(24,241,3))
        cv2.circle(canvas, tuple(p), int(rng.integers(5,67)), c, -1, cv2.LINE_AA)
    return canvas


def photo(path, pixels):
    Image.fromarray(pixels).save(path)
    return str(path)


@pytest.fixture
def bracket(tmp_path):
    pixels = scene()
    return [
        photo(tmp_path/"01-soft.png", cv2.GaussianBlur(pixels,(0,0),4.0)),
        photo(tmp_path/"02-清晰.png", pixels),
        photo(tmp_path/"03-dark.png", np.uint8(pixels*.20)),
        photo(tmp_path/"04-other.png", scene(4)),
    ]


def test_near_duplicates_sorted_by_image_content_without_touching_sources(bracket):
    original = {p: engine.hash_file(p) for p in bracket}
    progress = []
    report = culling.analyze(bracket, detect_people=False, hashes=original,
                             progress=lambda *args: progress.append(args))
    json.dumps(report, allow_nan=False)
    assert progress == [(i,4,p) for i,p in enumerate(bracket,1)]
    assert [r["path"] for r in report["rows"]] == bracket
    soft, good, dark, other = report["rows"]
    assert soft["sharpness"] < good["sharpness"]-30 and "soft" in soft["flags"]
    assert dark["exposure"] < good["exposure"]-20 and "dark" in dark["flags"]
    assert other["group"] is None and not other["recommended"]
    assert soft["group"] == good["group"] == dark["group"] == 1
    assert report["groups"][0]["best"] == bracket[1] and good["recommended"]
    assert all(row["eyes"] == "disabled" for row in report["rows"])
    assert {p: engine.hash_file(p) for p in bracket} == original


def test_exact_previews_are_identified_without_conflating_flat_colours(tmp_path):
    pixels = scene()
    altered = np.uint8(pixels*.87)
    low = np.full_like(pixels, 74)
    paths = [photo(tmp_path/f"{i}.png", p) for i,p in enumerate(
        (pixels, altered, altered, low, low+12, np.full_like(low, 255)))]
    a,b,c,d,e,f = culling.analyze(paths, detect_people=False)["rows"]
    assert a["group"] == b["group"] == c["group"] == 1
    assert c["same_preview"] == b["path"] and not b["same_preview"]
    assert all(r["group"] is None and r["sharpness"] is None for r in (d,e,f))
    assert "low_texture" in d["flags"] and "clipped_high" in f["flags"]


def test_no_recommendation_for_entirely_unreliable_group(tmp_path):
    p = np.full((460, 580, 3), 64, np.uint8)
    paths = [photo(tmp_path/f"image-{i}.png", p) for i in range(3)]
    report = culling.analyze(paths, detect_people=False)
    assert report["groups"][0]["best"] == paths[0]
    assert not report["groups"][0]["recommended"]
    assert not any(r["recommended"] for r in report["rows"])


def test_bad_and_replaced_originals_fail_individually(tmp_path, bracket):
    bad = tmp_path/"damaged.png"
    bad.write_bytes(b"broken")
    missing = str(tmp_path/"missing.jpg")
    paths = [bracket[0], str(bad), bracket[1], missing, bracket[2]]
    report = culling.analyze(paths, hashes={bracket[0]:engine.hash_file(bracket[1])}, detect_people=False)
    assert [bool(r["error"]) for r in report["rows"]] == [True, True, False, True, False]
    assert all(r["rank"] is None and not r["recommended"] for r in report["rows"] if r["error"])


def test_cancel_stops_without_more_reads(bracket):
    stop = threading.Event()
    scanned = []
    def on_progress(n,total,path):
        scanned.append(path)
        stop.set()
    with pytest.raises(engine.RenderCancelled):
        culling.analyze(bracket, detect_people=False, progress=on_progress, cancel=stop.is_set)
    assert scanned == bracket[:1]


def test_model_error_keeps_exposure_and_focus_analysis(monkeypatch,bracket):
    attempts = []
    def missing(*_):
        attempts.append(True)
        raise RuntimeError("missing local model")
    monkeypatch.setattr(portrait,"detect_faces",missing)
    report = culling.analyze(bracket)
    assert len(attempts) == len(report["warnings"]) == 1
    assert all(r["eyes"] == "unavailable" and not r["error"] for r in report["rows"])
    assert all(r["exposure"] is not None for r in report["rows"])


def landmark_face(lid, nose_x=.5):
    points = np.full((478, 2), .5, np.float32)
    points[1] = [nose_x, .54]
    for x, corners, pairs in [(.365,(33,133),((160,144),(159,145),(158,153))),
                               (.635,(362,263),((385,380),(386,374),(387,373)))]:
        a,b = corners
        points[a] = [x-.055,.4]
        points[b] = [x+.055,.4]
        for top, bottom in pairs:
            points[top] = [x,.4-lid/2]
            points[bottom] = [x,.4+lid/2]
    return {"landmarks":points.tolist(),"bbox":[.22,.14,.56,.76]}


@pytest.mark.parametrize("faces,expected", [
    ([landmark_face(.007)],"possibly_closed"), ([landmark_face(.04)],"open"),
    ([landmark_face(.007, .69)],"uncertain"), ([landmark_face(.007)]*2,"multiple"),
    ([], "not_detected"),
])
def test_eyelid_warning_requires_a_single_usable_face(monkeypatch, bracket, faces, expected):
    monkeypatch.setattr(portrait,"detect_faces",lambda rgb:faces)
    row = culling.analyze([bracket[1]])["rows"][0]
    assert row["eyes"] == expected
    assert ("possibly_closed" in row["flags"]) == (expected == "possibly_closed")


def test_high_iso_is_a_caveat_not_a_measurement_of_noise(tmp_path):
    image = Image.fromarray(scene())
    paths = []
    for i,iso in enumerate((32000,100)):
        path = tmp_path/f"image-{i}.jpg"
        exif = Image.Exif()
        exif[34855] = iso
        image.save(path, quality=92, exif=exif)
        paths.append(str(path))
    high, low = culling.analyze(paths,detect_people=False)["rows"]
    assert high["noise"] == low["noise"]
    assert "high_iso" in high["flags"] and "high_iso" not in low["flags"]
    assert high["score"] < low["score"] and low["recommended"]
