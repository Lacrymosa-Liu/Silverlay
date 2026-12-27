"""Offline spectral-response gates. Independent of the optional native DLL."""
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pytest

from qingying import film, film_cpu


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("QINGYING_FILM_BACKEND", "cpu")
    yield
    film.close_engine()


def ramp(steps=257):
    x = np.linspace(0., 1., steps, dtype=np.float32)
    return np.broadcast_to(x[None, :, None], (2, steps, 3))


def render(src, checkpoint=None, **patch):
    return film.apply_film(src, {"film_enabled": True, "film_grain": 0,
                                "film_halation": 0, **patch}, checkpoint=checkpoint)


def test_all_132_pairs_are_installed_unique_and_neutral():
    info = film.engine_info()
    assert info["backend"] == "cpu"
    assert info["capabilities"]["combinations"] == 132
    assert info["license"] == "CC BY-SA 4.0"
    profiles = film.list_profiles()
    source = ramp()
    hashes = set()
    for stock in profiles["films"]:
        options = {"film_stock": stock["id"]}
        papers = profiles["papers"] if stock["type"] == "negative" else profiles["papers"][:1]
        for paper in papers:
            result = render(source, film_paper=paper["id"], film_auto_paper=False, **options)
            assert np.isfinite(result).all() and 0 <= result.min() < result.max() <= 1
            assert np.all(np.diff(result[0], axis=0) >= -.001)
            assert .30 < result[0, 46].mean() < .65
            assert np.ptp(result[0, 46]) < .08
            hashes.add(hashlib.sha256(result.tobytes()).digest())
    assert len(hashes) == 132


def test_match_paper_and_direct_scan():
    source = ramp()
    for stock in film.list_profiles()["films"]:
        result = render(source, film_stock=stock["id"], film_auto_paper=True, film_paper="kodak_2393")
        expected = render(source, film_stock=stock["id"], film_auto_paper=False,
                          film_paper=stock["target_print"] or "fujifilm_crystal_archive_typeii")
        np.testing.assert_array_equal(result, expected)


def test_identity_tetrahedral_grid_edges_and_channel_permutations():
    levels = np.linspace(0, 1, 49, dtype=np.float32)
    table = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1)[..., ::-1]
    values = np.random.default_rng(3).uniform(0, 1, (211, 61, 3)).astype(np.float32)
    values[0] = 1
    values[1] = 0
    values[2:12, :, 1] = values[2:12, :, 2]
    values[12:22, :, 0] = values[12:22, :, 2]
    linear = np.expm1(values * np.log1p(32 * 8)) / 32
    out = film_cpu._lookup(linear.astype(np.float32), table.reshape(-1, 3))
    np.testing.assert_allclose(out, values, atol=3e-7)


def test_highlight_headroom_and_strip_determinism(monkeypatch):
    src = np.linspace(0, 6., 35000 * 3, dtype=np.float32).reshape(350, 100, 3)[:, ::-1]
    src.flags.writeable = False
    clean = render(src)
    assert clean[80].mean() > clean[59].mean()
    assert clean[175].mean() > clean[80].mean()
    params = dict(film_grain=57, film_halation=80, film_print_warmth=9,
                  film_auto_exposure=True, film_contrast=-11, film_amount=70)
    a = render(src, **params)
    monkeypatch.setattr(film_cpu, "_STRIPE_PIXELS", 800)
    b = render(src, **params)
    np.testing.assert_allclose(a, b, rtol=0., atol=2e-6)
    assert np.isfinite(a).all()


def test_user_cancellation_checkpoints_leave_source_untouched(monkeypatch):
    src = np.random.default_rng(2026).random((73, 97, 3), dtype=np.float32)
    original = src.copy()
    monkeypatch.setattr(film_cpu, "_STRIPE_PIXELS", 200)
    count = 0

    def cancel():
        nonlocal count
        count += 1
        if count == 9:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        render(src, checkpoint=cancel, film_halation=20, film_grain=15)
    np.testing.assert_array_equal(original, src)


def test_threaded_render_matches_single_worker_and_only_calls_owner(monkeypatch):
    import threading

    src = np.random.default_rng(17041).random((720, 700, 3), dtype=np.float32)
    params = dict(film_grain=30, film_halation=20, film_print_tint=18, film_amount=76)
    monkeypatch.setattr(film_cpu, "_PARALLELISM", 1)
    reference = render(src, **params)
    monkeypatch.setattr(film_cpu, "_PARALLELISM", 3)
    calls = set()
    result = render(src, checkpoint=lambda: calls.add(threading.get_ident()), **params)
    assert calls == {threading.get_ident()}
    np.testing.assert_array_equal(result, reference)


def test_metering_is_local_bounded_and_directional():
    for x, sign in [(0., 0), (.035, 1), (.7, -1)]:
        src = np.full((12, 48, 3), x, np.float32)
        ev = film_cpu.exposure_ev(src)
        assert -1.6 <= ev <= 1.6
        assert np.sign(ev) == sign
        assert np.sign(render(src, film_auto_exposure=True).mean() - render(src).mean()) == sign


def test_missing_or_corrupt_data_is_reported_and_no_fallback(monkeypatch, tmp_path):
    source = film_cpu.DATA
    monkeypatch.setattr(film_cpu, "DATA", tmp_path)
    film.close_engine()
    with pytest.raises(film.FilmError, match="film_data"):
        film.list_profiles()
    # No enabled film should require data files.
    assert np.isfinite(film.apply_film(ramp(), {})).all()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    manifest["tables"]["kodak_portra_400__kodak_portra_endura"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copyfile(source / "responses.zip", tmp_path / "responses.zip")
    with pytest.raises(film.FilmError, match="校验"):
        render(ramp())
    monkeypatch.setenv("QINGYING_FILM_BACKEND", "native")
    monkeypatch.setattr(film, "NATIVE_DIR", tmp_path / "missing")
    with pytest.raises(film.FilmError, match="native"):
        film.list_profiles()
    monkeypatch.setenv("QINGYING_FILM_BACKEND", "unknown")
    with pytest.raises(film.FilmError, match="QINGYING_FILM_BACKEND"):
        render(ramp())


def test_license_and_change_record_travel_with_data():
    root = Path(film_cpu.DATA)
    with ZipFile(root / "responses.zip") as z:
        for name in ("SPEKTRAFILM_LICENSE.txt", "CHANGELOG.txt", "manifest.json"):
            assert z.read(name) == (root / name).read_bytes()
        assert "Andrea Volpato" in z.read("CHANGELOG.txt").decode("utf-8")


@pytest.mark.parametrize("shape", [(1, 1), (7, 1), (1, 7), (100, 23)])
def test_very_small_previews_are_valid(shape):
    frame = np.full((*shape, 3), .38, np.float32)
    out = render(frame, film_auto_exposure=True, film_halation=100, film_grain=35,
                 film_format_mm=3, film_exposure=4, film_print_tint=-100)
    assert out.shape == frame.shape
    assert np.isfinite(out).all()
    assert 0 <= out.min() <= out.max() <= 1
