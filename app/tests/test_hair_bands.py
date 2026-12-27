"""Precision, halo and ownership tests for the local strand finishing pass."""
from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from qingying import engine, hair_finish as hair, recipe


ALL = dict(hair_detail=11.2, hair_smooth=25.3, hair_gloss=52.1, hair_silver=84.3,
           hair_depth=-12.4, hair_uniform=98.3, hair_chroma=-26.1, hair_tone=-5.8)


def _reference_band(block, p, ref, scale, support):
    """Previous full-halo arithmetic, including the interleaved Lab operations."""
    y = hair._luma(block)
    fine = hair._masked_mean(y, support, max(.55, .65*scale))
    broad = hair._masked_mean(y, support, max(1.3, 3.4*scale))
    diff = np.zeros_like(y)
    diff += p["hair_detail"]*.006*(y-fine)
    band = broad-fine
    diff += p["hair_smooth"]*.006*band*np.exp(-np.square(band*8.))
    high = np.maximum(0., y-broad)
    diff += p["hair_gloss"]*.01*(.21*broad*(1.-broad)+.37*high)*(1.-y)
    if p["hair_silver"]:
        chroma = block.max(axis=2)-block.min(axis=2)
        neutral = np.clip(1.-chroma/.15, 0., 1.)
        isolated = np.clip((high-.058)*5., 0., 1.)*np.clip((y-.37)*4., 0., 1.)
        thread = isolated*neutral*np.clip((.60-broad)*4, 0., 1.)
        diff -= p["hair_silver"]*.0068*thread*high*hair._ridge(y, support, scale)
    diff += (p["hair_depth"]*.0036)*np.sqrt(np.maximum(y, 0.))*(1.-y)
    v = block+diff[..., None]
    if p["hair_tone"] or p["hair_chroma"] or p["hair_uniform"]:
        v = np.clip(v, 0., 1.)
        lab = cv2.cvtColor(v, cv2.COLOR_RGB2Lab)
        before = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        ab = lab[..., 1:]
        if p["hair_uniform"]:
            ab += (ref-ab)*p["hair_uniform"]*.0052
        ab *= 1.+p["hair_chroma"]*.009
        ab += np.array([.034, .104], np.float32)*p["hair_tone"]
        colour = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)-before
        strength = np.clip(y/.145, 0., 1.)*np.clip((1.-y)/.17, 0., 1.)
        v += colour*strength[..., None]
    return np.clip(v, 0., 1.)


def _reference(rgb, mask, params):
    """One bounding rectangle per strip, before splitting empty columns."""
    step = max(1, max(mask.shape)//512)
    sample = rgb[::step, ::step][mask[::step, ::step] > .55]
    ref = np.median(cv2.cvtColor(sample.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab)[:, 0, 1:], axis=0)
    scale = min(4., max(mask.shape)/1800.)
    pad = math.ceil(3.5*max(1.3, 3.4*scale))+1
    result = rgb.copy()
    for y in range(0, len(mask), 256):
        end = min(y+256, len(mask))
        cols = np.flatnonzero(np.any(mask[y:end] > 0., axis=0))
        if not len(cols):
            continue
        left, right = int(cols[0]), int(cols[-1])+1
        x, top = max(0, left-pad), max(0, y-pad)
        work = np.s_[top:end+pad, x:right+pad]
        target = np.s_[y:end, left:right]
        filtered = _reference_band(rgb[work], params, ref, scale, mask[work])
        delta = filtered[y-top:end-top, left-x:right-x]-rgb[target]
        result[target] += delta*mask[target][..., None]
    return result


def _sample(h, w):
    rng = np.random.default_rng(1729)
    rgb = rng.random((h, 2*w, 3), dtype=np.float32)[:, ::2]
    rgb[:, ::7] = .84
    rgb[:, ::9] = .13
    mask = rng.random((h, w), dtype=np.float32)
    mask[:h//8] = 0
    mask[:, w//5:4*w//5] = 0
    mask[h//2:, :w//3] = 0
    mask[::5, -1] = 1.e-6
    mask[-1, -1] = 1.
    mask[(h//2)//16*16, 0] = 1.
    return rgb, mask


def _finish(monkeypatch, rgb, mask, p, checkpoint=lambda: None):
    doc = SimpleNamespace(height=mask.shape[0], width=mask.shape[1])
    monkeypatch.setattr(hair, "hair_weight", lambda *_: mask)
    return hair.hair_finish(doc, rgb, p, {}, checkpoint)


@pytest.mark.parametrize("size", [(1, 1), (2, 3), (255, 83), (256, 484), (257, 511),
                                   (513, 768), (562, 971), (3667, 49), (37, 7411)])
def test_zero_runs_soft_edges_and_simd_tail_are_bit_exact(monkeypatch, size):
    rgb, mask = _sample(*size)
    p = recipe.validate_params(ALL)
    before, weights = rgb.copy(), mask.copy()
    rgb.flags.writeable = mask.flags.writeable = False
    expected = _reference(rgb, mask, p)
    result = _finish(monkeypatch, rgb, mask, p)
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(result[mask == 0.], rgb[mask == 0.])
    np.testing.assert_array_equal(before, rgb)
    np.testing.assert_array_equal(weights, mask)


@pytest.mark.parametrize("key", list(ALL))
def test_each_control_without_the_other_paths(monkeypatch, key):
    rgb, mask = _sample(95, 547)
    p = recipe.validate_params({key: ALL[key]})
    np.testing.assert_array_equal(_finish(monkeypatch, rgb, mask, p), _reference(rgb, mask, p))


def test_unmasked_backdrop_never_enters_a_soft_strand(monkeypatch):
    rgb, mask = _sample(769, 631)
    p = recipe.validate_params(ALL)
    altered = rgb.copy()
    altered[mask == 0.] = 1.
    a = _finish(monkeypatch, rgb, mask, p)
    b = _finish(monkeypatch, altered, mask, p)
    np.testing.assert_array_equal(a[mask > 0.], b[mask > 0.])
    np.testing.assert_array_equal(b[mask == 0.], altered[mask == 0.])


def _enable_worker(monkeypatch):
    # Exercise the production scheduler without a 50 MP fixture or a
    # requirement that the test machine expose more than two CPU cores.
    monkeypatch.setattr(hair, "os", SimpleNamespace(cpu_count=lambda: 4))
    monkeypatch.setattr(hair, "_PARALLEL_PIXELS", 1)
    monkeypatch.setattr(hair, "_PARALLEL_STRIP", 1)


def test_small_empty_and_single_eligible_strips_do_not_spawn(monkeypatch):
    def forbidden(**kwargs):
        pytest.fail("A helper was started for a single or tiny region")
    monkeypatch.setattr(hair, "ThreadPoolExecutor", forbidden)
    rgb, mask = _sample(775, 75)
    p = recipe.validate_params(ALL)
    _finish(monkeypatch, rgb, mask, p)
    _enable_worker(monkeypatch)
    mask[:] = 0.
    assert _finish(monkeypatch, rgb, mask, p) is rgb
    mask[246:252] = 1.
    np.testing.assert_array_equal(_finish(monkeypatch, rgb, mask, p), _reference(rgb, mask, p))


def test_odd_strip_count_disjoint_writes_and_callbacks_on_owner(monkeypatch):
    _enable_worker(monkeypatch)
    rgb, _ = _sample(531, 73)
    mask = np.ones(rgb.shape[:2], np.float32)
    p = recipe.validate_params(ALL)
    owner, seen, checkpoints = threading.current_thread(), set(), []
    gate = threading.Barrier(2)
    original = hair._band
    def band(block, *args):
        seen.add(threading.current_thread())
        if len(block) > 200:
            gate.wait(timeout=5)
        return original(block, *args)
    monkeypatch.setattr(hair, "_band", band)
    actual = _finish(monkeypatch, rgb, mask, p, lambda: checkpoints.append(threading.current_thread()))
    np.testing.assert_array_equal(actual, _reference(rgb, mask, p))
    assert checkpoints == [owner]*3 and owner in seen and len(seen) == 2
    assert not (seen-{owner}).pop().is_alive()


@pytest.mark.parametrize("failure", [OSError, RuntimeError, MemoryError])
def test_thread_start_failure_falls_back_once_without_replaying(monkeypatch, failure):
    _enable_worker(monkeypatch)
    rgb, _ = _sample(1097, 47)
    mask = np.ones(rgb.shape[:2], np.float32)
    p = recipe.validate_params(ALL)
    attempted = []
    original = threading.Thread.start
    def blocked(thread):
        if not thread.name.startswith("HairFinish"):
            return original(thread)
        attempted.append(thread.name)
        raise failure("worker unavailable")
    monkeypatch.setattr(threading.Thread, "start", blocked)
    np.testing.assert_array_equal(_finish(monkeypatch, rgb, mask, p), _reference(rgb, mask, p))
    assert len(attempted) == 1


@pytest.mark.parametrize("who", ["owner", "worker", "checkpoint"])
def test_cancellation_joins_helper_and_does_not_hide_worker_errors(monkeypatch, who):
    _enable_worker(monkeypatch)
    rgb, _ = _sample(769, 91)
    mask = np.ones(rgb.shape[:2], np.float32)
    initial = rgb.copy()
    p = recipe.validate_params(ALL)
    owner, helper, checks = threading.current_thread(), [], []
    started = threading.Event()
    original = hair._band
    def band(*args):
        if threading.current_thread() is not owner:
            helper.append(threading.current_thread())
            started.set()
            if who == "worker":
                raise RuntimeError("filter failed")
        elif who == "owner":
            assert started.wait(timeout=5)
            raise engine.RenderCancelled("cancelled")
        return original(*args)
    def check():
        checks.append(threading.current_thread())
        if who == "checkpoint" and len(checks) == 3:
            raise engine.RenderCancelled("cancelled")
    monkeypatch.setattr(hair, "_band", band)
    error = RuntimeError if who == "worker" else engine.RenderCancelled
    with pytest.raises(error, match="filter failed" if who == "worker" else "cancelled"):
        _finish(monkeypatch, rgb, mask, p, check)
    assert helper and all(not thread.is_alive() for thread in helper)
    assert all(thread is owner for thread in checks)
    np.testing.assert_array_equal(rgb, initial)
