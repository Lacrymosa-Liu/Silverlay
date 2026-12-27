"""Content-addressed, immutable .cube tables shared by render and delivery.

A file can be replaced in place with the same size and timestamp. Parse exactly
the bytes we fingerprint. Keep only decoded cubes in the small cache, never
entire source files, and never treat a file stat as proof of its content.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import stat
from threading import Lock

from . import looks


@dataclass(frozen=True, eq=False)
class Snapshot:
    path: Path
    digest: str
    cube: looks.CubeLUT


_tables: OrderedDict[str, looks.CubeLUT] = OrderedDict()
_lock = Lock()
_current: ContextVar[Snapshot | None] = ContextVar("silverlay_lut", default=None)


def _check(cancel):
    if cancel is not None and cancel():
        from .engine import RenderCancelled
        raise RenderCancelled("已取消校验 LUT")


def _version(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _read(path, cancel, payload=None):
    _check(cancel)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("请选择普通 .cube 文件")
    if before.st_size > looks.MAX_CUBE_BYTES:
        raise looks.CubeFormatError("LUT 文件超过 64 MiB 限制")
    version = _version(before)
    digest = sha256()
    remaining = before.st_size
    with path.open("rb") as source:
        # On Windows a descriptor and its path need not expose identical
        # device/file IDs. Compare each view against itself across the read.
        opened = os.fstat(source.fileno())
        if not stat.S_ISREG(opened.st_mode) or opened.st_size != remaining:
            raise OSError("LUT 文件在读取期间被更换")
        while remaining:
            _check(cancel)
            block = source.read(min(1024 * 1024, remaining))
            if not block:
                raise OSError("LUT 文件在读取期间被截断")
            remaining -= len(block)
            digest.update(block)
            if payload is not None:
                payload.write(block)
        if source.read(1) or _version(os.fstat(source.fileno())) != _version(opened):
            raise OSError("LUT 文件在读取期间被修改")
    if _version(path.stat()) != version:
        raise OSError("LUT 文件在读取期间被更换")
    _check(cancel)
    return digest.hexdigest()


def fingerprint(params, *, cancel=None):
    """Current on-disk content. This check intentionally ignores any pin."""
    if params.get("lut_path") and params.get("lut_amount", 0) > 0:
        return _read(Path(params["lut_path"]).expanduser(), cancel)
    return ""


def _cached(digest):
    with _lock:
        cube = _tables.get(digest)
        if cube is not None:
            _tables.move_to_end(digest)
        return cube


def snapshot(path, *, cancel=None):
    """Parse one stable read, caching at most four immutable tables."""
    src = Path(path).expanduser().absolute()
    # A warm slider preview only needs a streaming hash. Do not repeatedly
    # allocate a full in-memory copy of a large .cube. On a miss, the parser
    # consumes a new bounded read and its own digest, never the earlier key.
    with _lock:
        warm = bool(_tables)
    if warm:
        digest = _read(src, cancel)
        cube = _cached(digest)
        if cube is not None:
            return Snapshot(src, digest, cube)
    with BytesIO() as payload:
        digest = _read(src, cancel, payload)
        cube = _cached(digest)
        if cube is None:
            # Never hold the shared cache lock through parsing or a callback.
            payload.seek(0)
            cube = looks.parse_cube(payload, checkpoint=lambda: _check(cancel))
            _check(cancel)
            with _lock:
                _tables[digest] = cube
                _tables.move_to_end(digest)
                while len(_tables) > 4:
                    _tables.popitem(last=False)
    return Snapshot(src, digest, cube)


def for_render(params, *, cancel=None):
    """Resolve one version for both preview keys and actual pixel processing."""
    if not params.get("lut_path") or params.get("lut_amount", 0) <= 0:
        return None
    pinned = _current.get()
    if pinned is not None and Path(params["lut_path"]).expanduser().absolute() == pinned.path:
        _check(cancel)
        return pinned
    return snapshot(params["lut_path"], cancel=cancel)


@contextmanager
def use(selected: Snapshot | None):
    """Pin a single resource in this execution context; never affect other jobs."""
    token = _current.set(selected)
    try:
        yield selected
    finally:
        _current.reset(token)
