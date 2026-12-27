"""Use an official single-threaded LibRaw build only under Wine.

The CPython extension has the same 32 LibRaw imports in both configurations.
Native Windows uses rawpy's own OpenMP-enabled library unmodified. No registry,
environment or global system DLL search path changes are made here.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys


_LIBRARY = None  # Retain the WinDLL handle for as long as rawpy may be in use.
_SERIAL_SHA256 = "6a459c22039abf0eac4d263673337c8ed5f223acbd372fcf77610debf80ac8cd"


def using_wine() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes
    try:
        return hasattr(ctypes.WinDLL("ntdll"), "wine_get_version")
    except OSError:
        return False


@lru_cache(maxsize=1)
def ensure_native_openmp() -> bool:
    """Keep OpenMP on native Windows. Return True only for the Wine fallback.

    Call before importing rawpy. Wine 11's VCOMP140 implementation discarded
    most rows during guided OpenMP loops. The portable package has the same
    version of the official LibRaw DLL without OpenMP as a separate fallback.
    """
    global _LIBRARY
    if not using_wine():
        return False
    import ctypes
    import hashlib

    filename = Path(sys.executable).resolve().parent / "compat" / "libraw-0.22.2" / "raw_r.dll"
    if not filename.is_file():
        # A standalone Python source environment may supply working OpenMP.
        # The RAW scanline check and the full DNG diagnostic remain active.
        return False
    if hashlib.sha256(filename.read_bytes()).hexdigest() != _SERIAL_SHA256:
        raise OSError("Wine 的 LibRaw 兼容库校验失败，请重新解压完整便携包")
    library = ctypes.WinDLL(str(filename))
    if library.libraw_versionNumber() != 0x001602:
        raise OSError("Wine 的 LibRaw 兼容库版本不匹配")
    _LIBRARY = library
    return True
