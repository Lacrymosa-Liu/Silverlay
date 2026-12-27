"""Small, deterministic display-referred looks for the offline photo editor.

The supported .cube contract is RGB input/output encoded as sRGB. A .cube file
does not declare a colour space: callers must only offer sRGB creative LUTs,
never silently interpret a camera-log or scene-linear LUT as compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
import math
import re
import shlex

import numpy as np


MAX_CUBE_BYTES = 64 * 1024 * 1024
_MAX_MAGNITUDE = np.finfo(np.float32).max / 8
_NUMERIC_ROW = re.compile(r"[0-9eE.+ \t\r\n-]+")


class CubeFormatError(ValueError):
    """A .cube file cannot be applied without guessing its interpretation."""


@dataclass(frozen=True)
class CubeLUT:
    size: int
    domain_min: np.ndarray
    domain_max: np.ndarray
    # C-order shape is (blue, green, red, output_rgb); red changes fastest.
    values: np.ndarray
    title: str = ""
    colour_space: str = "sRGB"


def _triplet(tokens: list[str], line_number: int) -> tuple[float, float, float]:
    if len(tokens) != 3:
        raise CubeFormatError(f"第 {line_number} 行必须恰好包含 3 个数值")
    try:
        values = tuple(float(value) for value in tokens)
    except ValueError as exc:
        raise CubeFormatError(f"第 {line_number} 行含有无法识别的数值或指令") from exc
    if not all(math.isfinite(value) for value in values):
        raise CubeFormatError(f"第 {line_number} 行含有 NaN 或无限数值")
    # Keep the processing contract finite when converting to float32.
    if any(abs(value) > _MAX_MAGNITUDE for value in values):
        raise CubeFormatError(f"第 {line_number} 行数值超出可处理范围")
    return values


def load_cube(path: str | Path) -> CubeLUT:
    """Read a 3D-only .cube file, including optional TITLE and DOMAIN headers.

    Size is limited to 2..64. Combined 1D+3D files, input-range extensions,
    unknown directives, duplicate headers, late headers, and incomplete tables
    are rejected rather than silently producing the wrong look.
    """
    path = Path(path)
    if path.stat().st_size > MAX_CUBE_BYTES:
        raise CubeFormatError("LUT 文件超过 64 MiB 限制")
    with path.open("rb") as source:
        return parse_cube(source)


def parse_cube(source, *, checkpoint=None) -> CubeLUT:
    """Parse one bounded binary stream, closing it on success or failure."""
    size: int | None = None
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    title = ""
    seen: set[str] = set()
    rows: list[tuple[float, float, float]] = []
    with TextIOWrapper(source, encoding="utf-8-sig", errors="strict") as handle:
        for line_number, line in enumerate(handle, 1):
            if checkpoint is not None and line_number % 512 == 0:
                checkpoint()
            try:
                # Plain numeric rows need no shell-style quoting or escapes.
                # Restrict the shortcut to shlex's exact ASCII whitespace.
                tokens = line.split() if _NUMERIC_ROW.fullmatch(line) else shlex.split(
                    line, comments=True, posix=True)
            except ValueError as exc:
                raise CubeFormatError(f"第 {line_number} 行引号格式无效") from exc
            if not tokens:
                continue
            command = tokens[0]
            if command.startswith("LUT_1D"):
                raise CubeFormatError("暂不支持 1D 或 1D+3D 组合 LUT")
            if command in {"TITLE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX"}:
                if rows:
                    raise CubeFormatError(f"第 {line_number} 行：表格数据后不能再出现头信息")
                if command in seen:
                    raise CubeFormatError(f"第 {line_number} 行：{command} 重复")
                seen.add(command)
                if command == "TITLE":
                    if len(tokens) != 2:
                        raise CubeFormatError(f"第 {line_number} 行 TITLE 必须是一个带引号的标题")
                    title = tokens[1]
                elif command == "LUT_3D_SIZE":
                    if len(tokens) != 2 or not tokens[1].isascii() or not tokens[1].isdigit():
                        raise CubeFormatError(f"第 {line_number} 行 LUT_3D_SIZE 必须是整数")
                    size = int(tokens[1])
                    if not 2 <= size <= 64:
                        raise CubeFormatError("LUT_3D_SIZE 必须为 2 到 64")
                elif command == "DOMAIN_MIN":
                    domain_min = _triplet(tokens[1:], line_number)
                elif command == "DOMAIN_MAX":
                    domain_max = _triplet(tokens[1:], line_number)
                continue
            if size is None:
                raise CubeFormatError(f"第 {line_number} 行：数据前缺少 LUT_3D_SIZE，或包含未知指令")
            rows.append(_triplet(tokens, line_number))
            if len(rows) > size**3:
                raise CubeFormatError("LUT 表格包含多余数据")
    if size is None:
        raise CubeFormatError("缺少 LUT_3D_SIZE")
    if len(rows) != size**3:
        raise CubeFormatError(f"LUT 表格不完整：需要 {size**3} 行，实际 {len(rows)} 行")
    low = np.asarray(domain_min, dtype=np.float32)
    high = np.asarray(domain_max, dtype=np.float32)
    if not np.all(high > low):
        raise CubeFormatError("DOMAIN_MAX 每个通道都必须大于 DOMAIN_MIN")
    # Check after conversion as very close decimals can collapse in float32.
    with np.errstate(over="ignore", invalid="ignore"):
        span = high - low
    if not np.all(np.isfinite(span)) or not np.all(span > 0):
        raise CubeFormatError("LUT DOMAIN 范围不能以 float32 稳定表示")
    table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    for array in (low, high, table):
        array.setflags(write=False)
    return CubeLUT(size, low, high, table, title)


def apply_cube(rgb_display_float32: np.ndarray, lut: CubeLUT, amount: float = 100.0) -> np.ndarray:
    """Apply a 3D LUT with trilinear interpolation to an (..., 3) sRGB array.

    Coordinates outside DOMAIN are clamped. Output values are not clipped:
    the caller owns final display/export gamut clipping. Amount 0 returns an
    independent float32 copy; no input or LUT array is mutated.
    """
    if not isinstance(lut, CubeLUT) or lut.colour_space != "sRGB":
        raise ValueError("仅支持由 load_cube 读取的 sRGB 3D LUT")
    if isinstance(amount, (bool, np.bool_)):
        raise ValueError("LUT 强度必须为 0 到 100 的有限数值")
    try:
        strength = float(amount)
    except (TypeError, ValueError) as exc:
        raise ValueError("LUT 强度必须为 0 到 100 的有限数值") from exc
    if not math.isfinite(strength) or not 0 <= strength <= 100:
        raise ValueError("LUT 强度必须为 0 到 100 的有限数值")
    rgb = np.asarray(rgb_display_float32, dtype=np.float32)
    if rgb.ndim < 1 or rgb.shape[-1] != 3:
        raise ValueError("LUT 输入最后一维必须为 RGB 三通道")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("LUT 输入不能包含 NaN 或无限数值")
    if strength == 0 or rgb.size == 0:
        return rgb.copy()
    from . import gpu
    if gpu.enabled() and rgb.size >= 65536*3:
        try:
            return gpu.cube(rgb, lut, strength)
        except Exception as error:
            gpu.failed(error)
    # Always allocate C order: reshaping an empty_like of a strided/Fortran
    # input can produce a detached copy and leave the actual result unwritten.
    result = np.empty(rgb.shape, dtype=np.float32)
    flat = rgb.reshape(-1, 3)
    out = result.reshape(-1, 3)
    # A bounded chunk avoids eight full-resolution RGB corner buffers.
    for start in range(0, len(flat), 131072):
        source = flat[start : start + 131072]
        coordinates = np.clip((source - lut.domain_min) / (lut.domain_max - lut.domain_min), 0.0, 1.0) * (lut.size - 1)
        lo = np.floor(coordinates).astype(np.intp)
        hi = np.minimum(lo + 1, lut.size - 1)
        fraction = coordinates - lo
        transformed = np.zeros_like(source)
        for blue in (0, 1):
            b_index = hi[:, 2] if blue else lo[:, 2]
            b_weight = fraction[:, 2] if blue else 1.0 - fraction[:, 2]
            for green in (0, 1):
                g_index = hi[:, 1] if green else lo[:, 1]
                g_weight = fraction[:, 1] if green else 1.0 - fraction[:, 1]
                for red in (0, 1):
                    r_index = hi[:, 0] if red else lo[:, 0]
                    r_weight = fraction[:, 0] if red else 1.0 - fraction[:, 0]
                    weight = (b_weight * g_weight * r_weight).astype(np.float32)
                    transformed += lut.values[b_index, g_index, r_index] * weight[:, None]
        mix = np.float32(strength / 100.0)
        out[start : start + len(source)] = source * (1.0 - mix) + transformed * mix
    return result


# These are parameter deltas. "自然" explicitly means reset to engine defaults
# at the UI layer; applying {} alone must not be presented as a reset.
PRESETS: dict[str, dict[str, float]] = {
    "自然": {},
    "清透人像": {"exposure": 0.15, "contrast": -5.0, "saturation": -4.0, "vibrance": 6.0},
    "暖阳": {"exposure": 0.1, "temperature": 12.0, "contrast": -3.0, "saturation": 6.0},
    "冷调街景": {"temperature": -14.0, "contrast": 12.0, "saturation": -12.0},
    "黑白": {"saturation": -100.0},
}
