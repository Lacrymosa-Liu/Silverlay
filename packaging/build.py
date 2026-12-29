
"""Build source and Windows setup archives from a clean checkout or source ZIP.

No network access. The setup ZIP contains the two MinGW-w64 outputs alongside
their sources. Only named files are admitted. Local runtime files, credentials
and generated test projects are never discovered by recursively copying a tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.8.0-beta.1"
PREFIX = f"Silverlay-{VERSION}"
FIXED_TIME = (2026, 12, 27, 0, 0, 0)
INFO = "SILVERLAY-BUILD.json"
SUMS = "SHA256SUMS.txt"
CPU = "app/qingying/_pixels/silverlay-pixels.dll"
NATIVE = {"Silverlay.exe", CPU, CPU + ".sha256"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def validate(name: str) -> str:
    path = PurePosixPath(name)
    if (not path.parts or str(path) != name or path.is_absolute() or ".." in path.parts
            or re.search(r'[<>:"\\|?*\x00-\x1f]', name)
            or any(part.endswith((" ", ".")) for part in path.parts)
            or any(part.casefold() in {".git", ".env", "runtime", ".install-cache", ".venv",
                                       "reference", ".pytest_cache", "__pycache__"} for part in path.parts)
            or name.lower().endswith((".pem", ".key", ".pfx", ".qystudio", ".qingying.json",
                                      ".cr3", ".raf", ".xmp", ".log", ".whl", ".pyc"))):
        raise ValueError(f"Unexpected release path {name!r}")
    return name


def source():
    """Use the committed bytes, or validate the original source-archive manifest."""
    if (ROOT / ".git").exists():
        if git("status", "--porcelain", "--untracked-files=normal").strip():
            raise RuntimeError("Build in a clean checkout. Put the output folder outside the checkout.")
        revision = git("rev-parse", "HEAD").decode().strip()
        if git("rev-list", "--count", revision).strip() == b"0":
            raise RuntimeError("No source commit")
        files = {}
        for record in git("ls-tree", "-rz", "--full-tree", revision).split(b"\0"):
            if not record:
                continue
            meta, raw = record.split(b"\t", 1)
            mode, kind, _ = meta.split()
            path = validate(raw.decode("utf-8"))
            if kind != b"blob" or mode not in (b"100644", b"100755") or path in NATIVE | {INFO, SUMS}:
                raise RuntimeError(f"Unexpected entry {path}")
            files[path] = digest((ROOT / path).read_bytes())
    else:
        info = json.loads((ROOT / INFO).read_text(encoding="utf-8"))
        if info["variant"] != "source" or info["version"] != VERSION:
            raise ValueError("Rebuild from the source ZIP, not an installed directory")
        revision = info["revision"]
        files = {}
        for line in (ROOT / SUMS).read_text(encoding="utf-8").splitlines():
            checked, name = line.split("  ", 1)
            path = validate(name)
            f = ROOT / path
            if f.is_symlink() or not f.resolve().is_relative_to(ROOT) or digest(f.read_bytes()) != checked:
                raise ValueError(f"Modified source file {name}")
            if path != INFO:
                files[path] = checked
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ValueError("Unexpected source revision")
    for required in ("LICENSE", "THIRD_PARTY_NOTICES.md", "Install.cmd", "app/main.py",
                     "app/tools/build_windows_runtime.py", "app/native/pixels.c", "app/windows/launcher.c"):
        if required not in files:
            raise ValueError(f"Missing {required}")
    return revision, files


def build_native(out: Path, cc: str, windres: str) -> dict[str, bytes]:
    launcher = out / "Silverlay.exe"
    lib = out / "_pixels"
    subprocess.run([sys.executable, str(ROOT / "app/windows/build_launcher.py"),
                    "--cc", cc, "--windres", windres, "--out", str(launcher)], check=True)
    subprocess.run([sys.executable, str(ROOT / "app/tools/build_pixels.py"),
                    "--cc", cc, "--target", "win64", "--out", str(lib)], check=True)
    extras = {"Silverlay.exe": launcher.read_bytes(), CPU: (lib / "silverlay-pixels.dll").read_bytes()}
    extras[CPU + ".sha256"] = (digest(extras[CPU]) + "\n").encode("ascii")
    return extras


def manifest(files):
    return "".join(f"{files[f]}  {f}\n" for f in sorted(files)).encode("utf-8")


def pack(out: Path, revision: str, files: dict, extra: dict):
    variant = "Windows-x64-Setup" if extra else "source"
    target = out / f"{PREFIX}-{variant}.zip"
    if target.exists():
        raise FileExistsError(target)
    contents = dict(extra)
    contents[INFO] = (json.dumps(dict(version=VERSION, variant=variant, revision=revision),
                                 indent=2, sort_keys=True) + "\n").encode()
    sums = {**files, **{k: digest(v) for k, v in contents.items()}}
    contents[SUMS] = manifest(sums)
    seen = set()
    with ZipFile(target, "x") as z:
        for name in sorted(set(sums) | {SUMS}):
            key = unicodedata.normalize("NFC", validate(name)).casefold()
            if key in seen:
                raise ValueError(f"Duplicate path {name}")
            seen.add(key)
            data = contents[name] if name in contents else (ROOT / name).read_bytes()
            if name != SUMS and digest(data) != sums[name]:
                raise ValueError(f"Input changed during packing {name}")
            item = ZipInfo("Silverlay/" + name, FIXED_TIME)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, data, ZIP_DEFLATED, compresslevel=7)
    with ZipFile(target) as z:
        if z.read("Silverlay/" + SUMS) != manifest(sums):
            raise RuntimeError("Corrupt package manifest")
        for name, value in sums.items():
            if digest(z.read("Silverlay/" + name)) != value:
                raise RuntimeError(f"Corrupt archive member {name}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--cc", default="x86_64-w64-mingw32-gcc")
    parser.add_argument("--windres", default="x86_64-w64-mingw32-windres")
    opts = parser.parse_args()
    out = opts.out.resolve()
    if out.is_relative_to(ROOT) or (out.exists() and any(out.iterdir())):
        parser.error("Use a new or empty folder outside the source tree")
    revision, files = source()
    out.mkdir(exist_ok=True, parents=True)
    outputs = [pack(out, revision, files, {})]
    if not opts.source_only:
        with TemporaryDirectory(dir=out) as scratch:
            extras = build_native(Path(scratch), opts.cc, opts.windres)
            outputs.append(pack(out, revision, files, extras))
    checks = manifest({f.name: digest(f.read_bytes()) for f in outputs})
    (out / SUMS).write_bytes(checks)
    print(checks.decode(), end="")


if __name__ == "__main__":
    main()
