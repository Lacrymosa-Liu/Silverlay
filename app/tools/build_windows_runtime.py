"""Prepare an isolated Python 3.12 x64 directory next to Silverlay's app/.

The maintainer tool needs standard Python only. It downloads the exact official
embeddable package, pinned wheels (including platform-specific dependencies)
and Qt license texts, verifies their checksums, and installs no system packages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile


LOCK = Path(__file__).with_name("runtime-win-amd64.json")
DLL_REGISTRATION = '''"""Portable Windows build. Make app-local VC runtime DLLs visible to extensions."""
import os
import sys

# These binaries are already part of the matching PySide6 community wheel.
# Do not alter PATH, load a user site, or rely on the working directory.
_qy_dll_handles = []
for _name in ("PySide6", "pywin32_system32"):
    _path = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", _name)
    if os.path.isdir(_path):
        _qy_dll_handles.append(os.add_dll_directory(_path))

# The Wine-only compatibility check must precede even a direct import of rawpy.
_compat_module = os.path.join(os.path.dirname(sys.executable), "..", "app", "qingying", "windows_compat.py")
if os.path.isfile(_compat_module):
    from qingying.windows_compat import ensure_native_openmp
    ensure_native_openmp()
'''


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obtain(cache: Path, section: str, entry: dict, offline: bool) -> Path:
    folder = cache / section
    folder.mkdir(exist_ok=True, parents=True)
    name, url = entry["filename"], entry["url"]
    location = urlparse(url)
    if (location.scheme != "https" or location.hostname not in
            {"www.python.org", "files.pythonhosted.org", "code.qt.io", "www.libraw.org"} or
            Path(name).name != name or "/" in name or "\\" in name):
        raise ValueError(f"Invalid runtime input {name}")
    path = folder / name
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        print(f"Downloading {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as work:
            temp = Path(work) / name
            with urlopen(url, timeout=180) as source, temp.open("xb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            if sha256(temp) != entry["sha256"]:
                raise ValueError(f"Unexpected download checksum for {name}")
            temp.rename(path)
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def unpack(archive: Path, runtime: Path, *, wheel: bool) -> list[str]:
    site = runtime / "Lib" / "site-packages"
    bases = {"purelib": site, "platlib": site, "data": runtime,
             "headers": runtime / "Include", "scripts": runtime / "Scripts"}
    notices = []
    with ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            if member.is_dir():
                continue
            item = PurePosixPath(member.filename)
            if item.is_absolute() or ".." in item.parts or "\\" in member.filename or ":" in member.filename:
                raise ValueError(f"Invalid archive member {item}")
            if wheel and item.parts[0].endswith(".data"):
                path = bases[item.parts[1]].joinpath(*item.parts[2:])
            else:
                path = (site if wheel else runtime).joinpath(*item.parts)
            path.parent.mkdir(exist_ok=True, parents=True)
            with zip_file.open(member) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            if (path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "THIRD_PARTY"))
                    or path.name == "METADATA" or "licenses" in item.parts):
                notices.append(path.relative_to(runtime).as_posix())
    return notices


def build(dest: Path, cache: Path, offline: bool = False):
    lock = json.loads(LOCK.read_text("utf-8"))
    if dest.exists():
        raise FileExistsError(f"Choose a new runtime directory to preserve the old one: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    embed = obtain(cache, "downloads", lock["runtime"], offline)
    serial = obtain(cache, "downloads", lock["wine_compat"], offline)
    wheels = [obtain(cache, "wheels", entry, offline) for entry in lock["wheels"]]
    licenses = [obtain(cache, "licenses", entry, offline) for entry in lock["licenses"]]
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        root = Path(work) / "runtime"
        root.mkdir()
        notices = {"CPython": unpack(embed, root, wheel=False)}
        for archive, entry in zip(wheels, lock["wheels"]):
            notices[entry["name"]] = unpack(archive, root, wheel=True)
        # Keep the official archive intact, including sources and licences.
        # Only this copy of libraw.dll is given the import name expected by
        # rawpy. The wheel's original OpenMP binary remains byte-for-byte intact.
        compat = root / "compat" / "libraw-0.22.2"
        compat.mkdir(parents=True)
        shutil.copyfile(serial, compat / serial.name)
        with ZipFile(serial) as archive:
            for filename in ("COPYRIGHT", "LICENSE.CDDL", "LICENSE.LGPL", "bin/libraw.dll"):
                target = compat / ("raw_r.dll" if filename == "bin/libraw.dll" else filename)
                target.write_bytes(archive.read("LibRaw-0.22.2/" + filename))
        if sha256(compat / "raw_r.dll") != lock["wine_compat"]["dll_sha256"]:
            raise ValueError("Unexpected compatibility DLL checksum")
        notices["LibRaw (Wine only)"] = [
            (compat / item).relative_to(root).as_posix()
            for item in ("COPYRIGHT", "LICENSE.CDDL", "LICENSE.LGPL", serial.name)
        ]
        (root / "python312._pth").write_text(
            "python312.zip\n.\nLib\\site-packages\n..\\app\nimport site\n",
            "ascii", newline="\r\n",
        )
        (root / "sitecustomize.py").write_text(DLL_REGISTRATION, "utf-8", newline="\r\n")
        (root / "licenses").mkdir()
        for source in licenses:
            shutil.copyfile(source, root / "licenses" / source.name)
        supplement = LOCK.with_name("runtime-third-party.txt")
        shutil.copyfile(supplement, root / "licenses" / supplement.name)
        for name in ("flatbuffers", "siphash24", "sounddevice", "PySide6_Essentials", "shiboken6"):
            notices[name].append("licenses/" + supplement.name)
        shutil.copyfile(LOCK, root / "runtime-win-amd64.json")
        (root / "licenses" / "index.json").write_text(
            json.dumps(notices, indent=2, ensure_ascii=False) + "\n", "utf-8")
        (root / "licenses" / "README.md").write_text(
            "# Silverlay · Windows runtime\n\n"
            "The original CPython license is in ../LICENSE.txt. Third-party package notices, "
            "copyrights and metadata remain with the installed files under ../Lib/site-packages/. "
            "Supplementary texts for Qt, Apache-2.0 and PortAudio are in runtime-third-party.txt. "
            "Use index.json to locate them and ../runtime-win-amd64.json to check versions, "
            "download sources and SHA-256 hashes. The original CPython path file is replaced "
            "for the portable layout. sitecustomize.py registers the bundled DLL directories.\n\n"
            "Wine only: ../compat/libraw-0.22.2 includes the unmodified LibRaw Win64 "
            "source and binary ZIP, copyright and licence texts. A byte-identical copy "
            "of bin/libraw.dll is named raw_r.dll for the rawpy extension. It is loaded "
            "only when Wine is detected. Native Windows uses rawpy's regular library.\n\n"
            "Qt for Python is used with dynamic Qt libraries. See the GPL and LGPL texts here "
            "and the binding metadata. The PyPI wheel's commercial-license reference does not "
            "grant a commercial license. Compatible replacement libraries may be used.\n\n"
            "* [Qt for Python 6.9.2 sources](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.9.2)\n"
            "* [Qt 6.9.2 source archives](https://download.qt.io/archive/qt/6.9/6.9.2/submodules/)\n"
            "* [Qt for Python third-party licenses](https://doc.qt.io/qtforpython-6/licenses.html)\n"
            "* [Qt third-party notices](https://doc.qt.io/qt-6/licensing.html)\n"
            "* [CPython 3.12.10](https://www.python.org/downloads/release/python-31210/)\n",
            "utf-8")
        root.rename(dest)
    print(f"Created {dest}, including {len(wheels)} pinned wheels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="New directory named runtime next to app")
    parser.add_argument("--cache", type=Path, required=True, help="Local download cache")
    parser.add_argument("--offline", action="store_true", help="Require all archives in the cache")
    args = parser.parse_args()
    build(args.dest.resolve(), args.cache.resolve(), args.offline)


if __name__ == "__main__":
    main()
