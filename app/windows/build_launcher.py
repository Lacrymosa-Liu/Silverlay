"""Compile the native x64 launcher with MinGW-w64. No external Python modules."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="x86_64-w64-mingw32-gcc")
    parser.add_argument("--windres", default="x86_64-w64-mingw32-windres")
    parser.add_argument("--out", type=Path, required=True, help="Destination Silverlay.exe")
    options = parser.parse_args()
    cc, windres = shutil.which(options.cc), shutil.which(options.windres)
    if not cc or not windres:
        parser.error("MinGW-w64 is required. Pass --cc / --windres or add them to PATH.")
    output = options.out.resolve()
    if output.name.lower() != "silverlay.exe":
        parser.error("--out must name Silverlay.exe")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        obj = Path(directory) / "launcher.o"
        exe = Path(directory) / "Silverlay.exe"
        subprocess.run([windres, "--preprocessor", cc, "--preprocessor-arg=-E",
                        "--preprocessor-arg=-xc", "--preprocessor-arg=-DRC_INVOKED",
                        "-i", "launcher.rc", "-O", "coff", "-o", obj], cwd=root, check=True)
        subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Os", "-s",
                        "-DUNICODE", "-D_UNICODE", "-municode", "-mwindows",
                        "-finput-charset=UTF-8", "-Wl,--no-insert-timestamp",
                        "-Wl,--dynamicbase,--high-entropy-va,--nxcompat", "-static-libgcc",
                        "-o", exe, "launcher.c", obj, "-lshell32", "-luser32"], cwd=root, check=True)
        exe.replace(output)
    print(output)


if __name__ == "__main__":
    main()
