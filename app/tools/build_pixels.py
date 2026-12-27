"""Build the optional portable CPU kernels. No downloads, package installs or JIT."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc",default=os.environ.get("CC","gcc"))
    parser.add_argument("--target",choices=("win64","linux"),default="win64" if os.name=="nt" else "linux")
    parser.add_argument("--out",type=Path,default=ROOT/"qingying"/"_pixels")
    args=parser.parse_args()
    triplet=subprocess.check_output([args.cc,"-dumpmachine"],text=True).strip()
    if args.target=="win64" and not triplet.startswith("x86_64-w64-mingw32"):
        parser.error("Win64 requires the x86_64-w64-mingw32 compiler")
    if args.target=="linux" and "linux" not in triplet:
        parser.error("Linux requires a native Linux GCC toolchain")
    flags=["-O3","-std=c11","-Wall","-Wextra","-Werror","-fno-math-errno",
           "-ffp-contract=off","-fvisibility=hidden","-shared","-s"]
    if args.target=="linux":
        flags+=["-fPIC","-Wl,-z,relro,-z,now"]
    else:
        # MinGW otherwise derives this value from the random staging path.
        # ASLR is still enabled when the DLL is loaded.
        flags+=["-Wl,--no-insert-timestamp,--dynamicbase,--high-entropy-va,--nxcompat",
                "-Wl,--image-base,0x1a5400000","-static-libgcc"]
    src=ROOT/"native"/"pixels.c"
    target=args.out.resolve()
    target.mkdir(parents=True,exist_ok=True)
    output=target/("silverlay-pixels.dll" if args.target=="win64" else "libsilverlay-pixels.so")
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        binary=Path(tmp)/output.name
        subprocess.run([args.cc,*flags,src,"-o",binary,"-lm"],check=True)
        digest=hashlib.sha256(binary.read_bytes()).hexdigest()
        os.replace(binary,output)
    output.with_suffix(output.suffix+".sha256").write_text(digest+"\n",encoding="ascii")
    print(triplet,output,digest)


if __name__=="__main__":
    main()
