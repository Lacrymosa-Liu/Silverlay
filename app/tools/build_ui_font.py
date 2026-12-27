"""Rebuild the redistributable UI font. Developer-only dependency: fontTools.

Read the source from a local Noto Sans CJK collection. No assets are downloaded.
The shipped OFL.txt must stay next to the subset.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

APP=Path(__file__).resolve().parents[1]
ASSETS=APP/"qingying"/"assets"/"fonts"
COLLECTION=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
SOURCE_SHA="b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"
FAMILY="Silverlay Sans SC"
POSTSCRIPT="SilverlaySansSC-Regular"
# Latin, Greek, Cyrillic, combining accents, punctuation, arrows, math, CJK
# punctuation, kana, CJK Unified Ideographs (including Extension A) and forms.
RANGES=((0x20,0x024f),(0x0300,0x052f),(0x1e00,0x1eff),(0x2000,0x27ff),
        (0x2e80,0x4dbf),(0x4e00,0x9fff),(0xf900,0xfaff),(0xfe10,0xffef))


def build(collection: Path,destination: Path):
    import fontTools
    from fontTools import subset
    from fontTools.ttLib import TTFont

    source=collection.read_bytes()
    if sha256(source).hexdigest()!=SOURCE_SHA:
        raise ValueError("Expected the documented Noto Sans CJK 2.004 collection")
    font=TTFont(BytesIO(source),fontNumber=2,recalcTimestamp=False)
    if font["name"].getBestFamilyName()!="Noto Sans CJK SC":
        raise ValueError("Missing Simplified Chinese face")
    # The monitor menu uses a small triangle. Reuse the full-sized triangle
    # in this face, which lacks U+25BE. Do not alter any glyph contours.
    for table in font["cmap"].tables:
        if table.isUnicode() and 0x25bc in table.cmap:
            table.cmap.setdefault(0x25be,table.cmap[0x25bc])
    keep={cp for cp in font.getBestCmap() if any(lo<=cp<=hi for lo,hi in RANGES)}
    options=subset.Options()
    options.name_IDs=["*"]
    options.name_languages=["*"]
    options.layout_features=["kern","liga","clig","ccmp","mark","mkmk"]
    options.drop_tables+=["BASE","VORG","vhea","vmtx"]
    options.notdef_outline=True
    options.recalc_timestamp=False
    sub=subset.Subsetter(options=options)
    sub.populate(unicodes=keep)
    sub.subset(font)

    names=font["name"]
    replacements={1:FAMILY,3:"2.004;Silverlay;"+POSTSCRIPT,4:FAMILY,6:POSTSCRIPT,16:FAMILY}
    for record in list(names.names):
        if record.nameID in replacements:
            names.setName(replacements[record.nameID],record.nameID,
                          record.platformID,record.platEncID,record.langID)
    cff=font["CFF "].cff
    cff.fontNames[0]=POSTSCRIPT
    top=cff.topDictIndex[0]
    top.FullName=top.FamilyName=FAMILY
    for i,fd in enumerate(top.FDArray):
        if hasattr(fd,"FontName"):
            fd.FontName=POSTSCRIPT+"-FD"+str(i)
    result=BytesIO()
    font.save(result)
    encoded=result.getvalue()
    check=TTFont(BytesIO(encoded))
    if set(check.getBestCmap())!=keep or check["name"].getBestFamilyName()!=FAMILY:
        raise RuntimeError("Font coverage or name mismatch")
    project={ord(c) for p in (APP/"main.py",*(APP/"qingying").rglob("*.py"))
             for c in p.read_text(encoding="utf-8") if c.isprintable()}
    if missing:=project-keep:
        raise RuntimeError("Missing UI glyphs: "+"".join(map(chr,sorted(missing))))
    record=dict(source=collection.name,source_sha256=SOURCE_SHA,
                upstream="https://github.com/notofonts/noto-cjk",family="Noto Sans CJK SC",
                version="2.004",distribution="Debian fonts-noto-cjk 1:20240730+repack1-1",
                index=2,license="OFL-1.1",fonttools=fontTools.version,
                output=POSTSCRIPT+".otf",output_family=FAMILY,
                output_sha256=sha256(encoded).hexdigest(),bytes=len(encoded),
                supported_codepoints=len(keep),cjk_unified=sum(0x4e00<=cp<=0x9fff for cp in keep))
    destination.mkdir(parents=True,exist_ok=True)
    license_text=(ASSETS/"OFL.txt").read_bytes()
    if (destination/"OFL.txt").resolve()!=(ASSETS/"OFL.txt").resolve():
        (destination/"OFL.txt").write_bytes(license_text)
    (destination/record["output"]).write_bytes(encoded)
    (destination/"source.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection",type=Path,default=COLLECTION)
    parser.add_argument("--output",type=Path,default=ASSETS)
    args=parser.parse_args()
    build(args.collection,args.output)
