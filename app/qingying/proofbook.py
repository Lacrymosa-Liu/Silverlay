"""Offline client proofs and local reconciliation of returned selections.

Nothing in a returned file is a path, command or application setting. The
private ledger identifies each reviewed photo by content and local path digest.
This module makes no HTTP requests and never writes to a caller's source file.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass,replace
from datetime import datetime,timezone
from pathlib import Path
import base64,hashlib,io,json,os,re,tempfile,uuid

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from . import batch,catalog,engine,photo_io,recipe

MAX_PHOTOS=500
MAX_RETURN=2*1024**2
MAX_BOOK=192*1024**2
ASSETS=Path(__file__).with_name("assets")
ID=re.compile("[a-f0-9]{32}")
DIGEST=re.compile("[a-f0-9]{64}")


def _plain(value,limit):
    if not isinstance(value,str) or len(value)>limit:
        raise ValueError(f"文字应在 {limit} 字以内")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069\ud800-\udfff]",value):
        raise ValueError("文字含无效控制符")
    return " ".join(value.split())


def _check(cancel):
    if cancel():
        raise engine.RenderCancelled("已取消")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8",errors="surrogatepass")).hexdigest()


def _location(path):
    return _digest(os.path.normcase(os.path.abspath(path)))


def _settings(pair):
    p,s=pair
    return _digest(catalog.signature((recipe.validate_params(p),recipe.validate_portrait_state(s))))


def _safe_json(data):
    return json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace(
        "<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026").replace(
        "\u2028",r"\u2028").replace("\u2029",r"\u2029").encode("utf8")


@dataclass(frozen=True)
class Options:
    title: str="选片校样"
    edge: int=1280
    watermark: str=""

    def checked(self):
        if type(self.edge) is not int or self.edge not in (800,960,1280,1600):
            raise ValueError("校样长边可选 800、960、1280 或 1600 像素")
        title=_plain(self.title,48)
        if not title:
            raise ValueError("请填写选片册标题")
        return replace(self,title=title,watermark=_plain(self.watermark,32))


def _stamp(image,text):
    if not text:
        return
    width,height=image.size
    size=max(10,min(33,round(min(width,height)*.038)))
    draw=ImageDraw.Draw(image,"RGBA")
    while True:
        face=ImageFont.truetype(str(ASSETS/"fonts"/"SilverlaySansSC-Regular.otf"),size)
        left,top,right,bottom=draw.textbbox((0,0),text,font=face)
        if right-left < width*.88 and bottom-top < height*.5:
            break
        if size<=9:
            raise ValueError("文字水印无法完整放入小图，请缩短文字或调整构图")
        size-=1
    pad=min(round(min(width,height)*.04),size)
    draw.text((width-pad-right,height-pad-bottom),text,font=face,fill=(255,255,255,176),
              stroke_width=max(1,size//20),stroke_fill=(0,0,0,84))


def preview(item,options,cancel=lambda:False):
    """One sRGB rendering, flattened to white and stripped of source metadata."""
    _check(cancel)
    doc=batch._open(item,False)
    _check(cancel)
    work=engine.prepare_preview(doc,options.edge)
    rgb,alpha=engine.render_with_alpha(work,item.params,portrait_state=item.state,cancel_check=cancel)
    rgb,_=photo_io.resize_export(rgb,alpha,options.edge,True)
    image=Image.fromarray(np.uint8(np.rint(np.clip(rgb,0.,1.)*255)))
    _stamp(image,options.watermark)
    _check(cancel)
    stream=io.BytesIO()
    image.save(stream,format="JPEG",quality=88,subsampling=0,icc_profile=engine.SRGB_ICC)
    return stream.getvalue(),doc.source_hash


@dataclass(frozen=True)
class Proof:
    id:str
    path:Path
    size:int
    photos:tuple


def publish(path,home,items,options=Options(),*,cancel=lambda:False,progress=lambda n:None):
    """Stream a standalone HTML without holding a whole shoot in memory."""
    options=options.checked()
    path=Path(path).expanduser()
    if path.suffix.lower()!=".html" or path.is_symlink() or path.exists():
        raise ValueError("请使用新的 .html 文件名，已有文件将保留")
    if not 1<=len(items)<=MAX_PHOTOS or len({i.path for i in items})!=len(items):
        raise ValueError(f"一次可制作 1 至 {MAX_PHOTOS} 张不重复的校样")
    catalog.protect_sources(path,{i.path for i in items})
    tid=uuid.uuid4().hex
    ledger=Path(home)/"Proofs"/(tid+".json")
    template=(ASSETS/"proof.html").read_bytes()
    marker=b"<!--PROOF-->"
    if template.count(marker)!=1:
        raise ValueError("选片册模板不完整")
    head,end=template.split(marker)
    meta={"version":1,"id":tid,"title":options.title}
    entries=[]
    saved=False
    temp=None
    published=False
    try:
        _check(cancel)
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile("wb",dir=path.parent,prefix=".sl-",suffix=".tmp",delete=False) as f:
            temp=Path(f.name)
            f.write(head)
            f.write(_safe_json(meta)[:-1]+b',"photos":[')
            for n,item in enumerate(items,1):
                _check(cancel)
                try:
                    data,digest=preview(item,options,cancel)
                except engine.RenderCancelled:
                    raise
                except Exception as exc:
                    raise ValueError(f"第 {n} 张校样未完成，{Path(item.path).name}  {exc}") from exc
                if n>1:
                    f.write(b",")
                f.write(b'{"number":'+str(n).encode()+b',"image":"data:image/jpeg;base64,')
                f.write(base64.b64encode(data))
                f.write(b'"}')
                if f.tell()+len(end)+2>MAX_BOOK:
                    raise ValueError("单份选片册超过 192 MiB，请减少照片或降低长边")
                entries.append({"source":digest,"location":_location(item.path),
                                "edit":_settings((item.params,item.state))})
                progress(n)
            f.write(b"]}")
            f.write(end)
            size=f.tell()
            f.flush()
            os.fsync(f.fileno())
        _check(cancel)
        catalog.atomic_json(ledger,{**meta,"format":"silverlay-proof-local",
                  "created":datetime.now(timezone.utc).isoformat(),"photos":entries},replace=False)
        saved=True
        _check(cancel)
        if os.name=="nt":
            os.rename(temp,path)
        else:
            os.link(temp,path)
        published=True
        return Proof(tid,path,size,tuple(entries))
    finally:
        if temp:
            temp.unlink(missing_ok=True)
        if saved and not published:
            ledger.unlink(missing_ok=True)


def read_selection(path,home):
    value=catalog.read_json(path,max_size=MAX_RETURN)
    if not (isinstance(value,dict) and set(value)=={"format","version","id","selected"}
            and value["format"]=="silverlay-picks" and type(value["version"]) is int
            and value["version"]==1 and isinstance(value["id"],str) and ID.fullmatch(value["id"])):
        raise ValueError("无法识别回传选片格式")
    ledger=Path(home)/"Proofs"/(value["id"]+".json")
    if ledger.is_symlink() or not ledger.is_file():
        raise ValueError("本机没有对应的校样记录，请在制作选片册的工作目录读取回传文件")
    book=catalog.read_json(ledger,max_size=MAX_RETURN)
    if not (isinstance(book,dict) and book.get("format")=="silverlay-proof-local"
            and type(book.get("version")) is int and book["version"]==1
            and book.get("id")==value["id"] and isinstance(book.get("photos"),list)
            and 1<=len(book["photos"])<=MAX_PHOTOS):
        raise ValueError("本机校样记录不完整")
    _plain(book.get("title"),48)
    for entry in book["photos"]:
        if not (isinstance(entry,dict) and set(entry)=={"source","location","edit"}
                and all(isinstance(v,str) and DIGEST.fullmatch(v) for v in entry.values())):
            raise ValueError("本机校样文件摘要无效")
    rows=value["selected"]
    if not isinstance(rows,list) or not 1<=len(rows)<=len(book["photos"]):
        raise ValueError("客户回传文件缺少有效的入选照片")
    choices={}
    for row in rows:
        if (not isinstance(row,dict) or set(row)!={"number","note"} or type(row["number"]) is not int
                or not 1<=row["number"]<=len(book["photos"]) or row["number"] in choices):
            raise ValueError("客户回传文件含无效或重复编号")
        choices[row["number"]]=_plain(row["note"],240)
    return book,dict(sorted(choices.items()))


def _stamp_file(path):
    stat=Path(path).stat()
    return stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev


@dataclass(frozen=True)
class Entry:
    number:int
    note:str
    path:str=""
    digest:str=""
    stamp:tuple=()
    moved:bool=False
    modified:bool=False
    error:str=""


@dataclass(frozen=True)
class Reply:
    id:str
    title:str
    count:int
    rows:tuple[Entry,...]


def reconcile(path,home,records,snapshots,*,cancel=lambda:False,progress=lambda n:None):
    """Resolve only inside the current project. Never follow a returned path."""
    _check(cancel)
    book,choices=read_selection(path,home)
    locations={_location(k):k for k in records}
    matched=defaultdict(list)
    # Never pair by stem, order or a thumbnail when the original has moved.
    unknown=[]
    for source,info in records.items():
        if info.get("sha256"):
            matched[info["sha256"]].append(source)
        else:
            unknown.append(source)
    if any(book["photos"][n-1]["location"] not in locations for n in choices):
        for source in unknown:
            _check(cancel)
            try:
                matched[engine.hash_file(source)].append(source)
            except OSError:
                continue
    results=[]
    seen=defaultdict(list)
    for n,note in choices.items():
        _check(cancel)
        expected=book["photos"][n-1]
        original=expected["source"]
        target=locations.get(expected["location"])
        moved=target is None
        candidates=matched[original]
        if not target and len(candidates)==1:
            target=candidates[0]
        if not target:
            reason="项目无匹配原片" if not candidates else "有多份相同原片，无法确定"
            row=Entry(n,note,error=reason)
        else:
            try:
                token=_stamp_file(target)
                actual=engine.hash_file(target)
                if (actual!=original or token!=_stamp_file(target)
                        or records[target].get("sha256") not in ("",None,actual)):
                    raise ValueError("原片内容已变化")
                snapshot=snapshots.get(target)
                if not snapshot:
                    snapshot=recipe.default_params(),recipe.validate_portrait_state(None)
                changed=expected["edit"]!=_settings(snapshot)
                row=Entry(n,note,target,actual,token,moved,changed)
                seen[target].append(len(results))
            except (OSError,ValueError) as exc:
                row=Entry(n,note,error="原片不可读" if isinstance(exc,OSError) else str(exc))
        results.append(row)
        progress(len(results))
    for indices in seen.values():
        if len(indices)>1:
            for i in indices:
                results[i]=Entry(results[i].number,results[i].note,error="多个编号指向同一照片，已跳过")
    _check(cancel)
    return Reply(book["id"],book["title"],len(book["photos"]),tuple(results))


def changes(reply,select,records,*,flag=False,notes=True):
    """Compute, validate and return a complete patch before editing any record."""
    wanted=set(select)
    if not wanted or not wanted.issubset({r.number for r in reply.rows}):
        raise ValueError("请勾选回传中的有效照片")
    target={}
    for row in reply.rows:
        if row.number not in wanted:
            continue
        if row.error or row.path not in records or row.path in target:
            raise ValueError(f"编号 {row.number:03d} 尚未可靠匹配")
        current=records[row.path]
        try:
            valid=row.stamp==_stamp_file(row.path)
        except OSError:
            valid=False
        if not valid or current.get("sha256") not in ("",None,row.digest):
            raise ValueError("照片在核对后已变更，请重新导入客户选择")
        data=dict(current)
        if flag:
            data["flag"]="keep"
        if notes and row.note:
            line=f"〔选片 {reply.id[:8]} · {row.number:03d}〕{row.note}"
            if line not in data["note"].splitlines():
                data["note"]=data["note"]+("\n" if data["note"] else "")+line
            if len(data["note"])>2000:
                raise ValueError(f"编号 {row.number:03d} 的照片备注已超限，可取消追加备注后再导入")
        target[row.path]=catalog.check_info(data)
    return target
