"""Interchange pick metadata with a proprietary camera RAW's XMP sidecar.

No sidecar is overwritten. External XMP is parsed only for top-level properties
of rdf:Description. Unknown labels, embedded metadata, settings from another
developer and notes never modify a photo or the project's recipes.
"""
from __future__ import annotations

from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import stat
import unicodedata
from xml.parsers import expat

from . import catalog,engine

XMP="http://ns.adobe.com/xap/1.0/"
RDF="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
CRS="http://ns.adobe.com/camera-raw-settings/1.0/"
SL="urn:silverlay:sidecar:1.0/"
LABELS=("","Red","Orange","Yellow","Green","Blue","Purple")
COLORS={name.casefold():i for i,name in enumerate(LABELS)}
for i,name in enumerate(catalog.LABELS[1:],1):
    COLORS[name]=COLORS[name+"色"]=i
RAW=frozenset(engine.RAW_EXTENSIONS-{".dng"})
MAX_BYTES=8*1024**2
_DESCRIPTION=RDF+" Description"
_GRAPH=RDF+" RDF"
_FIELDS={XMP+" Rating":"rating",XMP+" Label":"label",SL+" SourceSHA256":"digest",
         CRS+" RawFileName":"source"}


def _check(cancel):
    if cancel():
        raise engine.RenderCancelled("已取消")


def _fold(text):
    return unicodedata.normalize("NFC",text).casefold()


def _stat(s):
    return (s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns)


def _digest(path,cancel,limit=None):
    """Read only regular files, reject replacement even during a read."""
    before=path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("需要普通文件")
    if limit is not None and before.st_size>limit:
        raise ValueError("XMP 超出 8 MiB，已跳过")
    h=hashlib.sha256()
    data=bytearray()
    remaining=before.st_size
    with path.open("rb") as f:
        if _stat(os.fstat(f.fileno()))!=_stat(before):
            raise ValueError("读取期间文件已替换")
        while remaining:
            _check(cancel)
            part=f.read(min(remaining,1024*1024))
            if not part:
                raise ValueError("文件不完整")
            remaining-=len(part)
            h.update(part)
            if limit is not None:
                data.extend(part)
        if f.read(1) or _stat(before)!=_stat(os.fstat(f.fileno())):
            raise ValueError("读取期间文件有变化")
    if _stat(before)!=_stat(path.stat()):
        raise ValueError("读取期间文件有变化")
    return h.hexdigest(),data


@dataclass(frozen=True)
class Packet:
    rating: int|None=None
    label: str|None=None
    digest: str=""
    source: str=""

    @property
    def color(self):
        return COLORS.get((self.label or "").casefold()) if self.label is not None else None


def parse(data):
    """Accept RDF shorthand attributes and scalar element properties."""
    if not data or len(data)>MAX_BYTES:
        raise ValueError("XMP 为空或超过 8 MiB")
    fields={}
    stack=[]
    text=[]
    count=0
    depth=0
    def reject(*_):
        raise ValueError("XMP 含不支持的 XML 声明")
    def assign(key,value):
        value=value.strip()
        if len(value)>512 or (key in fields and value!=fields[key]):
            raise ValueError("XMP 字段过长或存在冲突")
        fields[key]=value
    def start(tag,attrs):
        nonlocal count,depth
        count+=1
        if count>100000 or len(stack)>=60 or len(attrs)>900:
            raise ValueError("XMP 结构过于复杂")
        if depth:
            raise ValueError("星级与色标需要简单文本")
        # Never use ratings of embedded previews, histories or alternate items.
        if tag==_DESCRIPTION and stack in ([_GRAPH],["adobe:ns:meta/ xmpmeta",_GRAPH],
                                          ["adobe:ns:meta/ xapmeta",_GRAPH]):
            stack.append(_DESCRIPTION)
            for name,key in _FIELDS.items():
                if name in attrs:
                    assign(key,attrs[name])
            return
        if tag in _FIELDS and stack and stack[-1]==_DESCRIPTION:
            depth=len(stack)+1
            text.clear()
        stack.append(tag if tag!=_DESCRIPTION else "")
    def end(tag):
        nonlocal depth
        if depth==len(stack):
            assign(_FIELDS[tag],"".join(text))
            depth=0
        stack.pop()
    def chars(value):
        if depth:
            text.append(value)
            if len(text)>1024 or len(value)>1024:
                raise ValueError("XMP 字段过长")
    parser=expat.ParserCreate(namespace_separator=" ")
    parser.StartDoctypeDeclHandler=reject
    parser.EntityDeclHandler=reject
    parser.ExternalEntityRefHandler=reject
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartElementHandler=start
    parser.EndElementHandler=end
    parser.CharacterDataHandler=chars
    try:
        parser.Parse(data,True)
    except (expat.ExpatError,LookupError) as error:
        raise ValueError("XMP 格式无法读取") from error
    rating=None
    if "rating" in fields:
        value=fields["rating"]
        if not re.fullmatch(r"[+-]?[0-9]{1,3}(?:\.0{1,12})?",value):
            raise ValueError("星级不是整数，请手动核对")
        number=float(value)
        if not math.isfinite(number) or number<-1 or number>5:
            raise ValueError("星级超出 −1 至 5 范围")
        rating=int(number)
    if "digest" in fields and not re.fullmatch("[0-9a-f]{64}",fields["digest"]):
        raise ValueError("XMP 的原片指纹不完整")
    if rating is None and "label" not in fields:
        raise ValueError("没有可读的星级或色标")
    return Packet(rating,fields.get("label"),fields.get("digest",""),fields.get("source",""))


@dataclass(frozen=True)
class Shot:
    path: str
    rating: int
    label: int
    flag: str
    digest: str=""
    unverified: bool=False
    stamp: tuple|None=None

    @classmethod
    def from_info(cls,path,info,*,unverified=False,stamp=None):
        row=catalog.check_info(info)
        return cls(str(path),row["rating"],row["label"],row["flag"],row["sha256"],unverified,stamp)

    def check(self):
        if self.unverified:
            raise ValueError(catalog.UNVERIFIED_SOURCE)
        source=Path(self.path)
        if not source.is_absolute() or source.suffix.lower() not in RAW:
            raise ValueError("仅处理独立 RAW，不改动内嵌数据")
        if not self.digest and self.stamp is not None and not catalog.matches_stamp(self.path,self.stamp):
            raise ValueError(catalog.UNVERIFIED_SOURCE)
        current=source.stat()
        if not stat.S_ISREG(current.st_mode):
            raise ValueError("原片不可用")
        return _stat(current)


@dataclass(frozen=True)
class Options:
    stars: bool=True
    colors: bool=True
    rejects: bool=False
    chinese: bool=False


def packet_for(shot,options):
    star=shot.rating if options.stars else None
    if options.rejects and shot.flag=="reject":
        star=-1
    label=None
    if options.colors:
        label=(catalog.LABELS if options.chinese else LABELS)[shot.label]
        if options.chinese and label:
            label+="色"
    return Packet(star,label)


def encode(packet,digest):
    # Only application-defined values enter these attributes. In particular
    # no input path, shooting location, remarks or develop settings are copied.
    if not re.fullmatch(r"[0-9a-f]{64}",digest):
        raise ValueError("缺少原片指纹")
    props=[]
    if packet.rating is not None:
        if type(packet.rating) is not int or not -1<=packet.rating<=5:
            raise ValueError("星级无效")
        props.append(f'xmp:Rating="{packet.rating}"')
    if packet.label is not None:
        if packet.label not in LABELS and packet.label not in tuple(n+"色" for n in catalog.LABELS[1:]):
            raise ValueError("色标名称无效")
        props.append(f'xmp:Label="{packet.label}"')
    if not props:
        raise ValueError("未选择写出字段")
    attrs=" ".join(props)
    xml=(f'<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
         '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
         f' <rdf:RDF xmlns:rdf="{RDF}">\n'
         f'  <rdf:Description rdf:about="" xmlns:xmp="{XMP}" xmlns:sl="{SL}"\n'
         f'   sl:SourceSHA256="{digest}" {attrs}/>\n'
         ' </rdf:RDF>\n</x:xmpmeta>\n<?xpacket end="w"?>\n')
    return xml.encode("utf-8")


@dataclass(frozen=True)
class Row:
    shot: Shot
    path: str=""
    data: Packet|None=None
    signature: str=""
    stamp: tuple=()
    error: str=""
    paired: bool=False

    def changes(self,options):
        p=self.data
        if self.error or p is None:
            return {}
        values={}
        if options.stars and p.rating is not None and p.rating>=0:
            values["rating"]=p.rating
        if options.rejects and p.rating==-1:
            values["flag"]="reject"
        if options.colors and p.color is not None:
            values["label"]=p.color
        return {key:value for key,value in values.items() if getattr(self.shot,key)!=value}


def sidecar_path(original,directory):
    return (directory or original.parent)/(original.stem+".xmp")


def _listing(folder,relevant,cancel):
    found=defaultdict(list)
    with os.scandir(folder) as files:
        for index,item in enumerate(files):
            if index%256==0:
                _check(cancel)
            name=Path(item.name)
            stem=_fold(name.stem)
            if stem in relevant:
                found[stem].append(name)
    return found


def inspect(shots,*,write=False,directory=None,cancel=lambda:False,progress=lambda i:None):
    """Resolve exact sidecars and ambiguous stems once, without changing data."""
    root=Path(directory).resolve(strict=True) if directory is not None else None
    if root is not None and not root.is_dir():
        raise ValueError("请选择 XMP 文件夹")
    if not shots or len(shots)>catalog.MAX_ITEMS:
        raise ValueError("请选择要处理的照片")
    needs=defaultdict(set)
    n=Counter()
    for shot in shots:
        path=Path(shot.path)
        if path.suffix.lower() not in RAW:
            continue
        stem=_fold(path.stem)
        needs[path.parent].add(stem)
        needs[root or path.parent].add(stem)
        n[_fold(str(sidecar_path(path,root)))]+=1
    indexes={}
    for folder,stems in needs.items():
        try:
            indexes[folder]=_listing(folder,stems,cancel)
        except OSError:
            indexes[folder]=None
    result=[]
    for i,shot in enumerate(shots,1):
        _check(cancel)
        path=Path(shot.path)
        try:
            stamp=shot.check()
            target=sidecar_path(path,root)
            folder=target.parent
            if indexes.get(folder) is None or indexes.get(path.parent) is None:
                raise ValueError("文件夹不可读")
            stem=_fold(path.stem)
            siblings=indexes[path.parent][stem]
            names=indexes[folder][stem]
            paired=any(x.suffix.lower() in (".jpg",".jpeg") for x in siblings)
            if n[_fold(str(target))]>1 or sum(x.suffix.lower() in RAW for x in siblings)>1:
                raise ValueError("同名 RAW 冲突，请分开处理")
            if root is not None and root!=path.parent and any(x.suffix.lower() in engine.SUPPORTED_EXTENSIONS for x in names):
                raise ValueError("目标目录有其他同名照片")
            sidecars=[x for x in names if x.suffix.lower()==".xmp"]
            if len(sidecars)>1:
                raise ValueError("存在多个同名 XMP")
            if write:
                if sidecars:
                    raise ValueError("已有 XMP，保留原文件")
                row=Row(shot,str(target),stamp=stamp,paired=paired)
            else:
                if not sidecars:
                    raise ValueError("未找到同名 XMP")
                sidecar=folder/sidecars[0]
                if sidecar.is_symlink():
                    raise ValueError("不读取链接的 XMP")
                signature,data=_digest(sidecar,cancel,MAX_BYTES)
                packet=parse(data)
                if packet.digest and shot.digest and packet.digest!=shot.digest:
                    raise ValueError("XMP 指纹与项目原片不符")
                if packet.source and _fold(packet.source)!=_fold(path.name):
                    raise ValueError("XMP 记录的是其他原片")
                row=Row(shot,str(sidecar),packet,signature,stamp,paired=paired)
        except (ValueError,OSError) as error:
            row=Row(shot,error="原片或目录不可读" if isinstance(error,OSError) else str(error))
        result.append(row)
        progress(i)
    return result


@dataclass(frozen=True)
class Transfer:
    path: str
    sidecar: str
    digest: str
    changes: dict


def _verify(row,cancel):
    if row.error:
        raise ValueError("无法确认的照片不能处理")
    if row.shot.check()!=row.stamp:
        raise ValueError("照片已更换，请重新核对")
    digest,_=_digest(Path(row.shot.path),cancel)
    if row.shot.digest and row.shot.digest!=digest:
        raise ValueError("原片内容与项目记录不符")
    if row.data and row.data.digest and row.data.digest!=digest:
        raise ValueError("XMP 指纹与原片不符")
    if row.shot.check()!=row.stamp:
        raise ValueError("核对期间原片有变化")
    return digest


def _create(path,content):
    # Exclusive creation is the only write operation in this module. Never
    # truncate another application's sidecar, including one created mid-review.
    with path.open("xb") as f:
        mine=_stat(os.fstat(f.fileno()))[:2]
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except OSError:
            f.close()
            try:
                if not path.is_symlink() and _stat(path.stat())[:2]==mine:
                    path.unlink()
            except OSError:
                pass
            raise


@dataclass(frozen=True)
class Result:
    completed: tuple[Transfer,...]
    errors: tuple[tuple[str,str],...]=()
    cancelled: bool=False


def transfer(rows,options,*,write=False,directory=None,cancel=lambda:False,progress=lambda i:None):
    """Check the exact selection once more before applying or writing.

    Read operations return a single transaction for the catalogue. For new
    files, report partial success explicitly if a removable drive disappears
    or the photographer cancels. Never remove successfully written sidecars.
    """
    rows=tuple(rows)
    if not rows or len({r.shot.path for r in rows})!=len(rows):
        raise ValueError("请选择互不重复的照片")
    if not (options.stars or options.colors or options.rejects):
        raise ValueError("请选择要交换的标记")
    refreshed=inspect([r.shot for r in rows],write=write,directory=directory,cancel=cancel)
    out=[]
    errors=[]
    for i,(row,current) in enumerate(zip(rows,refreshed,strict=True),1):
        name=Path(row.shot.path).name
        try:
            _check(cancel)
            if current!=row or current.error:
                raise ValueError(current.error or "照片或 XMP 已变化，请重新核对")
            digest=_verify(row,cancel)
            path=Path(row.path)
            if write:
                data=encode(packet_for(row.shot,options),digest)
                _check(cancel)
                _create(path,data)
                changes={}
            else:
                if path.is_symlink() or _digest(path,cancel,MAX_BYTES)[0]!=row.signature:
                    raise ValueError("选片标记已变化，请重新核对")
                changes=row.changes(options)
            out.append(Transfer(row.shot.path,row.path,digest,changes))
        except engine.RenderCancelled:
            if not write:
                raise
            return Result(tuple(out),tuple(errors),True)
        except (OSError,ValueError) as error:
            message=str(error)
            if not write:
                raise ValueError(f"{name}　{message}。本次没有写入项目。") from error
            errors.append((name,message))
        progress(i)
    if not write:
        _check(cancel)
    return Result(tuple(out),tuple(errors))


def metadata_transaction(result,records):
    """Build a complete catalogue edit and undo step without partial writes."""
    if result.cancelled or result.errors:
        raise ValueError("核对未完成，标记保持不变")
    keys=("rating","label","flag")
    before,after={},{}
    for row in result.completed:
        if row.path not in records:
            raise ValueError("图库已变化，请重新核对")
        original=records[row.path]
        if original.get("sha256") and original["sha256"]!=row.digest:
            raise ValueError("项目中的原片已变化，请重新核对")
        if not set(row.changes).issubset(keys):
            raise ValueError("选片标记包含未知项目")
        if any(original[k]!=v for k,v in row.changes.items()):
            before[row.path]={k:original[k] for k in keys}
            after[row.path]=catalog.check_info({**original,**row.changes,"sha256":row.digest})
    return after,(keys,before)
