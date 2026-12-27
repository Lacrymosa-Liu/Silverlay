"""A portable, pixel-free studio catalogue. No application state in photo folders.

The on-disk snapshot keeps explicit selections, metadata, current edits and a
bounded delta history. All reads are validated before the caller swaps projects.
Local backups and user saves use the same atomic writer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from . import engine, recipe

LIMIT = 192 * 1024 * 1024
MAX_ITEMS = 25000
SAVED_STEPS = 20
LABELS = ("","红","橙","黄","绿","蓝","紫")
SWATCHES = ("#656770","#FA604F","#F2984B","#E7C056","#54C396","#579DF7","#AC7BF5")
FLAGS = ("none","keep","reject")
UNVERIFIED_SOURCE = "原片缺少内容指纹，请在图库逐张核对并重新关联"


def _canonical(path):
    return str(Path(path).expanduser().resolve())


def file_stamp(info):
    """Cheap replacement detector, never a substitute for a known SHA-256."""
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


def matches_stamp(path,stamp):
    if stamp is None:
        return True
    try:
        return file_stamp(os.stat(path))==stamp
    except OSError:
        return False


def discover(paths, *, recursive=False, existing=(), stamps=None):
    """Stable selection order. Do not traverse symlinked folders recursively."""
    known = {os.path.normcase(_canonical(p)) for p in existing}
    good, issues = [], []
    def include(item):
        if item.suffix.lower() not in engine.SUPPORTED_EXTENSIONS:
            issues.append((str(item),"格式不支持"))
            return
        try:
            info=item.stat()
            if not stat.S_ISREG(info.st_mode):
                issues.append((str(item),"文件不存在"))
                return
            path = _canonical(item)
            if Path(path).suffix.lower() not in engine.SUPPORTED_EXTENSIONS:
                issues.append((str(item),"实际文件类型不支持"))
                return
        except FileNotFoundError:
            issues.append((str(item),"文件不存在"))
            return
        except (OSError,RuntimeError) as e:
            issues.append((str(item),str(e)))
            return
        key = os.path.normcase(path)
        if key in known:
            issues.append((path,"重复"))
        else:
            if len(known)>=MAX_ITEMS:
                raise ValueError(f"单个项目上限为 {MAX_ITEMS} 张")
            good.append(path)
            if stamps is not None:
                stamps[path]=file_stamp(info)
            known.add(key)
    for p in paths:
        src = Path(p).expanduser()
        if src.is_dir():
            try:
                children = src.rglob("*") if recursive else src.iterdir()
                for file in sorted(children,key=lambda x:str(x).casefold()):
                    if file.suffix.lower() in engine.SUPPORTED_EXTENSIONS and file.is_file():
                        include(file)
            except OSError as exc:
                issues.append((str(src),str(exc)))
        else:
            include(src)
    return good,issues


def same_file(a,b):
    if os.path.normcase(_canonical(a))==os.path.normcase(_canonical(b)):
        return True
    try:
        return os.path.samefile(a,b)
    except OSError:
        return False


def protect_sources(target,sources):
    dest = _canonical(target)
    if dest in sources:
        raise ValueError("不能覆盖项目原片")
    exists = Path(dest).exists()
    norm = os.path.normcase(dest)
    for src in sources:
        if norm==os.path.normcase(src) or (exists and same_file(dest,src)):
            raise ValueError("此路径对应项目原片，请另选输出文件")


def check_source(doc,digest):
    if digest and doc.source_hash!=digest:
        raise ValueError("照片内容已经变化，已停止套用旧调整，请重新关联原片")


def signature(pair):
    return json.dumps({"params":pair[0],"portrait":pair[1]},sort_keys=True,ensure_ascii=False,allow_nan=False)


def new_state(pair=None, *, saved=True):
    if pair is None:
        pair = recipe.default_params(),recipe.validate_portrait_state(None)
    initial = deepcopy(tuple(pair))
    return {"snapshot":initial,"history":[initial],"history_index":0,
            "saved":signature(initial) if saved else "","recipe":None}


def append_edit(stored,pair):
    """Return a new record. Prior snapshots are immutable once committed."""
    snapshot = deepcopy(tuple(pair))
    if stored["snapshot"]==snapshot:
        return stored
    history = (stored["history"][:stored["history_index"]+1]+[snapshot])[-80:]
    return {**stored,"snapshot":snapshot,"history":history,"history_index":len(history)-1}


def default_info():
    return {"sha256":"","rating":0,"flag":"none","label":0,"note":""}


def check_info(info):
    result = default_info()
    result.update(recipe._keys(info,set(result),"info"))
    sha = result["sha256"]
    if not isinstance(sha,str) or sha and not re.fullmatch("[a-f0-9]{64}",sha):
        raise ValueError("原片校验值无效")
    if (result["flag"] not in FLAGS or type(result["rating"]) is not int or
            not 0<=result["rating"]<=5 or type(result["label"]) is not int
            or not 0<=result["label"]<len(LABELS)):
        raise ValueError("星级、旗标或色标无效")
    if not isinstance(result["note"],str) or len(result["note"])>2000:
        raise ValueError("照片备注不得超过 2000 字")
    return result


def visible(path,info,filter_id,search="", *, edited=False, problem=False):
    if search and search.strip().casefold() not in (Path(path).name+" "+info["note"]).casefold():
        return False
    if filter_id=="all":
        return True
    if filter_id in FLAGS:
        return info["flag"]==filter_id
    if filter_id=="usable":
        return info["flag"]!="reject"
    if filter_id=="edited":
        return edited
    if filter_id=="problem":
        return problem
    if filter_id=="raw":
        return Path(path).suffix.lower() in engine.RAW_EXTENSIONS
    if filter_id.startswith("rating"):
        return info["rating"]>=int(filter_id[-1])
    if filter_id.startswith("label"):
        return info["label"]==int(filter_id[-1])
    return False


def has_edits(pair):
    if not pair:
        return False
    params,state = pair
    if params!=recipe.default_params():
        return True
    if any(v for k,v in state.items() if k not in ("face","head","people","hair_protect")):
        return True
    return any(r["params"] or r["strokes"] for r in state.get("people",[]))


def atomic_json(path,value,*,max_size=LIMIT,replace=True):
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError("请使用普通文件保存，不能通过符号链接覆盖其他文件")
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent,prefix=".qy-",suffix=".tmp",delete=False) as fp:
            temp = Path(fp.name)
            data = json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")
            if len(data)>max_size:
                raise ValueError("项目记录过大，请分成较小项目")
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        if replace:
            os.replace(temp,path)
        elif os.name=="nt":
            os.rename(temp,path)
        else:
            os.link(temp,path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_json(path,max_size=LIMIT):
    with Path(path).open("rb") as fp:
        payload = fp.read(max_size+1)
    if len(payload)>max_size:
        raise ValueError("记录文件超过大小限制")
    try:
        return json.loads(payload.decode("utf-8-sig"),object_pairs_hook=recipe._no_duplicates,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("非法数字")))
    except (UnicodeDecodeError,json.JSONDecodeError,RecursionError) as e:
        raise ValueError("无法读取Silverlay 记录") from e


def _pack_history(stored,limit):
    idx = stored["history_index"]
    if limit<=1:
        snapshots = [stored["snapshot"]]
    else:
        snapshots = list(stored["history"][max(0,idx-limit+1):idx+1])
        if not snapshots or snapshots[-1]!=stored["snapshot"]:
            snapshots = (snapshots+[stored["snapshot"]])[-limit:]
    before = recipe.default_params(),recipe.validate_portrait_state(None)
    deltas = []
    for pair in snapshots:
        params = recipe.validate_params(pair[0])
        state = recipe.validate_portrait_state(pair[1])
        changed = {k:v for k,v in params.items() if before[0].get(k)!=v}
        local = {k:v for k,v in state.items() if before[1].get(k)!=v}
        for removed in set(before[1])-set(state):
            local[removed] = [] if removed in ("people","masks") else None
        deltas.append([changed,local])
        before = params,state
    return deltas


def _unpack_history(deltas):
    if not isinstance(deltas,list) or not 1<=len(deltas)<=SAVED_STEPS:
        raise ValueError("编辑历史长度无效")
    params,state = recipe.default_params(),recipe.validate_portrait_state(None)
    history = []
    for pair in deltas:
        if not isinstance(pair,list) or len(pair)!=2 or not all(isinstance(d,dict) for d in pair):
            raise ValueError("项目参数记录无效")
        params = recipe.validate_params({**params,**pair[0]})
        state = recipe.validate_portrait_state({**state,**pair[1]})
        history.append((params,state))
    return {**new_state(history[-1]),"history":history,"history_index":len(history)-1}


def _path_text(path):
    if not isinstance(path,str) or not path or "\0" in path or len(path)>32768:
        raise ValueError("项目照片路径无效")
    return path


def _file_reference(path,parent):
    try:
        return Path(os.path.relpath(path,parent)).as_posix()
    except ValueError:   # Different Windows volumes.
        return Path(path).as_posix()


def project_payload(target,paths,records,states,current,selection=(),*,recovery=False,verify=True,
                    unverified=(),stamps=None):
    if not paths:
        raise ValueError("没有可保存的照片")
    if len(paths)>MAX_ITEMS:
        raise ValueError("项目照片数量过多")
    rows = []
    parent = Path(target).resolve().parent
    selected = set(selection)
    stamps = stamps or {}
    index = {path:i for i,path in enumerate(paths)}
    for path in paths:
        info = check_info(records.get(path,{}))
        # A different shot may now occupy a lost original's old filename.
        # Only first-time imports may establish their identity during save.
        if not info["sha256"] and verify and path not in unverified:
            stamp=stamps.get(path)
            if (matches_stamp(path,stamp) if stamp else Path(path).is_file()):
                digest=engine.hash_file(path)
                if matches_stamp(path,stamp):
                    info["sha256"]=digest
        row = {"file":_file_reference(path,parent),"info":info}
        if path in states:
            if not info["sha256"] and has_edits(states[path]["snapshot"]):
                raise ValueError(f"缺少编辑时的原片指纹，无法安全保存 {Path(path).name}")
            row["edits"] = _pack_history(states[path],1 if recovery else SAVED_STEPS)
        rows.append(row)
    payload={"format":"qingying-studio","version":1,"photos":rows,"current":index.get(current,0),
             "selected":[i for p,i in index.items() if p in selected]}
    if recovery and unverified:
        # Recovery snapshots skip hashing even healthy imports. Remember
        # which blank records were already awaiting human identification.
        payload["pending_relinks"]=[i for p,i in index.items() if p in unverified]
    if recovery and stamps:
        # Local recovery only. Never export device identifiers in a project.
        payload["import_stamps"]=[[i,*stamps[p]] for p,i in index.items() if p in stamps]
    return payload


def save_project(target,paths,records,states,current,selection=(), *, recovery=False,verify=True,
                 unverified=(),stamps=None):
    target = Path(target)
    if target.suffix.lower()!=".qystudio":
        raise ValueError("请以 .qystudio 保存项目")
    protect_sources(target,paths)
    value = project_payload(target,paths,records,states,current,selection,recovery=recovery,
                            verify=verify,unverified=unverified,stamps=stamps)
    atomic_json(target,value)
    return {path:row["info"]["sha256"] for path,row in zip(paths,value["photos"])}


@dataclass
class Project:
    paths: list
    records: dict
    states: dict
    current: str
    selection: list
    pending_relinks: frozenset[str] = frozenset()
    import_stamps: dict = field(default_factory=dict)


def open_project(target):
    data = read_json(target)
    if (not isinstance(data,dict) or data.get("format")!="qingying-studio" or
            type(data.get("version")) is not int or data["version"]!=1):
        raise ValueError("不支持的项目格式")
    rows = data.get("photos")
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_ITEMS:
        raise ValueError("项目照片清单无效")
    paths,records,states = [],{},{}
    for row in rows:
        recipe._keys(row,{"file","info","edits"},"project.photo")
        path = _canonical(Path(target).resolve().parent/_path_text(row.get("file")))
        if Path(path).suffix.lower() not in engine.SUPPORTED_EXTENSIONS or path in records:
            raise ValueError("项目中存在重复路径或不支持的文件")
        records[path] = check_info(row.get("info",{}))
        paths.append(path)
        if "edits" in row:
            stored = _unpack_history(row["edits"])
            if has_edits(stored["snapshot"]) and not records[path]["sha256"]:
                raise ValueError("调整记录缺少原始文件指纹")
            states[path] = stored
    active,selection = data.get("current"),data.get("selected",[])
    if (not isinstance(selection,list) or len(selection)>len(paths)
            or any(type(i) is not int or not 0<=i<len(paths) for i in [active,*selection])):
        raise ValueError("项目当前照片或选中范围无效")
    pending=data.get("pending_relinks",[])
    if (not isinstance(pending,list) or len(pending)>len(paths)
            or any(type(i) is not int or not 0<=i<len(paths) for i in pending)):
        raise ValueError("待关联的照片序号无效")
    stamps=data.get("import_stamps",[])
    if (not isinstance(stamps,list) or len(stamps)>len(paths)
            or any(not isinstance(row,list) or len(row)!=6 or any(type(n) is not int for n in row)
                   or not 0<=row[0]<len(paths) for row in stamps)):
        raise ValueError("恢复副本中的文件属性无效")
    return Project(paths,records,states,paths[active],[paths[i] for i in dict.fromkeys(selection)],
                   frozenset(paths[i] for i in pending),{paths[i]:tuple(s) for i,*s in stamps})
