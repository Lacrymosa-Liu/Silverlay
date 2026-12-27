"""Local project sidecar exchange. Use an exact review before any publication."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from . import catalog,engine,xmp
from .mcp_server import _absolute_path,AbsolutePath,Revision
from .mcp_studio import _project,_items,_publish,_new_project,PhotoIndex

Action=Literal["import","export"]


def _review(path,indices,action,directory,opts):
    source=_absolute_path(path)
    if source.stat().st_size>catalog.LIMIT:
        raise ValueError("项目文件过大")
    if not (opts.stars or opts.colors or opts.rejects):
        raise ValueError("请至少选择一种选片标记")
    start=engine.hash_file(source)
    project=_project(str(source))
    items=_items(project,indices)
    targets=[xmp.Shot.from_info(i.path,project.records[project.paths[n]],unverified=i.requires_relink)
             for n,i in zip(indices,items,strict=True)]
    root=_absolute_path(directory).resolve(strict=True) if directory is not None else None
    write=action=="export"
    if write and (not root or not root.is_dir() or any(Path(p).parent.resolve()==root for p in project.paths)):
        raise ValueError("自动化写出 XMP 需要独立的新文件夹，不能使用原片目录")
    rows=xmp.inspect(targets,directory=root,write=write)
    if engine.hash_file(source)!=start:
        raise ValueError("项目已变化，请重新核对")
    signature=json.dumps([str(source),start,indices,action,str(root),asdict(opts),
                          [asdict(row) for row in rows]],sort_keys=True,separators=(",",":"),allow_nan=False)
    key=hashlib.sha256(signature.encode("utf-8")).hexdigest()
    public=[]
    for index,row in zip(indices,rows,strict=True):
        shot=row.shot
        packet=xmp.packet_for(shot,opts) if write and not row.error else row.data
        changes={} if write else row.changes(opts)
        actionable=bool((packet and (packet.rating is not None or packet.label is not None))
                        if write else changes)
        # Return bounded field values only. Do not expose arbitrary third-party
        # text, names of custom collections or camera processing instructions.
        public.append(dict(index=index,error=row.error,paired_jpeg=row.paired,
              actionable=actionable,changes=changes,identified=bool(packet and packet.digest),
              current=dict(rating=shot.rating,label=shot.label,flag=shot.flag),
              sidecar=dict(rating=packet.rating,label=packet.color,
                   custom_label=packet.label is not None and packet.color is None) if packet else None))
    return project,rows,root,dict(action=action,rows=public,review_key=key,
                             count=sum(r["actionable"] for r in public))


def register(server,state,errors,read,write):
    @server.tool(annotations=read)
    @errors
    def review_xmp_marks(path:AbsolutePath,indices:list[PhotoIndex],action:Action,
                         directory:AbsolutePath|None=None,stars:bool=True,colors:bool=True,
                         rejects:bool=False,chinese:bool=False)->dict[str,Any]:
        """Review RAW star/label exchange for 1–100 project indices without editing.
        Import checks sibling XMP or an explicit folder. Export needs a separate
        existing folder and never replaces files. Inspect names with list_project.
        Label codes 0–6: none, red, orange, yellow, green, blue, purple. A -1
        rating is only treated as rejected with rejects=true. No RAW edits."""
        opts=xmp.Options(stars,colors,rejects,chinese)
        return _review(path,indices,action,directory,opts)[-1]

    @server.tool(annotations=write)
    @errors
    def apply_xmp_marks(path:AbsolutePath,indices:list[PhotoIndex],action:Action,
                        review_key:str,approved_indices:list[PhotoIndex],expected_revision:Revision,
                        output_project:AbsolutePath|None=None,directory:AbsolutePath|None=None,
                        stars:bool=True,colors:bool=True,rejects:bool=False,
                        chinese:bool=False)->dict[str,Any]:
        """Repeat review_xmp_marks options, specify approved project indices and key.
        Import creates a new output_project. Export only creates new sidecars in
        the reviewed directory. Report partial errors without replacing files."""
        with state.lock:
            state.check_revision(expected_revision)
            exporting=action=="export"
            if exporting!=(output_project is None):
                raise ValueError("读取 XMP 时请提供全新项目路径，写出 XMP 时不传项目副本")
            dest=None if exporting else _new_project(output_project)
            opts=xmp.Options(stars,colors,rejects,chinese)
            project,rows,parent,review=_review(path,indices,action,directory,opts)
            if review["review_key"]!=review_key:
                raise ValueError("项目、选片标记或核对选项已变化，请重新核对")
            wanted=set(approved_indices)
            active={r["index"] for r in review["rows"] if r["actionable"]}
            if not wanted or not wanted<=active or len(wanted)!=len(approved_indices):
                raise ValueError("请指定可处理且不重复的已核对项目索引")
            chosen=[row for n,row in zip(indices,rows,strict=True) if n in wanted]
            outcome=xmp.transfer(chosen,opts,write=exporting,directory=parent)
            index={row.shot.path:n for n,row in zip(indices,rows,strict=True)}
            result=dict(revision=state.revision,count=len(outcome.completed),
                        completed_indices=[index[r.path] for r in outcome.completed])
            if exporting:
                return {**result,"created":[r.sidecar for r in outcome.completed],
                        "failed":[dict(name=name,error=msg) for name,msg in outcome.errors]}
            updates,_=xmp.metadata_transaction(outcome,project.records)
            project.records.update(updates)
            return {**result,"path":_publish(dest,project)}
