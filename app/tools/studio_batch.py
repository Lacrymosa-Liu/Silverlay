"""Local Silverlay client for an unattended job through the official MCP SDK.

Camera originals are only read. A saved .qystudio is exported as saved unless
--develop is requested. Inputs are explicit; no recursive discovery or uploads.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import sys
import time

APP=Path(__file__).resolve().parents[1]


def read_list(path):
    """Read paths literally. The file is never executed or passed to a shell."""
    path=path.resolve(strict=True)
    data=path.read_bytes()
    entries=[]
    seen=set()
    for line,text in enumerate(data.decode("utf-8-sig").splitlines(),1):
        text=text.strip()
        if not text:
            continue
        if len(text)>=2 and text.startswith('"') and text.endswith('"'):
            text=text[1:-1]
        if not text or '"' in text or "\x00" in text:
            raise ValueError(f"文件清单第 {line} 行格式无效")
        source=(path.parent/text).resolve()
        if source.suffix.lower()==".qystudio" or not source.is_file():
            raise ValueError(f"文件清单第 {line} 行需要一张可读照片  {source}")
        if source in seen:
            raise ValueError(f"文件清单第 {line} 行与前面重复  {source}")
        seen.add(source)
        entries.append(source)
    if not entries:
        raise ValueError("文件清单没有照片路径")
    return entries,hashlib.sha256(data).hexdigest()


def parse(argv=None):
    parser=argparse.ArgumentParser(description="Silverlay 批量交付。直接传照片时逐片精修，已有项目默认沿用保存的配方。")
    parser.add_argument("inputs",nargs="*",type=Path,help="原片路径列表，或单个 .qystudio")
    parser.add_argument("--list",dest="manifest",type=Path,
                        help="从 UTF-8 文件逐行读取照片，相对路径以清单目录为准")
    parser.add_argument("--out",type=Path,required=True,help="新的工作目录，或一个空目录")
    parser.add_argument("--pick",choices=("selected","keep","unrejected","all"),
                        help="项目默认用已选且未排除的照片。all 会包括明确排除的照片")
    parser.add_argument("--cull",action="store_true",help="附加清晰度、近似片与闭眼检查。不会改变选片标记")
    parser.add_argument("--develop",action="store_true",help="对已有项目逐片重新估算，保存在新副本")
    parser.add_argument("--preset",type=Path,help="应用一份 .qypreset，已有项目需同时指定 --develop")
    parser.add_argument("--master",type=int,help="跟随已有项目的主图光色。输入画廊原导入顺序中的编号，从 1 开始")
    if str(APP) not in sys.path:
        sys.path.insert(0,str(APP))
    from qingying.beauty import LOOKS
    from qingying.treatments import APPROACHES
    parser.add_argument("--subject",choices=("stored",*APPROACHES),
                        help="主角的处理方向。默认保留逐人选择。neutral 同时停用其他未指定人物的自动分型")
    parser.add_argument("--look",choices=("per_photo",*LOOKS),
                        help="默认按每张照片推荐")
    parser.add_argument("--strength",type=float,help="精修 0–100，默认 92")
    parser.add_argument("--shape",type=float,help="塑形 0–100，默认 74，设为 0 可保持原比例")
    parser.add_argument("--preserve",action="store_true",help="不增加妆感")
    parser.add_argument("--profile",choices=("srgb","displayp3","adobergb"),default="srgb")
    parser.add_argument("--format",choices=("jpg","tif","png"),default="jpg",help="JPEG 为 8 位，TIFF、PNG 为 16 位")
    parser.add_argument("--max-edge",type=int,help="限制输出长边，默认原尺寸")
    parser.add_argument("--quality",type=int,help="JPEG 质量 1–100，默认 95")
    parser.add_argument("--batch-size",type=int,default=50,help="每个 MCP 请求的照片数量，1–100")
    args=parser.parse_args(argv)
    if args.manifest is not None:
        if args.inputs:
            parser.error("文件清单不能与命令行中的照片或项目混用")
        try:
            args.inputs,args.manifest_digest=read_list(args.manifest)
        except (OSError,ValueError,RuntimeError) as exc:
            parser.error("无法使用 UTF-8 文件清单  "+str(exc))
    elif not args.inputs:
        parser.error("请提供照片、项目或 --list 文件清单")
    project=any(p.suffix.lower()==".qystudio" for p in args.inputs)
    knobs=(args.subject is not None or args.look is not None or args.strength is not None or args.shape is not None
           or args.preserve or args.master is not None)
    if project and len(args.inputs)!=1:
        parser.error("一次只能使用一个已有项目，不能与原片混用")
    if project and not args.develop and (knobs or args.preset):
        parser.error("默认沿用项目现有配方，重新精修请显式指定 --develop")
    if args.master is not None and (not project or args.master<1 or args.strength==0):
        parser.error("--master 需要已有项目里的有效编号和正数精修力度")
    if args.preset and (args.preset.suffix.lower()!=".qypreset" or knobs):
        parser.error("独立预设必须是 .qypreset，不能与自动精修选项合用")
    if args.pick and not project:
        parser.error("选片范围 --pick 仅用于已保存项目，原片列表会全部处理")
    if any(v is not None and not 0.<=v<=100. for v in [args.strength,args.shape]):
        parser.error("精修和塑形力度的取值范围为 0–100")
    if not 1<=args.batch_size<=100 or (args.max_edge is not None and args.max_edge<1):
        parser.error("每批数量为 1–100，长边必须为正整数")
    if args.quality is not None and (args.format!="jpg" or not 1<=args.quality<=100):
        parser.error("质量只适用于 JPEG，取值需要在 1–100")
    args.existing=project
    args.pick=args.pick or ("selected" if project else "all")
    args.develop=args.develop or not project
    return args


def selected(photos,kind):
    if kind=="all":
        return [r["index"] for r in photos]
    return [r["index"] for r in photos if r["flag"]!="reject" and
            (kind=="unrejected" or (kind=="selected" and r["selected"]) or
             (kind=="keep" and r["flag"]=="keep"))]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def profile_key(data):
    # A generated profile can differ between processes in the creation date
    # and the profile ID, which depends on that date. Compare all colour tags.
    return data[:24]+data[36:84]+data[100:]


@lru_cache(maxsize=3)
def expected_profile(name):
    if name=="srgb":
        from PIL import ImageCms
        return profile_key(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    import imagecodecs
    return profile_key(imagecodecs.cms_profile(name))


def verify_delivery(row,options):
    """Check the bytes on disk as a receiving application would."""
    from PIL import Image,ImageCms
    if row["status"]!="done":
        return
    row["profile_verified"]=False
    image,recipe=map(Path,(row["output"],row["recipe"]))
    try:
        with Image.open(image) as opened:
            if tuple(row["size"])!=opened.size or not opened.info.get("icc_profile"):
                raise ValueError("尺寸或嵌入 ICC 与队列记录不符")
            encoded=opened.info["icc_profile"]
            if profile_key(encoded)!=expected_profile(options["profile"]):
                raise ValueError("嵌入 ICC 与所选输出空间不同")
            expected={".jpg":"JPEG",".png":"PNG",".tif":"TIFF"}[options["ext"]]
            if opened.format!=expected or image.suffix.lower()!=options["ext"]:
                raise ValueError("实际文件格式与队列设置不匹配")
            profile=ImageCms.ImageCmsProfile(io.BytesIO(encoded))
            row["profile_name"]=ImageCms.getProfileDescription(profile).strip()
            if image.suffix.lower()==".tif":
                depth=opened.tag_v2.get(258)
                if not depth or set(depth if isinstance(depth,(tuple,list)) else [depth])!={16}:
                    raise ValueError("预期 16 位 TIFF")
                row["depth"]=16
            elif image.suffix.lower()==".png":
                with image.open("rb") as stream:
                    header=stream.read(25)
                if len(header)!=25 or header[24]!=16:
                    raise ValueError("预期 16 位 PNG")
                row["depth"]=16
            else:
                row["depth"]=8
            if row["depth"]!=options["depth"]:
                raise ValueError("实际输出位深与队列设置不匹配")
            opened.load()
            row["profile_verified"]=True
        stored=json.loads(recipe.read_text("utf8"))
        if stored["source"]["sha256"]!=row["sha256"]:
            raise ValueError("配方原片校验不一致")
        row["output_sha256"]=digest(image)
        row["recipe_sha256"]=digest(recipe)
    except (OSError,ValueError,KeyError,SyntaxError,TypeError,Image.DecompressionBombError,ImageCms.PyCMSError) as exc:
        row.update(status="verification_error",message=str(exc))


async def run(args,folder,report,save):
    from mcp import ClientSession,StdioServerParameters
    from mcp.client.stdio import stdio_client
    server=StdioServerParameters(command=sys.executable,args=["-B","-X","utf8",str(APP/"mcp_main.py")],
        cwd=str(APP),env={k:v for k,v in os.environ.items() if k.startswith(("SILVERLAY_","QINGYING_"))
            or k in {"LD_LIBRARY_PATH","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","QT_QPA_PLATFORM",
                     "SYSTEMROOT","LOCALAPPDATA","TEMP","TMP","APPDATA","PATH","USERPROFILE"}})
    with (folder/"session.log").open("x",encoding="utf8") as log:
        async with stdio_client(server,errlog=log) as streams, ClientSession(*streams) as session:
            connected=await session.initialize()
            report["protocol"]=connected.protocol_version
            report["server"]=connected.server_info.name
            async def call(name,**kwargs):
                start=time.perf_counter()
                if name in ("create_project","develop_project","export_project"):
                    kwargs["expected_revision"]=0
                r=await session.call_tool(name,kwargs)
                report["calls"].append(dict(name=name,seconds=round(time.perf_counter()-start,4)))
                if getattr(r,"is_error",False) or not isinstance(getattr(r,"structured_content",None),dict):
                    msg=" ".join(x.text for x in getattr(r,"content",()) if hasattr(x,"text"))
                    raise RuntimeError(name+"  "+(msg or "服务未返回有效结果"))
                return r.structured_content
            if args.existing:
                source=args.inputs[0].resolve(strict=True)
            else:
                source=folder/"01-Originals.qystudio"
                await call("create_project",path=str(source),photos=[str(p.resolve(strict=True)) for p in args.inputs])
            report["source_project"]=str(source)
            base_hash=report["source_project_sha256"]=digest(source)
            path=source
            photos=[]
            while True:
                section=await call("list_project",path=str(source),offset=len(photos),limit=200)
                photos.extend(section["photos"])
                if len(photos)>=section["count"]:
                    break
                if not section["photos"]:
                    raise ValueError("项目照片列表不完整")
            targets=selected(photos,args.pick)
            if not targets:
                raise ValueError("选片范围为空。请先确认目标照片和排除标记。")
            master=args.master-1 if args.master is not None else None
            if master is not None and master>=len(photos):
                raise ValueError("主图编号超出原始导入列表")
            report["selection"]=[i+1 for i in targets]
            print(f"范围 {len(targets)} / {len(photos)} 张",flush=True)
            def slices(order):
                for start in range(0,len(order),args.batch_size):
                    yield order[start:start+args.batch_size]
            def unchanged():
                if digest(source)!=base_hash:
                    raise ValueError("原始项目已被外部修改，停止后续处理")
            if args.cull:
                for indices in slices(targets):
                    unchanged()
                    data=await call("cull_project",path=str(source),indices=indices)
                    report.setdefault("culling",[]).append(data)
                    save()
                    if any(row["error"] for row in data["rows"]):
                        raise ValueError("选片分析发现原片读取错误，请检查报告")
                print("选片检查已记录，未改动任何标记",flush=True)
            if args.develop:
                remaining=[i for i in targets if i!=master]
                if not remaining:
                    raise ValueError("跟随主图时需选中至少一张其他照片")
                if args.preset:
                    options={"preset_path":str(args.preset.resolve(strict=True))}
                else:
                    options=dict(look=args.look or "per_photo",intent="cover",subject=args.subject or "stored",
                            strength=92 if args.strength is None else args.strength,
                            shape=74 if args.shape is None else args.shape,all_people=True,
                            include_hair=True,makeup="none" if args.preserve else "defined")
                    if master is not None:
                        options.update(reference_index=master,match_strength=82)
                report["develop_options"]=options
                n=0
                for group,indices in enumerate(slices(remaining),1):
                    unchanged()
                    new=folder/("02-Developed.qystudio" if n+len(indices)==len(remaining)
                                else f"Step-{group:03}.qystudio")
                    data=await call("develop_project",path=str(path),output_project=str(new),indices=indices,
                                    result_selection=targets if n+len(indices)==len(remaining) else remaining[:n+len(indices)],
                                    **options)
                    report.setdefault("development",[]).extend(data["results"])
                    if not data["published"]:
                        raise RuntimeError("有照片无法完成精修，未发布该批次")
                    path=new
                    n+=len(indices)
                    print(f"已精修 {n} / {len(remaining)}",flush=True)
                    report["developed_project"]=str(path)
                    save()
            report["export_project"]=str(path)
            config=dict(ext="."+args.format,profile=args.profile,depth=8 if args.format=="jpg" else 16,
                        template="{num}_{name}",sidecar=True,collision="error")
            if args.max_edge:
                config["max_edge"]=args.max_edge
            if args.format=="jpg":
                config["quality"]=args.quality or 95
            report["export_options"]=config
            destination=folder/"Exports"
            destination.mkdir()
            expected_project=digest(path)
            for indices in slices(targets):
                unchanged()
                if digest(path)!=expected_project:
                    raise ValueError("待导出项目已被外部修改")
                rows=(await call("export_project",path=str(path),output_dir=str(destination),
                                  indices=indices,options=config))["results"]
                if len(rows)!=len(indices):
                    raise RuntimeError("队列返回数量不完整")
                for row in rows:
                    verify_delivery(row,config)
                    print(f"{row['number']:03}  {row['status']}  {Path(row['source']).name}  {row['message']}",flush=True)
                report["delivery"].extend(rows)
                save()
            unchanged()
            report["source_project_unchanged"]=True
            if any(row["status"]!="done" for row in report["delivery"]):
                raise RuntimeError("部分照片交付失败，保留已经完成的输出和逐张报告")


def reason(exc):
    if isinstance(exc,BaseExceptionGroup):
        return " / ".join(reason(item) for item in exc.exceptions)
    return str(exc) or type(exc).__name__


def main(argv=None):
    args=parse(argv)
    start=time.perf_counter()
    folder=args.out.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("目标目录不为空，请使用新目录")
    report={"status":"running","pick":args.pick,"calls":[],"delivery":[]}
    if args.manifest:
        report["manifest"]={"name":args.manifest.name,"sha256":args.manifest_digest,"files":len(args.inputs)}
    target=folder/"report.json"
    def save():
        report["wall_s"]=round(time.perf_counter()-start,4)
        temp=folder/"report.tmp"
        with temp.open("x",encoding="utf8") as stream:
            json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
            stream.write("\n")
        temp.replace(target)
    with target.open("x",encoding="utf8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    try:
        asyncio.run(run(args,folder,report,save))
        report["status"]="passed"
        print("交付完成  "+str(target))
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status="failed",error=reason(exc))
        print("任务未完成  "+report["error"],file=sys.stderr)
        return 1
    finally:
        save()


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except OSError as exc:
        print("无法写入交付目录  "+str(exc),file=sys.stderr)
        raise SystemExit(2)
