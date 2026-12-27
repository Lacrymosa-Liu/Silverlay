"""End-to-end portable CPU/reference benchmark on an existing local photo pair."""
from __future__ import annotations
import argparse,gc,json,os,sys,time,platform,statistics
from pathlib import Path

os.environ["QINGYING_GPU"]="0"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main import configure_threads
configure_threads()
import cv2
import numpy as np
from qingying import recipe,engine,portrait,pixels,batch


def examine(source,settings,report,sizes,count,stats_dir):
    os.environ["SILVERLAY_NATIVE"]="1"
    info=pixels.status()
    if not info["available"]:
        raise RuntimeError(info)
    doc=engine.load_document(source)
    if settings:
        q=recipe.load_recipe(settings)
        assert q["source"]["sha256"]==doc.source_hash
        params,state=q["params"],q["portrait_state"]
    else:
        proxy=engine.prepare_preview(doc,1800)
        faces=batch._detect(proxy)
        params,state,_=batch.auto_pair(proxy,{},None,faces,intent="cover",strength=92,shape=74,
                                      include_scene=True,include_hair=True)
        params.update(bg_contrast=-13.2,bg_temperature=12.,bg_saturation=16.,bg_exposure=-.11,
                      highlight_rolloff=24.,sharpness=39.,sharp_mask=60.)
    result=dict(photo=source.name,sha256=doc.source_hash,platform=platform.platform(),
                python=platform.python_version(),opencv=cv2.__version__,threads=cv2.getNumThreads(),
                numpy=np.__version__,gpu=False,pixels=info,rounds=count,rows=[])
    def record():
        report.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    for edge in sizes:
        src=engine.prepare_preview(doc,edge) if edge else doc
        print("raster",src.width,src.height,flush=True)
        def capture(native,profile=False):
            os.environ["SILVERLAY_NATIVE"]=str(int(native))
            gc.collect()
            if profile:
                import cProfile
                c=cProfile.Profile()
                c.enable()
            start=time.perf_counter()
            img=engine.render(src,params,portrait_state=state)
            elapsed=time.perf_counter()-start
            if profile:
                c.disable()
                c.dump_stats(str(stats_dir/f'{edge}-{int(native)}.prof'))
            return img,elapsed
        # Analyse the identical sensor source once before timing either path.
        if edge:
            for backend in (False,True):
                capture(backend)
        else:
            from qingying.segmentation import _semantic
            _semantic(src)
        runs={False:[],True:[]}
        for i in range(count):
            outputs={}
            for native in (bool(i%2),not bool(i%2)):
                arr,t=capture(native,profile=bool(not i and stats_dir))
                outputs[native]=arr
                del arr
                runs[native].append(round(t,5))
                print("native" if native else "reference",round(t,4),flush=True)
            peak=absolute=changed=large=0.
            for first in range(0,src.height,96):
                a,b=[v[first:first+96] for v in outputs.values()]
                d=np.abs(a-b)
                peak=max(peak,float(d.max()))
                absolute+=float(d.sum(dtype=np.float64))
                changed+=np.count_nonzero(np.rint(a*255)!=np.rint(b*255))
                large+=np.count_nonzero(d*255>1.)
            total=src.rgb.size
            del a,b,d,outputs
        result["rows"].append(dict(pixels=[src.width,src.height],reference_s=runs[False],native_s=runs[True],
                speedup=statistics.median(runs[False])/statistics.median(runs[True]),mean_abs_8bit=absolute*255/total,
                peak_8bit=peak*255,changed_sample_fraction=changed/total,over_1_fraction=large/total))
        print(result["rows"][-1],flush=True)
        record()
    assert doc.source_hash==engine.hash_file(source)
    assert all(r["mean_abs_8bit"]<.01 and r["over_1_fraction"]<.00025 for r in result["rows"])
    result["status"]="passed"
    record()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("photo",type=Path)
    parser.add_argument("--sidecar",type=Path)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--edges",type=int,nargs="+",default=[472,1800])
    parser.add_argument("--rounds",type=int,default=3)
    parser.add_argument("--profiles",type=Path)
    args=parser.parse_args()
    if args.profiles:
        args.profiles.mkdir(exist_ok=True,parents=True)
    try:
        examine(args.photo,args.sidecar,args.report,args.edges,args.rounds,args.profiles)
    finally:
        portrait.close_models()
