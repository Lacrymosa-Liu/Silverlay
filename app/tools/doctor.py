"""Offline source-tree smoke test. Does not scan or copy any customer files."""
from __future__ import annotations

from pathlib import Path
import argparse,os,sys,json,traceback,tempfile,platform
APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP))


def verify(result,require_gpu=False):
    from qingying.windows_compat import ensure_native_openmp
    ensure_native_openmp()
    from main import application,shutdown
    os.environ["QT_QPA_PLATFORM"]="offscreen"
    with tempfile.TemporaryDirectory(prefix="silverlay-test-") as work:
        folder=Path(work)
        os.environ["SILVERLAY_HOME"]=str(folder)
        app,w=application([])
        try:
            from qingying import __version__,batch,engine,pose,film_cpu,segmentation,gpu,hand_masks,style_router,hair_matte
            from qingying.mcp_server import create_server
            from qingying.preview_cache import PreviewCache
            import numpy as np
            from PIL import Image
            from PySide6.QtCore import qVersion
            w.show()
            app.processEvents()
            from qingying import pixels,recipe
            result.update(version=__version__,qt=qVersion(),controls=len(w.controls),
                          native_pixels=pixels.status())
            assert not w.windowIcon().isNull()
            assert create_server() is not None
            y,x=np.mgrid[0:342,0:512]
            rgb=np.stack((x/515,y/345,.15+.5*(x+y)/(x.max()+y.max())),axis=2)
            src=folder/"样片.png"
            Image.fromarray(np.rint(rgb*255).astype("uint8")).save(src)
            from tools.verify_windows_runtime import check_raw_chart
            check_raw_chart(engine,folder,result,verbose=False)
            doc=engine.load_document(src)
            result["models"]={"style_router":style_router.verify(),"hair":hair_matte.verify(),
                              "faces":len(batch._detect(doc)),"hands":len(hand_masks.detect(doc)),"pose":pose._detector() is not None,
                              "segmentation_shape":list(segmentation.semantic_mask(doc,"subject").shape)}
            cache=PreviewCache()
            a=engine.render_with_alpha(doc,dict(exposure=.24),cache=cache)[0]
            b=engine.render_with_alpha(doc,dict(exposure=.24),cache=cache)[0]
            assert cache.stage_hits["finished"]==1 and np.array_equal(a,b)
            assert a.std()>.1 and np.isfinite(a).all()
            result["accelerator"]={k:v for k,v in gpu.STATUS.items() if k!="platform"}
            if pixels.enabled():
                # Smoke-test the local ABI even when OpenCL is enabled.
                p=recipe.validate_params(dict(shadows=18,highlights=-25,contrast=6,
                                              saturation=-4,temperature=5,tint=-6))
                fused=pixels.color(doc.rgb,p,lambda:None)
                assert fused is not None and np.isfinite(fused).all() and .1<fused.std()<.6
                from qingying import regions
                matte=np.linspace(0,1,doc.height*doc.width,dtype=np.float32).reshape(doc.height,doc.width)
                q=dict(bg_exposure=.21,bg_saturation=-7,bg_temperature=15)
                slow=regions._background_stripe(fused,matte,q)
                fast=regions.apply_background(fused,matte,q)
                delta=float(abs(fast-slow).max())
                result["native_pixels"]["max_background_error"]=delta
                assert delta<2.e-5
            if require_gpu and not gpu.STATUS.get("device"):
                raise RuntimeError("未通过 GPU 设备检测")
            result["film"]=film_cpu.info()["capabilities"]
            params=dict(film_enabled=True,film_amount=72)
            for ext,depth in ((".png",16),(".tif",16),(".jpg",8)):
                out=folder/("交付"+ext)
                engine.export_document(doc,params,out,profile="srgb",depth=depth)
                data=engine.load_document(out)
                assert data.rgb.shape==doc.rgb.shape and data.rgb.std()>.04
            result["exports"]=["PNG16","TIFF16","JPEG8"]
            result["status"]="passed"
        finally:
            w.hide()
            shutdown(app,w)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--require-gpu",action="store_true")
    opts=parser.parse_args()
    if opts.report and (opts.report.suffix.lower() != ".json" or opts.report.exists()):
        parser.error("Use a new .json path for the diagnostic report.")
    result=dict(status="failed",platform=platform.platform(),python=sys.version.split()[0])
    try:
        verify(result,opts.require_gpu)
    except Exception:
        result["error"]=traceback.format_exc()
    text=json.dumps(result,ensure_ascii=False,default=str,indent=2)
    print(text)
    if opts.report:
        opts.report.parent.mkdir(parents=True,exist_ok=True)
        with opts.report.open("x",encoding="utf-8") as report:
            report.write(text)
    return int(result["status"]!="passed")


if __name__=="__main__":
    raise SystemExit(main())
