"""Offline readiness check for the Win64 portable build, using no customer files."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import traceback
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_raw_chart(engine, directory, report, *, verbose=True):
    """Decode a true CFA raster with known levels, including every scanline."""
    import numpy as np
    import tifffile

    h, w = 384, 576
    pixels = np.broadcast_to(np.linspace(512, 14000, w, dtype=np.uint16), (h, w)).copy()
    pixels[h//2:] = pixels[h//2:] * 3 // 5
    tags = [
        (50706, "B", 4, (1, 4, 0, 0), False), (50707, "B", 4, (1, 3, 0, 0), False),
        (50708, "s", 0, "Silverlay CFA selftest", False),
        (33421, "H", 2, (2, 2), False), (33422, "B", 4, (0, 1, 1, 2), False),
        (50714, "H", 1, 0, False), (50717, "I", 1, 16383, False),
        (50721, "2i", 9, (1,1,0,1,0,1,0,1,1,1,0,1,0,1,0,1,1,1), False),
        (50728, "2I", 3, (1,1,1,1,1,1), False), (50778, "H", 1, 21, False),
    ]
    path = Path(directory) / "显影检查.dng"
    tifffile.imwrite(path, pixels, photometric=32803, metadata=None, extratags=tags)
    results = {}
    for key, doc in (("full", engine.load_document(path)), ("proxy", engine.load_proxy(path, 288))):
        h, w = doc.rgb.shape[:2]
        rows = int(np.count_nonzero(doc.rgb.max(axis=(1, 2))))
        low = float(doc.rgb[h//10:h*4//10, :w//6].mean())
        bright = float(doc.rgb[h//10:h*4//10, -w//6:].mean())
        bottom = float(doc.rgb[h*6//10:h*9//10, -w//6:].mean())
        results[key] = {"rows": h, "nonzero_rows": rows, "patch_means": [low, bright, bottom]}
        require(rows == h and .03 < low < .30 and bright > .70 and .40 < bottom < .68,
                "RAW 测试图缺行或阶调异常，请检查 LibRaw 和 OpenMP 运行库")
    report["cfa_readback"] = results
    if verbose:
        print("通过  DNG 测试图的完整与半尺寸显影、逐行像素和明暗阶调", flush=True)


def checked_manifest(runtime):
    expected = Path(__file__).with_name("runtime-win-amd64.json").read_bytes()
    installed = runtime / "runtime-win-amd64.json"
    require(installed.is_file() and installed.read_bytes() == expected,
            "运行时清单与本版不匹配，请保留原目录并在新的空目录安装。")
    return json.loads(expected)


def check_film_archive(data_dir):
    """Verify every packaged response, not just the selected default stock."""
    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_bytes())
    films, papers = (manifest["profile_catalog"][key] for key in ("films", "papers"))
    pairs = {f["id"] + "__" + ("direct" if f["type"] == "positive" else p["id"])
             for f in films for p in papers}
    require((len(films), len(papers), len(pairs)) == (20, 8, 132)
            and pairs == set(manifest["tables"]), "胶片响应目录不完整")
    grid = manifest["grid"]
    require((manifest["version"], grid["side"], grid["log_scale"], grid["max_light"])
            == (1, 49, 32., 8.), "胶片响应版本不匹配")
    expected_size = grid["side"] ** 3 * 3 * 2
    notices = {"manifest.json", "SPEKTRAFILM_LICENSE.txt", "CHANGELOG.txt"}
    expected = {name + ".bin" for name in pairs} | notices
    with ZipFile(root / "responses.zip") as archive:
        listed = archive.namelist()
        require(len(listed) == len(set(listed)) and set(listed) == expected,
                "胶片响应包缺失、重复或含未知文件")
        for name in sorted(pairs):
            member = name + ".bin"
            require(archive.getinfo(member).file_size == expected_size,
                    f"胶片响应大小不符：{name}")
            require(hashlib.sha256(archive.read(member)).hexdigest() == manifest["tables"][name],
                    f"胶片响应校验失败：{name}")
        for name in notices:
            require(archive.read(name) == (root / name).read_bytes(), f"胶片声明不一致：{name}")
    return len(pairs)


def check_film_presets(engine, directory, presets):
    """Render each preset and verify the tagged image exported by the editor."""
    import numpy as np
    from PIL import Image
    from qingying import recipe, film_presets

    directory = Path(directory)
    # Use a real colour chart generated locally: no external photos or accounts.
    y, x = np.mgrid[:144, :224].astype(np.float32)
    r, g = x / 223., y / 143.
    rgb = np.stack((.04 + .91*r, .03 + .92*g, .10 + .82*(1-r)*g), axis=-1)
    source = directory / "Silverlay 胶片色卡.png"
    Image.fromarray(np.rint(rgb*255).astype(np.uint8)).save(source)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    doc = engine.load_document(source)
    base_params = recipe.validate_params({"exposure": .15})
    base = engine.render(doc, base_params)
    results, seen = [], set()
    for row in presets:
        identifier = row["id"]
        params = recipe.validate_params({**base_params, **row["parameters"]})
        require(film_presets.selected(params) == identifier and params["exposure"] == .15,
                f"胶片预设不能独立编辑：{identifier}")
        rendered = engine.render(doc, params)
        require(rendered.shape == base.shape and np.isfinite(rendered).all(),
                f"胶片预设渲染失败：{identifier}")
        change = float(np.abs(rendered-base).mean())
        require(change > .001, f"胶片预设未改变色卡：{identifier}")
        target = directory / f"Silverlay {identifier}.png"
        engine.export_document(doc, params, target, depth=8, profile="srgb", overwrite=False)
        with Image.open(target) as decoded:
            require(bool(decoded.info.get("icc_profile")), f"缺失导出 ICC：{identifier}")
            actual = np.asarray(decoded.convert("RGB"))
        target_pixels = np.rint(np.clip(rendered, 0., 1.)*255).astype(np.uint8)
        require(actual.shape == target_pixels.shape and
                int(np.max(np.abs(actual.astype(np.int16)-target_pixels))) <= 1,
                f"胶片预览与导出不一致：{identifier}")
        fingerprint = hashlib.sha256(actual.tobytes()).hexdigest()
        require(fingerprint not in seen, f"两个胶片预设导出完全相同：{identifier}")
        seen.add(fingerprint)
        results.append({"id": identifier, "mean_difference": round(change, 6),
                        "pixels_sha256": fingerprint})
    require(hashlib.sha256(source.read_bytes()).hexdigest() == original, "胶片检查修改了原图")
    return results


def verify(report, require_gpu):
    require(sys.platform == "win32" and struct.calcsize("P") == 8, "请使用 Windows x64 便携运行时")
    runtime = Path(sys.executable).parent
    lock = checked_manifest(runtime)
    report["python"] = sys.version.split()[0]
    require(report["python"] == lock["runtime"]["version"], "Python 版本与安装清单不符")
    for row in lock["wheels"]:
        found = importlib.metadata.version(row["name"])
        require(found == row["version"], f"{row['name']} 版本不符，检测到 {found}")
    report["packages"] = len(lock["wheels"])
    report["isolated"] = bool(sys.flags.isolated and sys.flags.no_user_site)
    print(f"通过  Python {report['python']} x64，核对 {report['packages']} 个依赖版本", flush=True)

    # Load Qt without displaying a window or changing the user's settings.
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import main as desktop
    desktop.configure_threads()
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import qVersion
    from PySide6.QtGui import QImage, QIcon
    from PySide6.QtSvg import QSvgRenderer
    from qingying import ui
    from qingying import mcp_server
    import win32api
    _ = ui.MainWindow, mcp_server.EditorSession, win32api.GetVersionEx
    plugin = runtime / "Lib/site-packages/PySide6/plugins/platforms/qwindows.dll"
    require(plugin.is_file(), "缺少 Qt Windows 图形插件 qwindows.dll")
    app = QApplication.instance() or QApplication(["Silverlay.Check"])
    icon = QImage(16, 16, QImage.Format.Format_RGBA8888)
    require(not icon.isNull() and QSvgRenderer() is not None, "无法创建 Qt 图形对象")
    app_icon = QIcon(str(Path(desktop.__file__).resolve().parent / "qingying" / "assets" / "silverlay.ico"))
    require(not app_icon.pixmap(64, 64).isNull(), "无法加载 Silverlay 程序图标")
    report["qt"] = qVersion()
    report["mcp_sdk"] = importlib.metadata.version("mcp")
    print(f"通过  Qt {report['qt']}、图形组件、MCP {report['mcp_sdk']} 与 Win32", flush=True)

    import rawpy
    import imagecodecs
    import numpy as np
    import cv2
    from qingying import engine, film, gpu, portrait, body_skin, pose, optics, display_color
    from qingying.windows_compat import ensure_native_openmp
    report["wine_libraw_serial"] = ensure_native_openmp()
    report["libraw"] = ".".join(map(str, rawpy.libraw_version))
    report["lcms"] = imagecodecs.cms_version()
    report["opencv"] = cv2.__version__
    require(hasattr(cv2, "ximgproc"), "OpenCV 缺少 ximgproc，请检查是否重复安装多个 OpenCV 包")
    y, x = np.mgrid[:256, :400].astype(np.float32)
    rgb = np.stack((x/400, y/256, .1 + .8*x*y/(400*256)), axis=-1)
    rgb.flags.writeable = False
    try:
        portrait.detect_faces(rgb)
        conf = body_skin._segment(np.rint(rgb * 255).astype(np.uint8))
        require(conf.shape == (256, 400, 6) and np.isfinite(conf).all(), "语义分割没有返回六类结果")
        pose._detect(rgb)
        from qingying import hand_masks,hair_matte,style_router
        hand_masks.detect(engine.Document("diagnostic",engine.srgb_to_linear(rgb)))
        report["hair"]=hair_matte.verify()
        report["style_router"]=style_router.verify()
        report["model_inference"] = ["face", "semantic", "pose", "hands", "hair", "style_router"]
        print("通过  人脸、语义分割、姿态、手部、头发与人像方向六项本地推理", flush=True)

        reports = []
        for meta in (
            dict(source_format="RAF", camera_make="FUJIFILM", camera_model="X-T30",
                 lens_model="XF35mmF2 R WR", focal_length=35., aperture=6.4),
            dict(source_format="CR3", camera_make="Canon", camera_model="EOS R50",
                 lens_model="EF-S18-55mm f/3.5-5.6 IS", focal_length=18., aperture=22.),
        ):
            meta["raw"] = True
            supported = optics.profile_info(meta)
            require(all(supported[k] for k in ("tca", "vignette", "distortion")),
                    supported.get("reason") or "缺少镜头校准数据")
            params = dict(lens_distortion=100, lens_tca=100, lens_vignette=65)
            test = optics.correct_linear(meta, rgb, params)
            warped, _ = optics.warp(meta, test, None, params)
            require(np.isfinite(warped).all() and not np.array_equal(warped, rgb),
                    "镜头校正映射未生效")
            reports.append(supported["camera"])
        report["optics_synthetic"] = reports
        print("通过  X-T30、EOS R50 镜头校准表与测试图重采样", flush=True)

        doc = engine.Document("synthetic-readiness-check.png", engine.srgb_to_linear(rgb))
        normal = engine.render(doc, {"exposure": .2, "sharpness": 10})
        require(np.isfinite(normal).all(), "基础渲染结果无效")
        from qingying import pixels,recipe,regions
        report["native_pixels"]=pixels.status()
        if pixels.enabled():
            settings=recipe.validate_params(dict(shadows=18, highlights=-25, contrast=6, saturation=-4,
                                                  temperature=5, tint=-6))
            native=pixels.color(doc.rgb,settings,lambda:None)
            require(native is not None and np.isfinite(native).all(), "原生光色运算结果无效")
            mask=np.ascontiguousarray(x/400,dtype=np.float32)
            cfg=dict(bg_exposure=.21,bg_saturation=-7,bg_temperature=15)
            ref=regions._background_stripe(native,mask,cfg)
            fast=regions.apply_background(native,mask,cfg)
            error=float(abs(fast-ref).max())
            report["native_pixels"]["max_background_error"]=error
            require(error<2.e-5, "原生背景处理超出精度范围")
            print("通过  本地 CPU 像素库、颜色转换与分区混合",flush=True)
        else:
            print("提示  使用标准 CPU 路径，未加载可选像素库",flush=True)
        p = {"denoise_luma": 14, "denoise_chroma": 25, "highlight_rolloff": 26,
             "clarity": 16, "dehaze": 20, "film_enabled": True, "film_amount": 60}
        with tempfile.TemporaryDirectory(prefix="Silverlay-") as directory:
            check_raw_chart(engine, directory, report)
            # The bundled CPU film data is mandatory even if the user has
            # separately configured the optional native adapter.
            from qingying import film_cpu, film_presets
            report["film_tables_verified"] = check_film_archive(film_cpu.DATA)
            previous = os.environ.get("QINGYING_FILM_BACKEND")
            try:
                os.environ["QINGYING_FILM_BACKEND"] = "cpu"
                presets = film_presets.catalog()
                require(len(presets) == 6, "首页六种胶片预设不完整")
                report["film_preset_exports"] = check_film_presets(engine, directory, presets)
            finally:
                if previous is None:
                    os.environ.pop("QINGYING_FILM_BACKEND", None)
                else:
                    os.environ["QINGYING_FILM_BACKEND"] = previous
            print("通过  132 个胶片响应校验及六种首页预设的真实 PNG 导出回读", flush=True)
            icc = Path(directory) / "显示测试.icc"
            icc.write_bytes(imagecodecs.cms_profile("displayp3"))
            monitor = display_color.resolve("manual", icc)
            icon.fill(0xFFFFA050)
            device = display_color.preview_image(icon, monitor)
            flagged = display_color.preview_image(icon, monitor, "highlights")
            require(monitor.active and device.pixel(0, 0) != icon.pixel(0, 0)
                    and flagged.pixel(0, 0) != device.pixel(0, 0), "显示器 ICC 或剪切提示未生效")
            report["manual_display_icc"] = monitor.name
            print("通过  显示器 ICC 映射和通道剪切提示", flush=True)
            files = []
            for ext, depth, profile in (("jpg", 8, "srgb"), ("png", 16, "adobergb"),
                                        ("tif", 16, "displayp3")):
                target = Path(directory) / f"Silverlay 检查.{ext}"
                engine.export_document(doc, p, target, depth=depth, profile=profile, overwrite=False)
                decoded = engine.load_document(target)
                require(decoded.metadata["bit_depth"] == depth and decoded.metadata["embedded_icc"]
                        and decoded.rgb.shape == rgb.shape, f"{ext} 编码回读失败")
                files.append(f"{ext}/{depth}/{profile}")
            report["readback"] = files
        report["film"] = film.backend()
        print(f"通过  LibRaw {report['libraw']}、{report['lcms']}、本地胶片、JPEG 与 16 位 PNG/TIFF 回读", flush=True)
        report["opencl"] = {"device": gpu.STATUS["device"], "calls": gpu.STATUS["calls"],
                            "fallbacks": [item[:120] for item in gpu.STATUS["fallbacks"]]}
        if gpu.STATUS["calls"]:
            print(f"通过  OpenCL 实际计算，设备 {gpu.STATUS['device']}", flush=True)
        else:
            require(not require_gpu, "未能运行 OpenCL，已按 --require-gpu 要求报告失败")
            print("提示  本次使用 CPU，未启用或未检测到兼容 OpenCL 设备", flush=True)
    finally:
        portrait.close_models()
        film.close_engine()
        app.processEvents()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="New JSON report path")
    parser.add_argument("--require-gpu", action="store_true", help="Require a real OpenCL GPU calculation")
    args = parser.parse_args()
    if args.report and (args.report.suffix.lower() != ".json" or args.report.exists()):
        parser.error("请为报告指定一个尚不存在的 .json 文件")
    report = {"passed": False}
    try:
        verify(report, args.require_gpu)
        report["passed"] = True
        print("运行时检查完成。", flush=True)
    except Exception as exc:
        report["error"] = str(exc)
        traceback.print_exc()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    if sys.platform == "win32":
        from qingying.windows_compat import ensure_native_openmp
        ensure_native_openmp()
    sys.exit(main())
