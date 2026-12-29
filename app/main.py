"""Silverlay desktop entry point for source, portable and frozen builds."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def configure_threads():
    # A Qt preview may overlap a thumbnail decode and MediaPipe. Bound nested
    # OpenMP/BLAS pools on laptops, leaving explicit developer settings intact.
    cores=max(1,os.cpu_count() or 4)
    os.environ.setdefault("OMP_NUM_THREADS",str(min(6,cores)))
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    os.environ.setdefault("MKL_NUM_THREADS","1")
    import cv2
    cv2.setNumThreads(max(1,min(6,cores-1)))


def application(argv=None):
    configure_threads()
    if os.name=="nt":
        import ctypes
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Silverlay.Studio.0")
        except (OSError,AttributeError):
            pass
    from PySide6.QtCore import QTimer,Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication,QLabel,QCheckBox
    from qingying.ui import MainWindow
    from qingying import gpu,__version__
    from qingying.studio_theme import logo
    from qingying.theme import configure_fonts
    app=QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Silverlay")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Silverlay")
    configure_fonts(app)
    app.setStyle("Fusion")
    app_icon=QIcon(str(Path(__file__).parent/"qingying"/"assets"/"silverlay.ico"))
    app.setWindowIcon(QIcon(logo(128)) if app_icon.isNull() else app_icon)
    window=MainWindow()
    status=window.statusBar()
    acceleration=QLabel()
    status.addPermanentWidget(acceleration)
    window.gpu_toggle=QCheckBox("GPU")
    window.gpu_toggle.setToolTip("OpenCL 加速调色、纹理、LUT、面部光影和部分发丝处理。首次使用可能需要编译，不支持的步骤由 CPU 处理。")
    window.gpu_toggle.setChecked(gpu.enabled())

    def update_label():
        unavailable=gpu.STATUS.get("unavailable")
        if unavailable:
            text="CPU  ·  OpenCL 不可用"
            window.gpu_toggle.blockSignals(True)
            window.gpu_toggle.setChecked(False)
            window.gpu_toggle.blockSignals(False)
        elif not gpu.enabled():
            text="CPU"
        elif gpu.STATUS["fallbacks"]:
            text="OpenCL + CPU"
        elif gpu.STATUS["device"]:
            text="OpenCL  ·  "+str(gpu.STATUS["device"])[:42]
        else:
            text="OpenCL 待检测"
        acceleration.setText(text)
        acceleration.setToolTip(str(unavailable or gpu.STATUS.get("device") or "本地处理"))

    def toggle(value):
        os.environ["QINGYING_GPU"]="1" if value else "0"
        if value:
            gpu.retry()
        if window.doc is not None:
            from qingying.preview_cache import PreviewCache
            window.render_cache=PreviewCache()
            window.request_render()
        update_label()

    window.gpu_toggle.toggled.connect(toggle)
    status.addPermanentWidget(window.gpu_toggle)
    status.setContentsMargins(2,0,10,0)
    timer=QTimer(window)
    timer.timeout.connect(update_label)
    timer.start(1200)
    update_label()
    return app,window


def shutdown(app,window):
    """Stop scheduling, then join native workers before destroying their models."""
    from qingying.portrait import close_models
    from qingying.film import close_engine
    window._disposed=True
    window.thumbnail_closing=True
    window.thumbnails_active=False
    window.revision+=1
    window.needs_render=False
    for timer in (window.timer,window.refine_timer,window.thumbnail_timer,window.recovery_timer,
                  window._dir_timer,window._auto_timer,getattr(window,"_hair_timer",None)):
        if timer is not None:
            timer.stop()
    if window.batch_dialog and window.batch_dialog.running:
        window.batch_dialog.stop_event.set()
    window.thumbs.stop()
    for pool in (window.pool,window.thumbnail_pool,window.thumbs.pool,window.recovery_pool):
        pool.waitForDone()
    app.processEvents()
    close_models()
    close_engine()


def main():
    if "--self-test" in sys.argv:
        os.environ["QT_QPA_PLATFORM"]="offscreen"
    app,window=application()
    try:
        if "--self-test" in sys.argv:
            from qingying.selftest import run
            args=sys.argv[sys.argv.index("--self-test")+1:]
            if len(args)!=2:
                raise SystemExit("Usage: main.py --self-test PORTRAIT OUTPUT_DIR")
            return run(app,window,str(Path(args[0]).resolve()),args[1])
        from PySide6.QtCore import QTimer
        screen=app.primaryScreen()
        if screen:
            area=screen.availableGeometry().size()
            window.resize(min(window.width(),area.width()),min(window.height(),area.height()-48))
        window.show()
        paths=[str(Path(v).expanduser().resolve()) for v in sys.argv[1:] if not v.startswith("--")]
        if paths:
            QTimer.singleShot(50,lambda:window.open_paths(paths))
        return app.exec()
    finally:
        shutdown(app,window)


if __name__=="__main__":
    from qingying.windows_compat import ensure_native_openmp
    ensure_native_openmp()
    sys.exit(main())
