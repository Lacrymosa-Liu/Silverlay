"""Time actual Qt portrait actions in a fresh process, using only a local copy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time


def measure(source, device):
    from qingying.windows_compat import ensure_native_openmp
    ensure_native_openmp()
    from main import application, shutdown
    from qingying import gpu

    app, window = application([])
    errors = []
    window.error = errors.append
    proofs = []
    feedback = window.canvas.set_feedback

    def observe(patch):
        if patch is not None:
            proofs.append(time.perf_counter())
        feedback(patch)

    window.canvas.set_feedback = observe

    def settle():
        deadline = time.monotonic() + 180
        while (window.active_job or window.jobs or window.needs_render or window.timer.isActive()
               or window.refine_timer.isActive() or window._auto_timer.isActive()):
            app.processEvents()
            time.sleep(.005)
            if time.monotonic() > deadline:
                raise TimeoutError("UI did not settle")
        app.processEvents()
        if errors:
            raise RuntimeError(errors)

    def apply(strength):
        window.balanced_strength.set_value(strength)
        proofs.clear()
        before = gpu.STATUS["calls"]
        start = time.perf_counter()
        window.apply_auto()
        settle()
        elapsed = time.perf_counter() - start
        if (not window.canvas.edit_ready or window.canvas.interaction is not None
                or window.display_revision != window.revision
                or window._choices()["strength"] != strength):
            raise RuntimeError("Expected the selected strength and a final preview")
        return dict(strength=strength, proof_s=round(proofs[0]-start, 3) if proofs else None,
                    ready_s=round(elapsed, 3), gpu_calls=gpu.STATUS["calls"]-before)

    try:
        window.resize(1320, 860)
        window.show()
        app.processEvents()
        start = time.perf_counter()
        window.open_paths([str(source)])
        settle()
        opened = time.perf_counter() - start
        if not window.faces:
            raise RuntimeError("Use a development portrait with a detectable face")
        window.auto_intent.setCurrentIndex(window.auto_intent.findData("cover"))
        window.just_person.setChecked(False)
        window.auto_shape.set_value(74)
        window.auto_paint.set_value(100)
        for key in ("include_face", "include_light", "include_detail", "include_hair", "include_scene"):
            window.auto_checks[key].setChecked(True)
        window.auto_checks["all_people"].setChecked(False)
        window._auto_configure()
        settle()
        first = apply(92)
        if not window.last_report[window.current_path]["patch"].get("hair_silk"):
            raise RuntimeError("No owned hair to test")
        second = apply(65)
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return dict(requested=device, sha256=digest,
                    open_s=round(opened, 3), first=first, adjust=second, options=window._choices(),
                    gpu=gpu.STATUS.copy())
    finally:
        shutdown(app, window)
        window.hide()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="silverlay-qt-") as directory:
        root = Path(directory)
        for name in ("APPDATA", "LOCALAPPDATA", "SILVERLAY_HOME", "QINGYING_HOME"):
            (root/name).mkdir()
            os.environ[name] = str(root/name)
        os.environ.update(QT_QPA_PLATFORM="offscreen", QINGYING_GPU="1" if args.device == "gpu" else "0")
        path = root/("input" + args.portrait.suffix)
        shutil.copyfile(args.portrait, path)
        print(json.dumps(measure(path, args.device), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
