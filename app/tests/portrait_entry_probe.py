"""Private, opt-in app entry probe. Run in a fresh process, not on a user project.

From app/: python -m tests.portrait_entry_probe MANIFEST OUTPUT CASE --split dev
Use the ordinary Qt widgets, wait for the final preview and read back a
full-resolution PNG through the export panel. Optionally replay via stdio.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from tests import portrait_benchmark as bench


def _read(path, size):
    with Image.open(path) as image:
        if image.size != size or not image.info.get("icc_profile"):
            raise ValueError("Unscaled, tagged PNG expected")
        return np.array(image.convert("RGB"))


def _sheets(samples, folder, prefix):
    for name in samples[0]:
        cells = [row[name] for row in samples]
        Image.fromarray(np.concatenate(cells, axis=1)).save(folder / f"{prefix}-{name}.png")


def _desktop(source, folder, digest, intent, portrait_only, manual, subject=None, all_people=False):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    from qingying import dialogs, engine, geometry, portrait, ui

    app = QApplication.instance() or QApplication([])
    window = ui.MainWindow()
    errors = []
    window.error = lambda message: errors.append(str(message))
    window.resize(1550, 960)
    window.show()
    summary, native, preview = {}, [], []
    original_points = None
    group = []
    doc = engine.load_document(source)
    full_size = (doc.width, doc.height)

    def idle():
        deadline = time.monotonic() + 450
        while True:
            app.processEvents()
            if errors:
                raise RuntimeError(errors)
            if time.monotonic() > deadline:
                raise TimeoutError("No settled desktop preview")
            if not (window.active_job or window.jobs or window.needs_render
                    or window.timer.isActive() or window.refine_timer.isActive()
                    or window._auto_timer.isActive()):
                break
            time.sleep(.007)

    def export(label):
        def respond():
            dialog = app.activeModalWidget()
            try:
                if not isinstance(dialog, dialogs.ExportPanel):
                    raise RuntimeError("Unexpected export dialog")
                dialog.directory.setText(str(folder))
                dialog.template.setText("{name}_" + label)
                for widget, key in ((dialog.format, ".png"), (dialog.depth, 8), (dialog.profile, "srgb")):
                    widget.setCurrentIndex(widget.findData(key))
                dialog.resize_check.setChecked(False)
                dialog.sidecar.setChecked(False)
                dialog.update_example()
                with patch.object(QMessageBox, "warning", side_effect=RuntimeError("Invalid export")):
                    dialog.validate()
                if not dialog.result():
                    raise RuntimeError("Export was cancelled")
            except Exception as exc:
                errors.append(str(exc))
                if dialog is not None:
                    dialog.close()

        QTimer.singleShot(40, respond)
        window.export_dialog()
        idle()
        if window.batch_dialog:
            window.batch_dialog.hide()
        return _read(folder / f"{source.stem}_{label}.png", full_size)

    def record(label):
        nonlocal original_points
        if window.render_tier != "preview" or window.display_revision != window.revision:
            raise RuntimeError("Stale canvas")
        shot = folder / f"{label}_preview.png"
        if not window.grab().save(str(folder / f"{label}_screen.png")):
            raise RuntimeError("Could not save desktop capture")
        if not window.canvas.after.save(str(shot)):
            raise RuntimeError("Could not save preview")
        face = window.portrait["face"]
        points = np.asarray(face["landmarks"])
        if original_points is None:
            original_points = points.copy()
        elif not np.array_equal(points, original_points):
            raise ValueError("The original landmark reference moved between edits")
        params, state = window.snapshot()
        selected = {k: params[k] for k in geometry.ALL_FACE_KEYS if params.get(k)}
        row = dict(choices=window._choices(), controls=selected, full_size=full_size,
                   widgets={k: window.controls[k].number.value() for k in geometry.ALL_FACE_KEYS
                            if k in window.controls})
        if any(abs(shown - selected.get(key, 0)) > .501 for key, shown in row["widgets"].items()):
            raise ValueError("Displayed control exceeds whole-step rounding")
        if all_people:
            # Freeze the detected set before the first edit. A disappearing
            # or duplicated subject must not quietly disappear from the test.
            others = [f for f in window.faces if f["landmarks"] != face["landmarks"]]
            if not group:
                group.extend([face, *others])
            if len(group) < 2 or [face, *others] != group:
                raise ValueError("Group changed between controls")
            if label != "original":
                saved = [r["face"] for r in state.get("people", [])]
                if (not row["choices"]["all_people"] or len(saved) != len(others)
                        or any(f not in saved for f in others)):
                    raise ValueError("Group positions missing from recipe")
        tracked = group or [face]
        measured = {"preview": bench.measured(window.preview, params, state, tracked),
                    "export": bench.measured(doc, params, state, tracked)}
        if window.canvas.source_map is not None:
            measured["canvas"] = [bench.measure_field(f, window.canvas.source_map) for f in tracked]
        row.update({k: values[0] for k, values in measured.items()})
        if all_people:
            row["group"] = [dict(bbox=f["bbox"], **{k: v[i] for k, v in measured.items()})
                            for i, f in enumerate(tracked)]
        with Image.open(shot) as image:
            row["preview_size"] = image.size
            pixels = np.array(image.convert("RGB"))
        actual = engine.render(window.preview, params, portrait_state=state)
        delta = cv2.absdiff(pixels, np.rint(actual*255).astype("uint8"))
        row["canvas_vs_direct"] = [float(delta.mean()), int(delta.max())]
        preview.append(bench._samples(pixels, tracked))
        final = export(label)
        row["export_hash"] = sha256(final).hexdigest()
        native.append(bench._samples(final, tracked))
        summary[label] = row
        (folder / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _sheets(native, folder, "export")
        _sheets(preview, folder, "canvas")
        print(label, row["canvas_vs_direct"], row["export"]["p95_px"], flush=True)
        if delta.max() > 1:
            raise ValueError("Desktop preview differs from the direct renderer")

    try:
        window.open_paths([str(source)])
        idle()
        if not window.portrait.get("face"):
            window.detect_portrait(show_mask=False)
            idle()
        if not window.portrait.get("face"):
            raise ValueError("No detected primary face")
        if subject or all_people:
            window.nav_buttons[2].click()
            idle()
            if not window.subject_select.isVisible() or not window.subject_select.isEnabled():
                raise ValueError("Portrait treatment selector is unavailable")
        if window.just_person.isChecked() != portrait_only:
            window.just_person.click()
        if intent:
            window.auto_intent.setCurrentIndex(window.auto_intent.findData(intent))
        idle()
        record("original")
        for label, level in (("low", 25), ("normal", 74), ("high", 98)):
            window.auto_shape.slider.setValue(level)
            if label == "low":
                if subject:
                    # Activating the treatment combo itself requests auto.
                    # A second click would hide a disconnected selector.
                    combo = window.subject_select
                    index = combo.findData(subject)
                    if index < 0:
                        raise ValueError("Treatment missing from desktop")
                    combo.setCurrentIndex(index)
                    combo.activated.emit(index)
                if all_people:
                    # Changing the active person's treatment clears the
                    # group check. Enable it afterwards, as on the desktop.
                    idle()
                    if not window.more_options.isChecked():
                        window.more_options.click()
                    idle()
                    check = window.auto_checks["all_people"]
                    if not check.isEnabled() or not check.isVisible():
                        raise ValueError("All-people checkbox unavailable")
                    if not check.isChecked():
                        check.click()
                if not subject:
                    window.balanced_button.click()
            idle()
            report = window.last_report[window.current_path]
            if subject and (report["subject"] != subject or window._choices()["subject"] != subject):
                raise ValueError("Treatment changed between slider steps")
            if report["shape"] != level:
                raise ValueError("Shape did not reach the automatic recommendation")
            record(label)

        snapshot = window.snapshot()
        window.undo_button.click()
        idle()
        if window.params == snapshot[0]:
            raise ValueError("Undo did not restore the preceding settings")
        window.redo_button.click()
        idle()
        if window.snapshot() != snapshot:
            raise ValueError("Redo changed the recipe")
        if manual:
            window.nav_buttons[5].click()
            control = window.controls["nose_width"]
            control.slider.setValue(-70)
            control.committed.emit()
            idle()
            if window.params["nose_width"] != -70:
                raise ValueError("Manual edit did not reach the recipe")
            record("manual")
        if engine.hash_file(source) != digest:
            raise ValueError("Test copy changed")
        return summary
    finally:
        window.saved_signature = window.signature()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
            window.close()
            app.processEvents()
        portrait.close_models()


def _replay(source, folder, entries, labels):
    from tests.test_mcp_server import StdioRPC
    checks = {}
    for label in labels:
        row = entries[label]
        rpc = StdioRPC()
        try:
            rpc.initialize()
            opened = rpc.structured("open_photo", dict(path=str(source), expected_revision=0))
            choices = dict(row["choices"], expected_revision=opened["revision"])
            plan = rpc.structured("analyze_photo", {k: v for k, v in choices.items() if k != "all_people"})
            active = rpc.structured("apply_auto", choices)
            if plan["patch"] != active["analysis"]["patch"]:
                raise ValueError("Analysis does not match the applied patch")
            path = folder / f"{label}_rpc.png"
            rpc.structured("export_photo", dict(path=str(path), profile="srgb", depth=8,
                                                expected_revision=active["revision"]))
            pixels = _read(path, tuple(row["full_size"]))
            checks[label] = dict(identical=sha256(pixels).hexdigest() == row["export_hash"],
                                 changed_controls=[k for k in bench.geometry.ALL_FACE_KEYS
                                                   if active["params"].get(k, 0) != row["controls"].get(k, 0)])
            (folder / "rpc.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
            print(label, checks[label], flush=True)
            if not checks[label]["identical"] or checks[label]["changed_controls"]:
                raise ValueError("Desktop and MCP disagree")
        finally:
            rpc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("case")
    parser.add_argument("--split", choices=("dev", "blind"), required=True)
    parser.add_argument("--intent", choices=("cover", "natural"))
    parser.add_argument("--portrait-only", action="store_true")
    parser.add_argument("--subject", choices=list(dict(bench.treatments.CHOICES)),
                        help="activate a treatment in the visible portrait selector")
    parser.add_argument("--all-people", action="store_true",
                        help="select all detected people and verify each one separately")
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--rpc", nargs="+", choices=("low", "normal", "high"))
    args = parser.parse_args()
    selected = [(k, p, h) for k, p, h in bench.cases(args.manifest, args.split) if k == args.case]
    if len(selected) != 1:
        parser.error("Select a single photo from the requested split")
    name, original, digest = selected[0]
    folder = args.output.resolve() / name
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / (name + original.suffix)
    shutil.copyfile(original, source)
    from qingying import engine
    if engine.hash_file(source) != digest:
        raise ValueError("Unexpected input bytes")
    cv2.setNumThreads(1)
    os.environ["SILVERLAY_HOME"] = os.environ["QINGYING_HOME"] = str(folder / "qt-home")
    entries = _desktop(source, folder, digest, args.intent, args.portrait_only, args.manual,
                       args.subject, args.all_people)
    if args.rpc:
        os.environ["SILVERLAY_HOME"] = os.environ["QINGYING_HOME"] = str(folder / "rpc-home")
        _replay(source, folder, entries, args.rpc)
    if engine.hash_file(source) != digest or engine.hash_file(original) != digest:
        raise ValueError("Source changed")


if __name__ == "__main__":
    main()
