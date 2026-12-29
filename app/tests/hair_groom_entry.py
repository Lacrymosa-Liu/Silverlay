"""Replay a single licensed portrait through Qt and the real MCP stdio process.

Run from app/ with python -m tests.hair_groom_entry PHOTO --out PRIVATE_DIR.
Use --look silk50 or --look silk to isolate smoothing. For a part-only
check, use --look part65 on a photo with a detected part.
The new directory contains photos, recipes and the test user's local catalogue.
Use a portrait with a single detected face and enough hair to enable the controls.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog

import main
from qingying.dialogs import ExportPanel
from tests.hair_groom_matrix import LOOKS
from tests.test_mcp_server import StdioRPC


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixels(path):
    with Image.open(path) as im:
        return im.size, hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def desktop(photo, out, look):
    app, w = main.application(["Silverlay"])
    w.resize(1600, 1024)
    w.show()
    errors = []
    w.error = errors.append

    def settle():
        deadline = time.monotonic() + 120
        app.processEvents()
        while (w.active_job or w.jobs or w.needs_render or w.timer.isActive() or w.refine_timer.isActive()
               or w._hair_job or w._hair_timer.isActive() or w._hair_pending):
            assert not errors and time.monotonic() < deadline, errors or "Desktop worker timeout"
            app.processEvents()
            time.sleep(.005)
        app.processEvents()
        assert not errors, errors

    def snapshot(name):
        settle()
        assert w.display_revision == w.revision
        assert w.canvas.source_after.save(str(out / (name + ".png")))
        assert w.grab().save(str(out / (name + "-ui.png")))

    def export_panel():
        panel = app.activeModalWidget()
        try:
            assert isinstance(panel, ExportPanel)
            panel.directory.setText(str(out))
            panel.template.setText("Desktop")
            for field, value in ((panel.format, ".png"), (panel.depth, 8), (panel.profile, "srgb")):
                field.setCurrentIndex(field.findData(value))
            panel.resize_check.setChecked(False)
            panel.sidecar.setChecked(False)
            panel.ok.click()
        except Exception as exc:
            errors.append(str(exc))
            if panel:
                panel.reject()

    try:
        w.open_paths([str(photo)])
        settle()
        if w.doc is None:
            w.focus_path(str(photo))
            settle()
        w.set_workspace(1)
        settle()
        w.redetect.click()
        settle()
        assert len(w.faces) == 1 and w.portrait.get("face")
        w.nav_buttons[1].click()
        w.subnav_buttons["发型"].click()
        snapshot("original")
        before = dict(w.params)
        assert not any(before.get(k) for k in LOOKS["strong"])
        values = LOOKS[look].copy()
        if not w.controls["hair_part_fill"].isEnabled():
            values.pop("hair_part_fill", None)
        assert values, f"No controls in {look} are available for this portrait"
        for tab, keys in (("发型", ("hair_part_fill",)), ("发质", ("hair_silk", "hair_strand", "hair_lustre"))):
            if not any(key in values for key in keys):
                continue
            w.subnav_buttons[tab].click()
            settle()
            for key in keys:
                if key in values:
                    edit = w.controls[key].number
                    assert edit.isEnabled() and edit.isVisible()
                    edit.setFocus()
                    edit.selectAll()
                    QTest.keyClicks(edit, str(values[key]))
                    QTest.keyClick(edit, Qt.Key.Key_Return)
                    app.processEvents()
                    assert w.params[key] == values[key]
        snapshot("edited")
        assert dict(w.params) == {**before, **values}
        w.undo()
        settle()
        assert any(w.params[k] != v for k, v in values.items())
        w.redo()
        settle()
        assert all(w.params[k] == v for k, v in values.items())
        recipe = out / "desktop.qingying.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(recipe), "*.json")):
            assert w.save_current()
        w.open_recipe(str(recipe))
        snapshot("reopened")
        assert all(w.params[k] == v for k, v in values.items())
        assert pixels(out / "edited.png") == pixels(out / "reopened.png") != pixels(out / "original.png")
        QTimer.singleShot(80, export_panel)
        w.export_dialog()
        settle()
        assert pixels(out / "Desktop.png")[0] == (w.doc.width, w.doc.height)
        return values
    finally:
        main.shutdown(app, w)
        w.hide()


def studio(photo, out, look, values):
    rpc = StdioRPC()
    revision = 0

    def call(name, **args):
        nonlocal revision
        answer = rpc.structured(name, dict(expected_revision=revision, **args))
        revision = answer["revision"]
        return answer

    def preview(name, before=False):
        result = rpc.call("render_preview", dict(expected_revision=revision, max_edge=1800, before=before))
        data = next(b["data"] for b in result["content"] if b["type"] == "image")
        image = out / (name + ".png")
        image.write_bytes(base64.b64decode(data))
        assert pixels(image) == pixels(out / ("original.png" if before else "edited.png"))

    try:
        rpc.initialize()
        call("open_photo", path=str(photo))
        assert len(call("detect_faces")["faces"]) == 1
        call("select_face", face_id=0)
        hair = rpc.structured("get_parameters", {"include_hair_analysis": True})["hair_analysis"]
        assert {k: v for k, v in LOOKS[look].items() if k in hair["available"]} == values
        params = call("set_parameters", patch=values)["params"]
        assert all(params[k] == v for k, v in values.items())
        assert not any(params.get(k) for k in LOOKS["strong"] if k not in values)
        preview("mcp-before", before=True)
        preview("mcp-after")
        undone = call("undo")["params"]
        assert all(undone[k] == 0 for k in values)
        assert call("redo")["params"] == params
        recipe = out / "mcp.qingying.json"
        call("save_recipe", path=str(recipe))
        assert call("load_recipe", path=str(recipe))["params"] == params
        export = out / "mcp-export.png"
        result = call("export_photo", path=str(export), depth=8, profile="srgb")
        assert result["sha256"] == digest(export)
        assert pixels(export) == pixels(out / "Desktop.png")
        call("load_recipe", path=str(out / "desktop.qingying.json"))
        preview("mcp-from-desktop")
    finally:
        rpc.close()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--look", choices=tuple(LOOKS), default="strong")
    args = parser.parse_args()
    if not __debug__:
        parser.error("This check requires normal Python assertions")
    photo, out = args.photo.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Choose a private folder outside the repository")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(SILVERLAY_HOME=str(out / "catalogue"), QINGYING_GPU="0")
    source = digest(photo)
    values = desktop(photo, out, args.look)
    studio(photo, out, args.look, values)
    assert digest(photo) == source
    record = {"source_sha256": source, "params": values, "preview": pixels(out / "edited.png"),
              "export": pixels(out / "Desktop.png")}
    (out / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    run()
