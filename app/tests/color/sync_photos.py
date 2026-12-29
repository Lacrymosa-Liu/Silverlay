"""Compare desktop look sync, with or without RAW Kelvin, to the stdio preset and batch CLI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from interop import APP, card, compare, open_source, set_kelvin, wait


def desktop(args, master, targets, patch):
    from PySide6.QtCore import QTimer
    from main import application, shutdown
    from qingying import batch
    from qingying.dialogs import Groups

    errors = []
    app, window = application([])
    window.error = errors.append

    def choose():
        dialog = app.activeModalWidget()
        try:
            assert isinstance(dialog, Groups)
            dialog.mode.setCurrentIndex(dialog.mode.findData("fixed"))
            dialog.choose(args.groups)
            assert dialog.groups() == args.groups and dialog.ok.isEnabled()
            dialog.ok.click()
        except Exception as exc:
            errors.append(repr(exc))
            if dialog is not None:
                dialog.reject()

    def finish(previous, *, syncing=False):
        wait(app, window, errors, lambda: window.batch_dialog is not previous and not window.batch_dialog.running)
        window.batch_dialog.hide()
        assert len(window.batch_log) == len(targets)
        for row in window.batch_log:
            skip = syncing and args.include_kelvin and not args.expected[row["source"]]
            if skip:
                assert row["status"] == "warning" and "已跳过 RAW 指定色温" in row["message"], row
            else:
                assert row["status"] == "done", row

    try:
        window.show()
        app.processEvents()
        window.open_paths([master, *targets])
        wait(app, window, errors, lambda: window.doc is not None and window.pairs.job is None)
        if window.current_path != master:
            window.focus_path(master)
            wait(app, window, errors, lambda: window.current_path == master and window.pairs.job is None)
        window.nav_buttons[2].click()
        app.processEvents()
        if args.kelvin:
            set_kelvin(app, window, errors, args.kelvin)
        card(app, window, "filter", args.style)
        wait(app, window, errors)
        window._param("exposure", patch["exposure"])
        window.commit()
        wait(app, window, errors)
        assert all(window.params[k] == v for k, v in patch.items())
        window.selected = {master, *targets}
        window._selection_ui()
        assert set(window.selected_paths()) == window.selected
        previous = window.batch_dialog
        QTimer.singleShot(0, choose)
        window.sync_dialog()
        finish(previous, syncing=True)
        items = window.job_items(targets)
        for item in items:
            assert item.params["exposure"] == 0
            assert item.params["raw_kelvin"] == args.expected[item.path]
            assert item.params["filter_style"] == args.style and item.params["filter_amount"] == 80
        assert window.params["exposure"] == patch["exposure"]
        previous = window.batch_dialog
        output = batch.Output(str(args.out / "desktop"), ext=".png", depth=16, profile="srgb",
                              max_edge=args.edge, template="{name}", collision="error")
        window.start_batch("export", items, output=output)
        finish(previous)
    finally:
        shutdown(app, window)


def batch_preset(args, master, targets, patch):
    from test_mcp_server import StdioRPC
    preset = args.out / "style.qypreset"
    rpc = StdioRPC()
    try:
        rpc.initialize()
        rev = rpc.structured("open_photo", dict(path=master, expected_revision=0))["revision"]
        rev = rpc.structured("set_parameters", dict(expected_revision=rev, patch=patch))["revision"]
        rpc.structured("save_preset", dict(expected_revision=rev, path=str(preset),
                                            groups=args.groups, name="Colour sync test"))
    finally:
        rpc.close()
    values = json.loads(preset.read_text("utf8"))["values"]
    keys = {"filter_style", "filter_amount", "lut_path", "lut_amount"}
    if args.include_kelvin:
        keys.add("raw_kelvin")
        assert values["raw_kelvin"] == args.kelvin
    assert set(values) == keys
    assert values["filter_style"] == args.style and values["filter_amount"] == 80
    folder = args.out / "batch"
    subprocess.run([sys.executable, str(APP / "tools/studio_batch.py"), *targets, "--out", str(folder),
                    "--preset", str(preset), "--format", "png", "--max-edge", str(args.edge),
                    "--batch-size", "2"], check=True)
    rows = json.loads((folder / "report.json").read_text("utf8"))["delivery"]
    assert [r["source"] for r in rows] == targets and all(r["status"] == "done" for r in rows)
    return [r["output"] for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ids", nargs="+", required=True, help="Master followed by targets")
    parser.add_argument("--style", default="auto_cinema")
    parser.add_argument("--edge", type=int, default=1200)
    parser.add_argument("--kelvin", type=int, help="Enter a manual temperature on a calibrated RAW master")
    parser.add_argument("--include-kelvin", action="store_true", help="Also select the RAW temperature group")
    args = parser.parse_args()
    if ((args.include_kelvin and args.kelvin is None)
            or (args.kelvin is not None and not 2000 <= args.kelvin <= 12000)):
        parser.error("Choose a master Kelvin in [2000, 12000] before including RAW temperature")
    args.groups = ["raw_balance", "look"] if args.include_kelvin else ["look"]
    args.out = args.out.resolve()
    if args.out.is_relative_to(APP.parent) or len(set(args.ids)) != len(args.ids) or len(args.ids) < 2:
        parser.error("Use a new output outside Git and at least two distinct input IDs")
    args.out.mkdir(parents=True)
    (args.out / "desktop").mkdir()
    os.environ.update(QT_QPA_PLATFORM="offscreen", QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu",
                      SILVERLAY_HOME=str(args.out / "home"))
    sys.path[:0] = [str(APP), str(APP / "tests")]
    from qingying import engine, raw_balance
    sources = [open_source(args, key) for key in args.ids]
    master, *targets = [p for p, digest in sources]
    patch = dict(filter_style=args.style, filter_amount=80., exposure=.24)
    if args.kelvin:
        patch["raw_kelvin"] = args.kelvin
    args.expected = {p: args.kelvin if args.include_kelvin and raw_balance.available(
        engine.load_proxy(p, 1800)) else 0 for p in targets}
    desktop(args, master, targets, patch)
    outputs = batch_preset(args, master, targets, patch)
    results = {}
    for key, path, output in zip(args.ids[1:], targets, outputs, strict=True):
        results[key] = compare(args.out / "desktop" / (Path(path).stem + ".png"), Path(output), 16)
        results[key]["raw_kelvin"] = args.expected[path]
        print(key, args.style, args.expected[path], results[key]["size"], "exact RGB", flush=True)
    assert all(engine.hash_file(path) == digest for path, digest in sources)
    (args.out / "report.json").write_text(json.dumps(results, indent=2), "utf8")


if __name__ == "__main__":
    main()
