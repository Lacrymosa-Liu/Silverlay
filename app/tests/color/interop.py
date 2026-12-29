"""Drive actual Qt cards, the export queue and MCP stdio on the same local input."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

APP = Path(__file__).resolve().parents[2]


def open_source(args, identifier=None):
    from qingying import engine
    identifier = identifier or args.id
    with Path(__file__).with_name("sources.csv").open(encoding="utf8", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if r["id"] == identifier)
    path = (args.sources / row["file"]).resolve()
    if engine.hash_file(path) != row["sha256"]:
        raise ValueError(f"Source digest mismatch on {identifier}")
    return str(path), row["sha256"]


def wait(app, window, errors, extra=lambda: True):
    start = time.monotonic()
    while True:
        app.processEvents()
        if errors:
            raise RuntimeError(errors)
        if not (window.active_job or window.jobs or window.needs_render or
                window.timer.isActive() or window.refine_timer.isActive()) and extra():
            return
        if time.monotonic() - start > 100:
            raise TimeoutError("Waiting for editor workers")
        time.sleep(.02)


def card(app, window, group, identifier):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.dir_actions[group].click()
    cards = window.card_lists[group]
    if group == "filter":
        window.filter_category.setCurrentText("自适应调色")
        assert sum(not cards.item(i).isHidden() for i in range(cards.count())) == 6
    else:
        assert cards.count() == 6
    item = next(cards.item(i) for i in range(cards.count())
                if cards.item(i).data(Qt.ItemDataRole.UserRole) == identifier)
    window.tabs.widget(2).ensureWidgetVisible(cards)
    cards.scrollToItem(item)
    app.processEvents()
    pos = cards.visualItemRect(item).center()
    assert cards.isVisible() and not item.isHidden() and cards.itemAt(pos) == item
    QTest.mouseClick(cards.viewport(), Qt.MouseButton.LeftButton, pos=pos)


def desktop_export(app, window, args, identifier, errors):
    from PySide6.QtCore import QTimer
    from qingying.dialogs import ExportPanel

    def configure():
        panel = app.activeModalWidget()
        try:
            assert isinstance(panel, ExportPanel)
            panel.directory.setText(str(args.out / "desktop"))
            panel.format.setCurrentIndex(panel.format.findData(".png"))
            panel.depth.setCurrentIndex(panel.depth.findData(args.depth))
            panel.profile.setCurrentIndex(panel.profile.findData("srgb"))
            panel.template.setText(identifier)
            panel.sidecar.setChecked(False)
            panel.resize_check.setChecked(bool(args.edge))
            if args.edge:
                panel.resize_px.setValue(args.edge)
            assert panel.delivery_paths() == [window.current_path]
            settings = panel.settings()
            assert settings.depth == args.depth and settings.max_edge == args.edge
            panel.ok.click()
        except Exception as exc:
            errors.append(repr(exc))
            if panel is not None:
                panel.reject()

    previous = window.batch_dialog
    QTimer.singleShot(0, configure)
    window.export_dialog()
    wait(app, window, errors, lambda: window.batch_dialog is not previous and not window.batch_dialog.running)
    window.batch_dialog.hide()
    path = args.out / "desktop" / (identifier + ".png")
    if not path.exists():
        raise ValueError(window.batch_log)
    return path


def compare(a, b, depth):
    def pixels(path):
        with Image.open(path) as im:
            assert im.info.get("icc_profile")
        px = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        assert px.dtype.itemsize * 8 == depth
        return cv2.cvtColor(px, cv2.COLOR_BGR2RGB)
    left, right = pixels(a), pixels(b)
    if not np.array_equal(left, right):
        raise ValueError((a.name, "Export mismatch", int(cv2.absdiff(left, right).max())))
    return dict(size=list(left.shape[1::-1]), depth=depth, pixels_sha256=hashlib.sha256(left).hexdigest())


def run(args):
    from main import application, shutdown
    from qingying import engine, film_presets, styles
    from test_mcp_server import StdioRPC

    path, digest = open_source(args)
    errors, reports = [], {}
    app, window = application([])
    window.error = errors.append
    rpc = StdioRPC()
    try:
        rpc.initialize()
        cards = rpc.structured("list_styles")["filters"]
        assert cards == styles.get_style_catalog()["filters"]
        rev = rpc.structured("open_photo", dict(path=path, expected_revision=0))["revision"]
        window.show()
        app.processEvents()
        window.open_paths([path])
        wait(app, window, errors, lambda: window.doc is not None and window.pairs.job is None)
        assert window.doc.source_hash == digest
        window.nav_buttons[2].click()
        app.processEvents()
        assert window.direction_tab == "full" and window.film_quick.isVisible()
        assert window.home_film_presets.count() == 7
        looks = [("filter", c["id"]) for c in cards if c["id"].startswith("auto_")]
        films = [("film", c["id"]) for c in film_presets.catalog()]
        assert len(looks) == len(films) == 6
        for group, key in looks + films + [("auto", "balance")]:
            if args.only and key not in args.only:
                continue
            t0 = time.monotonic()
            if group == "auto":
                window.reset()
                wait(app, window, errors)
                window.dir_actions["full"].click()
                window.auto_intent.setCurrentIndex(window.auto_intent.findData(key))
                window.just_person.setChecked(False)
                for name, control in window.auto_checks.items():
                    control.setChecked(name == "include_light")
                window.balanced_strength.number.setValue(85)
                window.apply_auto()
                wait(app, window, errors)
                options = window._choices()
                assert options["intent"] == "balance" and options["include_light"]
                assert not (options["include_face"] or options["include_detail"])
                rev = rpc.structured("open_photo", dict(path=path, expected_revision=rev))["revision"]
                updated = rpc.structured("apply_auto", dict(expected_revision=rev, **options))
                assert updated["analysis"]["patch"] == window.last_report[path]["patch"]
            else:
                card(app, window, group, key)
                wait(app, window, errors)
                if group == "film":
                    patch = film_presets.patch(key)
                    assert window.home_film_presets.currentData() == key
                else:
                    patch = {"filter_style": key, "filter_amount": 80.}
                assert all(window.params[k] == v for k, v in patch.items())
                updated = rpc.structured("set_parameters", dict(expected_revision=rev, patch=patch, reset=True))
            rev = updated["revision"]
            mismatch = {k for k, v in updated["params"].items() if window.params[k] != v}
            assert not mismatch, mismatch
            left = desktop_export(app, window, args, key, errors)
            right = args.out / "mcp" / left.name
            rpc.structured("export_photo", dict(expected_revision=rev, path=str(right), depth=args.depth,
                                                profile="srgb", max_edge=args.edge))
            reports[key] = compare(left, right, args.depth)
            print(args.id, key, reports[key]["size"], "exact RGB", round(time.monotonic()-t0, 2), "s", flush=True)
            (args.out / "report.json").write_text(json.dumps(reports, indent=2), "utf8")
        assert reports and (not args.only or set(args.only) == set(reports))
        assert engine.hash_file(path) == digest
    finally:
        rpc.close()
        shutdown(app, window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--id", default="w1")
    parser.add_argument("--depth", type=int, choices=[8, 16], default=8)
    parser.add_argument("--edge", type=int, default=None)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.is_relative_to(APP.parent):
        parser.error("Keep photo outputs outside Git")
    args.out.mkdir(parents=True)
    for directory in ("desktop", "mcp"):
        (args.out / directory).mkdir()
    os.environ.update(QT_QPA_PLATFORM="offscreen", QINGYING_GPU="0", QINGYING_FILM_BACKEND="cpu",
                      SILVERLAY_HOME=str(args.out / "home"))
    sys.path[:0] = [str(APP), str(APP / "tests")]
    run(args)


if __name__ == "__main__":
    main()
