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


def set_slider(app, window, errors, key, value):
    page = window.control_pages[key]
    if window.tabs.currentIndex() != page:
        window.nav_buttons[page].click()
    control = window.controls[key]
    window.tabs.widget(page).ensureWidgetVisible(control)
    app.processEvents()
    assert control.slider.isVisible()
    control.slider.setSliderDown(True)
    control.slider.setValue(round(value * control.factor))
    control.slider.setSliderDown(False)
    wait(app, window, errors)
    assert window.params[key] == value


def filter_patch(app, window, errors, style, amount):
    # Check the ordinary card default without forcing it from the test.
    if amount != 80 and window.params["filter_amount"] != amount:
        set_slider(app, window, errors, "filter_amount", amount)
    patch = {"filter_style": style, "filter_amount": float(amount)}
    assert all(window.params[k] == v for k, v in patch.items())
    return patch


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


def canvas_error(window, target, base, mode):
    """Compare the visible edit, factoring out differences in RAW decodes."""
    from PySide6.QtGui import QImage
    assert window.display_revision == window.revision and window.render_tier == mode
    after = window.canvas.source_after
    size = after.width(), after.height()
    assert window.canvas.source_before.size() == after.size()
    ratio = min(1., 640 / max(size))
    reduced = tuple(max(1, round(ratio * n)) for n in size)

    def image(frame):
        # Use the sRGB render before display ICC and clipping overlays.
        q = frame.convertToFormat(QImage.Format.Format_RGB888)
        raw = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())
        return raw[:, :q.width() * 3].reshape(q.height(), q.width(), 3).copy()

    def delivery(path):
        pixels = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)

    def shrink(rgb):
        # Avoid a second 8-bit quantisation when comparing small changes.
        values = cv2.resize(rgb.astype("f4"), reduced, interpolation=cv2.INTER_AREA)
        return values / (257 if rgb.itemsize == 2 else 1)

    canvas = image(after)
    exported = delivery(target)
    result = {"size": list(size), "tier": mode, "compared": list(reduced)}
    if mode == "full":
        assert canvas.shape == exported.shape
        codes = exported if exported.itemsize == 1 else np.rint(exported.astype("f4") / 257).astype("uint8")
        result["max_8bit"] = int(cv2.absdiff(canvas, codes).max())
        assert result["max_8bit"] <= 1, (target.name, result)
    left, right = shrink(canvas), shrink(exported)
    error = np.abs(left - right)
    result.update(mean_output_error=float(error.mean()), p95_output_error=float(np.percentile(error, 95)))
    delta = (left - shrink(image(window.canvas.source_before))) - (right - shrink(delivery(base)))
    error = np.abs(delta)
    result.update(mean_edit_error=float(error.mean()), p95_edit_error=float(np.percentile(error, 95)))
    return result


def set_kelvin(app, window, errors, kelvin):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    window.focus_white_balance()
    app.processEvents()
    assert window.wb_row.isVisible()
    window.wb_mode.setCurrentIndex(window.wb_mode.findData(-1))
    window.wb_kelvin.selectAll()
    QTest.keyClicks(window.wb_kelvin, str(kelvin))
    QTest.keyClick(window.wb_kelvin, Qt.Key.Key_Return)
    wait(app, window, errors)
    assert window.params["raw_kelvin"] == kelvin
    window.nav_buttons[2].click()
    app.processEvents()


def white_balance(app, window, errors, identifier, key):
    from PySide6.QtCore import Qt, QPointF
    from PySide6.QtTest import QTest
    from qingying import raw_balance
    window.reset()
    wait(app, window, errors)
    window.focus_white_balance()
    app.processEvents()
    if key == "wb_auto":
        try:
            patch, _ = raw_balance.automatic(window.preview)
        except ValueError:
            # An ambiguous frame should preserve an existing correction.
            window._param("temperature", 5.)
            window.commit()
            wait(app, window, errors)
            patch = {"temperature": 5.}
        window.wb_auto.click()
    else:
        from neutral import GREYS
        window.wb_diameter.setCurrentIndex(window.wb_diameter.findData(15))
        window.wb_pick.click()
        app.processEvents()
        u, v = GREYS[identifier][1]
        canvas = window.canvas
        rect = canvas.image_rect()
        point = (rect.topLeft() + QPointF(rect.width() * u, rect.height() * v)).toPoint()
        patch = raw_balance.neutral_patch(window.preview, canvas.point_normalized(point, True), 15)
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)
        assert canvas.tool != "picker"
    wait(app, window, errors)
    assert all(window.params[k] == v for k, v in patch.items())
    return patch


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
        checks = looks + films
        if args.kelvin:
            set_kelvin(app, window, errors, args.kelvin)
        else:
            checks.append(("auto", "balance"))
        if args.canvas or args.only:
            checks.insert(0, ("source", "base"))
        if args.only:
            checks.append(("auto", "balance_detail"))
            checks.extend(("auto", "balance_" + key) for _, key in looks)
            checks.extend((group, key + "_ae") for group, key in films)
            checks.extend([("wb", "wb_auto"), ("wb", "wb_pick")])
        if args.sweep:
            assert ("filter", args.sweep) in looks
            checks = [("source", "base"), ("filter", args.sweep)]
            checks.extend(("slider", f"ev{round(ev * 100)}") for ev in args.sweep_ev)
        for group, key in checks:
            if args.only and key not in args.only:
                continue
            t0 = time.monotonic()
            if group == "source":
                updated = rpc.structured("get_parameters", {})
            elif group == "slider":
                exposure = int(key[2:]) / 100.
                set_slider(app, window, errors, "exposure", exposure)
                assert window.params["filter_style"] == args.sweep and window.params["exposure"] == exposure
                updated = rpc.structured("set_parameters", dict(expected_revision=rev,
                                       patch={"exposure": exposure}, reset=False))
            elif group == "auto":
                window.reset()
                wait(app, window, errors)
                window.dir_actions["full"].click()
                window.auto_intent.setCurrentIndex(window.auto_intent.findData("balance"))
                window.just_person.setChecked(False)
                detail = key != "balance"
                for name, control in window.auto_checks.items():
                    control.setChecked(name == "include_light" or (detail and name == "include_detail"))
                window.balanced_strength.number.setValue(85)
                window.apply_auto()
                wait(app, window, errors)
                options = window._choices()
                assert options["intent"] == "balance" and options["include_light"]
                assert not options["include_face"] and options["include_detail"] == detail
                rev = rpc.structured("open_photo", dict(path=path, expected_revision=rev))["revision"]
                updated = rpc.structured("apply_auto", dict(expected_revision=rev, **options))
                remote = updated["analysis"]["patch"]
                local = window.last_report[path]["patch"]
                assert remote == local, (key, (window.doc.width, window.doc.height),
                                         window.doc.metadata.get("preview_only"), remote, local)
                if key.startswith("balance_auto_"):
                    style = key.removeprefix("balance_")
                    card(app, window, "filter", style)
                    wait(app, window, errors)
                    patch = filter_patch(app, window, errors, style, args.amount)
                    updated = rpc.structured("set_parameters", dict(
                        expected_revision=updated["revision"], patch=patch, reset=False))
            elif group == "wb":
                # MCP exposes the editable parameters, not the canvas picker.
                patch = white_balance(app, window, errors, args.id, key)
                updated = rpc.structured("set_parameters", dict(expected_revision=rev, patch=patch, reset=True))
            else:
                identifier = key.removesuffix("_ae")
                card(app, window, group, identifier)
                wait(app, window, errors)
                if group == "film":
                    patch = film_presets.patch(identifier)
                    assert window.home_film_presets.currentData() == identifier
                    if key.endswith("_ae"):
                        window.film_auto_exposure.click()
                        wait(app, window, errors)
                        patch["film_auto_exposure"] = True
                else:
                    patch = filter_patch(app, window, errors, key, args.amount)
                if args.kelvin:
                    patch["raw_kelvin"] = args.kelvin
                assert all(window.params[k] == v for k, v in patch.items())
                updated = rpc.structured("set_parameters", dict(expected_revision=rev, patch=patch, reset=True))
            rev = updated["revision"]
            mismatch = {k for k, v in updated["params"].items() if window.params[k] != v}
            assert not mismatch, mismatch
            if args.canvas:
                window.canvas.set_native(args.canvas == "full")
                wait(app, window, errors, lambda: window.display_revision == window.revision
                     and window.render_tier == args.canvas)
            left = desktop_export(app, window, args, key, errors)
            right = args.out / "mcp" / left.name
            rpc.structured("export_photo", dict(expected_revision=rev, path=str(right), depth=args.depth,
                                                profile="srgb", max_edge=args.edge))
            reports[key] = compare(left, right, args.depth)
            if group in ("filter", "slider") or key.startswith("balance_auto_"):
                reports[key]["filter_amount"] = window.params["filter_amount"]
            if args.canvas:
                reports[key]["canvas"] = canvas_error(window, left, left.with_name("base.png"), args.canvas)
            if args.sweep:
                reports[key]["exposure"] = window.params["exposure"]
            if group == "auto":
                reports[key]["patch"] = window.last_report[path]["patch"]
            if group == "wb" or args.kelvin:
                reports[key]["wb"] = {k: window.params[k] for k in ("raw_kelvin", "temperature", "tint")}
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
    parser.add_argument("--only", nargs="+", help="base, style IDs, films with _ae, balance, "
                        "balance_detail, balance_auto_*, wb_auto or wb_pick")
    parser.add_argument("--amount", type=int, choices=range(101), default=80, metavar="0..100",
                        help="Use the desktop strength slider for adaptive grades")
    parser.add_argument("--sweep", help="Select one adaptive style ID, then move the exposure slider")
    parser.add_argument("--sweep-ev", type=float, nargs="+", metavar="EV",
                        help="Use these stops for --sweep, e.g. 1 1.1 1.2")
    parser.add_argument("--canvas", choices=("preview", "full"),
                        help="Measure the fitted preview or check 100 percent view against native export")
    parser.add_argument("--kelvin", type=int, help="Enter a manual RAW temperature before testing styles")
    args = parser.parse_args()
    if args.sweep_ev:
        if not args.sweep or any(not -3. <= ev <= 3. or round(ev, 2) != ev for ev in args.sweep_ev):
            parser.error("--sweep-ev needs --sweep and stops within ±3 at slider precision")
        if len(set(args.sweep_ev)) != len(args.sweep_ev):
            parser.error("Specify each stop only once")
    else:
        args.sweep_ev = [.2, .4, .6, .8]
    if args.sweep and (args.kelvin or args.only):
        parser.error("Use --sweep independently of --kelvin and --only")
    if args.canvas:
        if args.kelvin or (args.canvas == "full" and args.edge):
            parser.error("Canvas checks require an original base and full view requires native output")
        if args.only and "base" not in args.only:
            args.only.insert(0, "base")
    if args.kelvin is not None and (not 2000 <= args.kelvin <= 12000 or
                                    any(key.startswith(("balance", "wb_")) or key == "base" for key in args.only or [])):
        parser.error("Use 2000 to 12000 K with a digital direction or film")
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
