"""Offline Qt acceptance for the three distinct ways to handle a flyaway.

Run one registered photo in a fresh process and an empty private output
directory. Inputs are EXIF-oriented source coordinates. The saved recipes,
project, screenshots and exported photographs are local test data.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit

APP = Path(__file__).resolve().parents[1]
sys.path.append(str(APP))
from qingying import engine, model_runtime, ui
from qingying.dialogs import ExportPanel
from qingying.hair_candidate_dialog import HairCandidateDialog
from tools.flyaway_measure import describe
from check_flyaways import DATA, _sources


def _click(button):
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def _number(control, value):
    box = control.number
    assert box.isEnabled()
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, str(value))
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert abs(box.value()-value) < 1e-5


def _drag(view, points):
    pts = [QPoint(round(x), round(y)) for x, y in points]
    assert all(view.rect().contains(p) for p in pts)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=pts[0])
    for point in pts[1:-1]:
        QTest.mouseMove(view, point)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pts[-1])


def _stroke(canvas, points):
    rect = canvas.image_rect()
    normalised = np.asarray(points)/(np.asarray(canvas.source_size)-1)
    _drag(canvas, normalised*[rect.width(), rect.height()]+[rect.left(), rect.top()])


def _zoom(canvas, point):
    spot = np.asarray(point)/(np.asarray(canvas.source_size)-1)
    for delta in (5, 5, 4):
        r = canvas.image_rect()
        pos = QPointF(r.left()+spot[0]*r.width(), r.top()+spot[1]*r.height())
        assert canvas.rect().contains(pos.toPoint())
        QApplication.sendEvent(canvas, QWheelEvent(
            pos, QPointF(canvas.mapToGlobal(pos.toPoint())), QPoint(), QPoint(0, 120*delta),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))


def _frame(w, *, before=False):
    assert w.render_tier == 'full' and w.display_revision == w.revision
    image = w.canvas.source_before if before else w.canvas.source_after
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    assert (rgb.width(), rgb.height()) == w.source_size()
    data = np.frombuffer(rgb.constBits(), np.uint8).reshape(rgb.height(), rgb.bytesPerLine())
    return data[:, :rgb.width()*3].reshape(rgb.height(), rgb.width(), 3).copy()


def _dialog(trigger, kind, action):
    # Qt runs the file, export and candidate dialogs in nested event loops.
    errors, handled = [], []

    def interact():
        current = QApplication.activeModalWidget()
        try:
            assert isinstance(current, kind), type(current)
            action(current)
            handled.append(True)
        except Exception as exc:
            errors.append(exc)
            if current:
                current.reject()

    QTimer.singleShot(50, interact)
    trigger()
    if errors:
        raise errors[0]
    assert handled


def _file(trigger, path):
    def fill(panel):
        panel.setDirectory(str(path.parent))
        name = panel.findChild(QLineEdit, 'fileNameEdit')
        name.setFocus()
        name.selectAll()
        QTest.keyClicks(name, path.name)
        if panel.selectedFiles() == [str(path)]:
            QTimer.singleShot(25, panel.accept)
        else:
            raise ValueError('File selection failed')

    _dialog(trigger, QFileDialog, fill)


def _window():
    w = ui.MainWindow()
    w.errors = []
    w.error = w.errors.append
    w.resize(1520, 958)
    w.show()
    return w


def _settle(w):
    deadline = time.monotonic()+120
    while True:
        QApplication.processEvents()
        if w.errors:
            raise RuntimeError(w.errors)
        if not (w.active_job or w.jobs or w.needs_render or w.timer.isActive() or
                w.refine_timer.isActive() or w._hair_job or w._hair_pending or w._hair_timer.isActive()):
            return
        if time.monotonic() > deadline:
            raise TimeoutError(w.statusBar().currentMessage())
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 20)


def _mark(key, name, group='texture', kind='remove'):
    labels = json.loads((DATA/(group+'.json')).read_text(encoding='utf8'))
    return np.asarray(next(p for n, _, _, p in labels[key][kind] if n == name))


def _changes(a, b):
    return int(np.count_nonzero(cv2.absdiff(a, b).max(-1) > 2))


def _pairs(folder, boxes, frames):
    for name, (x, y, u, v) in boxes.items():
        roi = np.s_[y:v, x:u]
        strip = np.hstack([image[roi] for image in frames])
        assert cv2.imwrite(str(folder/(name+'.png')), strip[:, :, ::-1])


def _contrast(frames, points):
    low = np.maximum(0, np.floor(points.min(0)-10)).astype(int)
    high = np.ceil(points.max(0)+11).astype(int)
    box = np.s_[low[1]:high[1], low[0]:high[0]]
    return [describe(np.float32(im[box])/255., points-low, 'dark')['contrast'] for im in frames]


def _export(w, folder):
    def choose(panel):
        panel.directory.setText(str(folder))
        panel.format.setCurrentIndex(panel.format.findData('.png'))
        panel.depth.setCurrentIndex(panel.depth.findData(8))
        panel.profile.setCurrentIndex(panel.profile.findData('srgb'))
        panel.resize_check.setChecked(False)
        panel.sidecar.setChecked(False)
        _click(panel.ok)

    _dialog(lambda: _click(w.export_button), ExportPanel, choose)


def _select(w, box, folder, *, apply):
    def choose(d):
        _click(d.polarity.button(2))
        _drag(d.view, box*[d.view.width(), d.view.height()]/w.source_size())
        result.update(count=len(d.candidates), preview=list(d.rgb.shape[1::-1]), box=list(d._box))
        assert not d.chosen() and not d.apply_button.isEnabled()
        d.grab().save(str(folder/'candidates.png'))
        if not apply:
            QTest.keyClick(d, Qt.Key.Key_Escape)
            return
        assert len(d.candidates) == 1 and d.candidates[0]['polarity'] == 'dark'
        d.items.setFocus()
        QTest.keyClick(d.items, Qt.Key.Key_Space)
        assert len(d.chosen()) == 1 and not d.apply_button.isEnabled()
        _click(d.mode.button(2))
        d.grab().save(str(folder/'preview.png'))
        _click(d.apply_button)

    result = {}
    _dialog(lambda: _click(w.hair_candidates_button), HairCandidateDialog, choose)
    return result


def run(photo, folder, case, strength):
    key = photo.stem
    out = dict(id=key, case=case, engine=str(ui.__file__), steps=[])
    w = _window()

    @contextmanager
    def stage(name):
        start = time.perf_counter()
        yield
        _settle(w)
        row = dict(name=name, seconds=round(time.perf_counter()-start, 4),
                   history=w.history_index, tier=w.render_tier)
        out['steps'].append(row)
        print(row, flush=True)

    def history(name, previous, current):
        for button, target in (('undo', previous), ('redo', current)):
            with stage(name+'-'+button):
                _click(getattr(w, button+'_button'))
            assert np.array_equal(_frame(w), target)

    previous = []
    try:
        with stage('load'):
            w.open_paths([str(photo)])
            if w.current_path != str(photo) and not w.locked():
                w.focus_path(str(photo))
        assert w.doc and len(w.faces) == 1
        width, height = w.source_size()
        out['size'] = [width, height]
        with stage('hair'):
            _click(w.mode_buttons[1])
            w.tabs.setCurrentIndex(1)
            _click(w.subnav_buttons['去碎发'])
        focus = [width/2, height/2]
        if case == 'review':
            pts = _mark(key, 'arc', 'marks')
            focus = pts.mean(0)
        if case in ('repair', 'auto'):
            with stage('auto'):
                for control in ('hair_stray_face', 'hair_stray_background'):
                    if w.controls[control].isEnabled():
                        _number(w.controls[control], strength)
            out['auto'] = [w.params[k] for k in ('hair_stray_face', 'hair_stray_background')]
            if case == 'repair':
                focus = [1542, 1741] if key == '190' else [710, 2345]
        with stage('zoom'):
            _zoom(w.canvas, focus)
        source, result = _frame(w, before=True), _frame(w)
        frames = [source]
        if case in ('repair', 'auto'):
            frames.append(result)
            out['auto_changes'] = _changes(source, result)
            w.grab().save(str(folder/'auto.png'))
        if case == 'repair':
            previous.append(result)
            link = key == '190'
            path = ([[1509, 1774], [1524, 1759], [1536, 1750], [1546, 1745], [1557, 1737], [1567, 1733]]
                    if link else _mark(key, 'suit-silver', 'structure', 'protect'))
            with stage('restore'):
                _click(w.recover_button)
                _number(w.recover_size, .5)
                assert w.canvas.tool == 'hair_restore'
                _stroke(w.canvas, path)
            assert [r['target'] for r in w.portrait['hair_restore']] == ['stray']
            result = _frame(w)
            frames.append(result)
            w.grab().save(str(folder/'restore.png'))
            history('restore', previous[-1], result)
            control = ['link-lower', 'link-upper'] if link else ['suit-silver']
            for tag in control:
                pts = _mark(key, tag, 'structure', 'protect')
                mask = np.zeros((height, width), np.uint8)
                cv2.polylines(mask, [np.rint(pts).astype(int)], False, 1, 4 if link else 6)
                where = mask > 0
                changed = [_changes(source[where], f[where]) for f in frames[1:]]
                out[tag] = changed
                assert changed[0] > 0 and changed[1] == 0, (tag, changed)
            checks = (dict(lower=np.s_[1775:1817, 1540:1606], right=np.s_[1790:1990, 1600:1770])
                      if link else dict(side=np.s_[990:1356, 470:557]))
            for name, crop in checks.items():
                out[name] = _changes(source[crop], result[crop])
                assert out[name] and np.array_equal(previous[-1][crop], result[crop])
        if case != 'auto':
            previous.append(result)
            with stage('manual-tab'):
                _click(w.fit_button)
                _click(w.subnav_buttons['手动'])
                _click(w.subnav_buttons['细丝修复'])
            if case == 'review':
                margin = max(width, height)*.058
                box = np.array([pts.min(0)-margin, pts.max(0)+margin])
            elif key == '190':
                pts = _mark(key, 'left-hook')
                box = np.array([[1162, 1795], [1262, 1918]])
            else:
                pts = _mark(key, 'outside-wire')
                box = np.array([[2082, 440], [2217, 556]])
            focus = pts.mean(0)
            with stage('candidate'):
                out['review'] = _select(w, box, folder, apply=case == 'review')
            with stage('locate'):
                _zoom(w.canvas, focus)
            if case != 'review':
                assert not w.portrait['hair_cleanup']
                if case == 'repair':
                    assert not out['review']['count']
                assert np.array_equal(previous[-1], _frame(w))
                with stage('draw'):
                    _click(w.cleanup_button)
                    _number(w.cleanup_size, 2)
                    assert w.canvas.tool == 'hair_cleanup'
                    _stroke(w.canvas, pts)
            result = _frame(w)
            frames.append(result)
            assert len(w.portrait['hair_cleanup']) == 1
            out['brush_changes'] = _changes(previous[-1], result)
            assert out['brush_changes'] > 0
            out['contrast'] = _contrast(frames, pts)
            assert abs(out['contrast'][-1]) < abs(out['contrast'][-2])
            w.grab().save(str(folder/'brush.png'))
            history('confirmed' if case == 'review' else 'draw', previous[-1], result)
        crops = {'190': dict(chain=(1470, 1670, 1610, 1810), short=(1150, 1810, 1271, 1915),
                             lateral=(1600, 1790, 1770, 1990)),
                 '154': dict(suit=(615, 2200, 815, 2510), short=(2050, 398, 2260, 595),
                             side=(459, 942, 610, 1380)),
                 '46': dict(arc=(1550, 1680, 1870, 2180)),
                 '80': dict(temple=(1540, 1400, 1990, 1990), neck=(1320, 2650, 1820, 3110)),
                 '07': dict(shoulder=(1345, 1800, 1665, 2090), edge=(1830, 78, 2080, 347))}
        _pairs(folder, crops[key], frames)
        signature = w.signature()
        recipe, project = folder/'record.json', folder/'review.qystudio'
        with stage('recipe'):
            _file(w.save_current, recipe)
        with stage('save'):
            _file(lambda: _click(w.save_button), project)
        assert project.is_file() and recipe.is_file()
        for name, opener in [('first', None), ('project', 'open_studio_dialog'), ('recipe', 'open_recipe_dialog')]:
            if opener:
                if w.project_path and w.project_version != w.saved_project_version:
                    with stage('save-after-history'):
                        _click(w.save_button)
                assert w.close()
                QApplication.processEvents()
                w = _window()
                with stage('reload-'+name):
                    _file(getattr(w, opener), project if name == 'project' else recipe)
                assert w.signature() == signature
                with stage('zoom-'+name):
                    _click(w.mode_buttons[1])
                    _zoom(w.canvas, focus)
                assert np.array_equal(result, _frame(w))
                if name == 'project':
                    for direction, targets in [('undo', previous[::-1]), ('redo', (previous+[result])[1:])]:
                        for target in targets:
                            with stage(name+'-'+direction):
                                _click(getattr(w, direction+'_button'))
                            assert np.array_equal(target, _frame(w))
            with stage('export-'+name):
                _export(w, folder/name)
            assert len(w.batch_log) == 1 and w.batch_log[0]['status'] == 'done'
            png, = (folder/name).glob('*.png')
            image = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            assert image is not None and image.shape == result.shape and image.dtype == result.dtype
            out[name+'_diff'] = int(np.count_nonzero(image[:, :, ::-1] != result))
            assert not out[name+'_diff']
        return out
    finally:
        if not w._disposed:
            # An assertion may leave a partially edited disposable test window.
            w.saved_project_version = w.project_version
            w.close()
        QApplication.processEvents()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run acceptance with assertions enabled')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--id', required=True, choices=['07', '46', '80', '154', '190'])
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--case', default='auto', choices=['auto', 'review', 'repair', 'manual'])
    cli.add_argument('--strength', type=int, default=100, choices=range(1, 101), metavar='1..100')
    args = cli.parse_args()
    if args.case == 'review' and args.id != '46':
        cli.error('The confirmed candidate is on 46')
    if args.case in ('repair', 'manual') and args.id not in ('154', '190'):
        cli.error('Correction strokes are registered on 154 and 190')
    source = args.root.resolve()/(args.id+'.jpg')
    sha = _sources('dev', {args.id}, fine=True, custom=True)[args.id]['sha256']
    assert engine.hash_file(source) == sha
    dest = args.out.resolve()
    dest.mkdir(parents=True)
    os.environ['SILVERLAY_HOME'] = str(dest/'settings')
    cv2.setNumThreads(2)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    try:
        report = run(source, dest, args.case, args.strength)
        assert engine.hash_file(source) == sha
        report['sha256'] = sha
        (dest/'steps.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    finally:
        model_runtime.close_all()
