"""Verify the bundled Qt project on two samples without writing to any photos."""
from pathlib import Path
import hashlib
import os
import sys
import time
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'app'))
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
os.environ['QINGYING_GPU'] = '0'
from main import application, shutdown


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def run():
    photos = [ROOT / 'samples' / 'photos' / n for n in ('garden.jpg', 'city.jpg')]
    def fingerprints():
        return [hashlib.sha256(f.read_bytes()).hexdigest() for f in photos]
    initial = fingerprints()
    app, w = application([])
    errors = []
    w.error = errors.append

    def settle():
        start = time.monotonic()
        while True:
            app.processEvents()
            verify(not errors, str(errors))
            if not (w.active_job is not None or w.jobs or w.needs_render or w.timer.isActive() or w.refine_timer.isActive()):
                break
            verify(time.monotonic() - start < 45, 'UI worker timeout')
            time.sleep(0.015)

    try:
        w.show()
        app.processEvents()
        verify(len(w.nav_buttons) == 9, 'Missing category')
        w.open_paths([str(p) for p in photos])
        settle()
        verify(w.doc is not None and w.filmstrip.count() == 2, 'Import failed')
        for i, button in w.nav_buttons.items():
            button.click()
            settle()
            verify(w.tabs.currentIndex() == i, f'Navigation failed at {i}')
        print('OK | 9 categories, 2 imported photos', flush=True)
        w.nav_buttons[3].click()
        w._param('exposure', .35)
        w.commit()
        settle()
        verify(w.params['exposure'] == .35, 'Exposure not set')
        w.undo()
        settle()
        verify(w.params['exposure'] == 0, 'Undo failed')
        w.redo()
        settle()
        verify(w.params['exposure'] == .35, 'Redo failed')
        w.filmstrip.setCurrentRow(1)
        settle()
        verify(Path(w.current_path) == photos[1] and w.params['exposure'] == 0, 'Unexpected state on second photo')
        w.filmstrip.setCurrentRow(0)
        settle()
        verify(Path(w.current_path) == photos[0] and w.params['exposure'] == .35, 'Lost first edit')
        w.undo()
        settle()
        verify(initial == fingerprints(), 'Source changed')
        print('OK | Exposure, undo/redo, independent edit state, unchanged original files', flush=True)
    finally:
        w.hide()
        shutdown(app, w)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix="silverlay-studio-") as temp:
        os.environ["SILVERLAY_HOME"] = temp
        run()
