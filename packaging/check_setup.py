
"""Offline review of the release inputs. Run from the extracted source root."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "app" / "tools"
sys.path.insert(0, str(TOOLS))
import build_windows_runtime as build
import verify_windows_runtime as verify


class WindowsPackage(unittest.TestCase):
    def setUp(self):
        self.lock = json.loads(build.LOCK.read_bytes())

    def test_bootstrap_matches_lock(self):
        cmd = (ROOT / "Install.cmd").read_text("ascii")
        for key in ("url", "filename", "sha256"):
            self.assertIn(self.lock["runtime"][key], cmd)
        self.assertNotIn("ExecutionPolicy", cmd)
        self.assertLess(cmd.index("Get-FileHash -LiteralPath $archive"), cmd.index("ExtractToDirectory"))
        self.assertLess(cmd.index("ExtractToDirectory"), cmd.index("& $exe"))
        for path in ROOT.glob("*.cmd"):
            self.assertNotIn(b"\n", path.read_bytes().replace(b"\r\n", b""))

    def test_source_setup_pins_all_wheels(self):
        lines = (ROOT / "app/requirements-win-amd64.txt").read_text().splitlines()
        self.assertIn("--only-binary=:all:", lines)
        self.assertIn("--require-hashes", lines)
        def canonical(s):
            return re.sub("[-_.]+", "-", s).lower()
        pins = sorted((canonical(k), v, h) for line in lines
                      for k, v, h in re.findall(r"^([\w.-]+)==(\S+) --hash=sha256:([0-9a-f]{64})$", line))
        self.assertEqual(len(pins), 55)
        self.assertEqual(pins, sorted((canonical(w["name"]), w["version"], w["sha256"])
                                      for w in self.lock["wheels"]))

    def test_runtime_from_different_release_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            manifest = runtime / build.LOCK.name
            with self.assertRaises(RuntimeError):
                verify.checked_manifest(runtime)
            manifest.write_bytes(build.LOCK.read_bytes())
            self.assertEqual(verify.checked_manifest(runtime), self.lock)
            manifest.write_text('{"wheels":[]}', encoding="utf8")
            with self.assertRaises(RuntimeError):
                verify.checked_manifest(runtime)

    def test_cache_is_checked_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                build.obtain(cache, "downloads", self.lock["runtime"], True)
            f = cache / "downloads" / self.lock["runtime"]["filename"]
            f.write_bytes(b"corrupt cache")
            with self.assertRaises(ValueError):
                build.obtain(cache, "downloads", self.lock["runtime"], True)
            self.assertEqual(f.read_bytes(), b"corrupt cache")
            with self.assertRaises(FileExistsError):
                build.build(cache, cache, True)

    def test_practice_source_provenance(self):
        raw = json.loads((ROOT / "docs/raw-sources.json").read_bytes())
        photos = json.loads((ROOT / "samples/credits.json").read_bytes())
        self.assertEqual(set(photos), {"garden.jpg", "city.jpg"})
        for name, credit in photos.items():
            self.assertEqual(credit["license"], "CC0 1.0")
            self.assertEqual(raw[credit["source_id"]]["sha256"], credit["source_sha256"])
            payload = (ROOT / "samples/photos" / name).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), credit["sha256"])
            self.assertNotIn(b"Exif\0\0", payload)

    def test_release_counts(self):
        with (ROOT / "docs/validation/batch.csv").open("r", encoding="utf8") as f:
            jobs = list(csv.DictReader(f))
        self.assertEqual([int(r["image"]) for r in jobs], list(range(1, 117)))
        self.assertEqual(sum(r["develop"] == "warning" for r in jobs), 84)
        self.assertTrue(all(r["export"] == "done" and r["profile_verified"] == "1" for r in jobs))


if __name__ == "__main__":
    unittest.main()
