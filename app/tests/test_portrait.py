"""Image-behavior regression checks, independent of private test photographs."""
import unittest
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from qingying.portrait import apply_skin, detect_face, detect_faces, heal_spots, make_skin_mask


class PortraitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.rgb = (0.35 + rng.random((128, 160, 3), dtype=np.float32) * 0.25).astype(np.float32)
        self.mask = make_skin_mask((128, 160), None, [
            {"mode": "add", "points": [[0.5, 0.5]], "radius": 0.15}
        ])

    def test_zero_controls_are_exact_identity(self):
        before = self.rgb.copy()
        np.testing.assert_array_equal(apply_skin(self.rgb, self.mask, 0, 0), before)
        np.testing.assert_array_equal(self.rgb, before)

    def test_masked_edit_preserves_every_unmasked_pixel(self):
        before = self.rgb.copy()
        output = apply_skin(self.rgb, self.mask, 65, 40)
        np.testing.assert_array_equal(output[self.mask == 0], before[self.mask == 0])
        self.assertGreater(np.abs(output[self.mask > 0] - before[self.mask > 0]).max(), 0)
        np.testing.assert_array_equal(self.rgb, before)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.isfinite(output).all())

    def test_brush_replay_and_erase_work_without_face(self):
        mask = make_skin_mask((200, 200), None, [
            {"mode": "add", "points": [[0.2, 0.5], [0.8, 0.5]], "radius": 0.10},
            {"mode": "erase", "points": [[0.5, 0.5]], "radius": 0.07},
        ])
        self.assertGreater(mask[100, 50], 0.9)
        self.assertLess(mask[100, 100], 0.01)
        self.assertEqual(float(mask[0, 0]), 0)
        self.assertTrue(np.all((mask >= 0) & (mask <= 1)))

    def test_no_face_no_mask_leaves_image_untouched(self):
        mask = make_skin_mask(self.rgb.shape[:2], None)
        np.testing.assert_array_equal(apply_skin(self.rgb, mask, 100, 100), self.rgb)

    def test_smoothing_retains_fine_texture(self):
        yy, xx = np.mgrid[:160, :160]
        checker = ((xx + yy) % 2 * 2 - 1).astype(np.float32) * 0.025
        tone = 0.5 + 0.06 * np.sin(xx / 8) + checker
        photo = np.repeat(tone[..., None], 3, axis=2).astype(np.float32)
        result = apply_skin(photo, np.ones((160, 160), np.float32), 100, 0, detail=100)
        # Alternating-pixel contrast is a proxy for texture; low-frequency tone
        # should change without a broad blur wiping out the fine detail.
        original_contrast = np.mean(np.abs(np.diff(photo[20:-20, 20:-20, 0], axis=1)))
        result_contrast = np.mean(np.abs(np.diff(result[20:-20, 20:-20, 0], axis=1)))
        self.assertGreater(result_contrast, original_contrast * 0.85)
        self.assertGreater(np.max(np.abs(result - photo)), 0.0001)

    def test_float_patch_healing_and_unchanged_background(self):
        photo = np.full((200, 200, 3), 0.5, np.float32)
        photo[95:106, 95:106] = [0.8, 0.15, 0.15]
        result = heal_spots(photo, [{"target": [0.5, 0.5], "source": [0.3, 0.5],
                                    "radius": 0.06, "strength": 1.0}])
        self.assertLess(np.abs(result[100, 100] - 0.5).max(), 0.001)
        np.testing.assert_array_equal(result[:50], photo[:50])
        self.assertEqual(result.dtype, np.float32)

    def test_offline_model_loads_and_no_face_returns_none(self):
        blank = np.full((256, 256, 3), 0.5, np.float32)
        self.assertIsNone(detect_face(blank))

    def test_model_loads_from_chinese_install_directory(self):
        from qingying import portrait
        with tempfile.TemporaryDirectory(prefix="清影模型_测试_", dir=Path(__file__).resolve().parent) as folder:
            path = Path(folder) / "人像定位.task"
            path.write_bytes(portrait.MODEL_PATH.read_bytes())
            # MediaPipe's Windows native logger caches a stderr handle. pytest's
            # per-test fd capture closes it between repeated native creations.
            # Isolate this fresh-install check with a stable child-process pipe;
            # keep actual model initialization/inference, rather than mocking it.
            script = (
                "import sys; from pathlib import Path; import numpy as np; "
                "from qingying import portrait; portrait.MODEL_PATH=Path(sys.argv[1]); "
                "assert portrait.detect_face(np.full((128,128,3),.5,np.float32)) is None; "
                "portrait._close_detector()"
            )
            run = subprocess.run([sys.executable, "-c", script, str(path)],
                                 cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                 timeout=30, creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            self.assertEqual(run.returncode, 0, run.stderr.decode("utf-8", "replace"))

    def test_cropped_face_coordinates_are_safe_to_persist(self):
        small_face = [SimpleNamespace(x=0.4, y=0.4), SimpleNamespace(x=0.6, y=0.6)]
        cropped_face = [SimpleNamespace(x=-0.1, y=-0.2), SimpleNamespace(x=1.1, y=1.2)]
        fake_result = SimpleNamespace(face_landmarks=[small_face, cropped_face])
        fake_detector = SimpleNamespace(detect=lambda image: fake_result)
        with patch("qingying.portrait._get_detector", return_value=fake_detector):
            face = detect_face(self.rgb)
        self.assertEqual(face["face_count"], 2)
        self.assertEqual(face["bbox"], [0.0, 0.0, 1.0, 1.0])
        landmarks = np.asarray(face["landmarks"])
        self.assertTrue(np.all((landmarks >= 0.0) & (landmarks <= 1.0)))

    def test_small_face_crops_map_to_frame_and_deduplicate(self):
        def result(points=()):
            return SimpleNamespace(face_landmarks=[[
                SimpleNamespace(x=x, y=y) for x, y in points]] if points else [])
        # The same face, located by both the center crop and upper-left crop.
        replies = [result(), result([(.4, .2), (.6, .4)]),
                   result([(.45/.65, .35/.65), (.55/.65, .45/.65)]),
                   result(), result(), result()]
        detector = SimpleNamespace(detect=Mock(side_effect=replies))
        with patch("qingying.portrait._get_detector", return_value=detector):
            faces = detect_faces(np.zeros((200, 200, 3), np.float32))
        self.assertEqual(detector.detect.call_count, 6)
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0]["face_count"], 1)
        np.testing.assert_allclose(faces[0]["bbox"], [.45, .35, .10, .10], atol=1e-6)

    def test_normal_detection_does_not_run_crop_fallback(self):
        points = [SimpleNamespace(x=.4, y=.3), SimpleNamespace(x=.6, y=.5)]
        detector = SimpleNamespace(detect=Mock(return_value=SimpleNamespace(face_landmarks=[points])))
        with patch("qingying.portrait._get_detector", return_value=detector):
            self.assertEqual(len(detect_faces(self.rgb)), 1)
        self.assertEqual(detector.detect.call_count, 1)


if __name__ == "__main__":
    unittest.main()
