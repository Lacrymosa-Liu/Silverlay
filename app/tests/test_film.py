"""Behavioral film gates against the actual shipped DLL and profile data."""
import concurrent.futures
import unittest
from unittest.mock import patch

import numpy as np

from qingying import film
from qingying.engine import linear_to_srgb


class FilmTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        film.close_engine()

    def setUp(self):
        y, x = np.mgrid[:64, :96].astype(np.float32)
        self.rgb = np.stack((0.02+x/100, 0.03+y/80, 0.04+(x+y)/160), -1)
        self.params = {"film_enabled": True, "film_grain": 0, "film_halation": 0}

    def test_disabled_and_zero_amount_exact_normal_transfer_without_gpu(self):
        expected = linear_to_srgb(self.rgb)
        with patch.object(film, "_get_engine", side_effect=AssertionError("must not load")):
            np.testing.assert_array_equal(film.apply_film(self.rgb, {}), expected)
            np.testing.assert_array_equal(film.apply_film(self.rgb, {"film_enabled": True,
                                          "film_amount": 0}), expected)

    def test_catalog_is_real_material_metadata_and_copy(self):
        rows = film.list_profiles()
        self.assertEqual(len(rows["films"]), 20)
        self.assertEqual(len(rows["papers"]), 8)
        self.assertIn("kodak_2383", {r["id"] for r in rows["papers"]})
        rows["films"][0]["name"] = "mutated"
        self.assertNotEqual(film.list_profiles()["films"][0]["name"], "mutated")

    def test_invalid_materials_and_ranges_rejected(self):
        for delta in ({"film_stock": "../../x"}, {"film_paper": "unknown"},
                      {"film_grain": 101}, {"film_exposure": float("nan")},
                      {"film_enabled": "yes"}, {"film_format_mm": 0}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                film.validate_film_params(delta)

    def test_real_render_preserves_input_and_owned_result(self):
        before = self.rgb.copy()
        output = film.apply_film(self.rgb, self.params)
        saved = output.copy()
        film.apply_film(self.rgb, {**self.params, "film_exposure": 1})
        np.testing.assert_array_equal(output, saved)
        np.testing.assert_array_equal(self.rgb, before)
        self.assertEqual(output.shape, self.rgb.shape)
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(np.all((output >= 0) & (output <= 1)))
        self.assertGreater(np.abs(output-linear_to_srgb(self.rgb)).mean(), .01)

    def test_midgray_and_neutral_ramp_are_not_red_dark_clipped(self):
        # This gate failed on the vendor default DIR path despite all 11
        # official CTests passing. It protects the accepted application setup.
        gray = np.full((48, 64, 3), .18, np.float32)
        middle = film.apply_film(gray, self.params)[24, 32]
        self.assertGreater(float(middle.min()), .30)
        self.assertLess(float(middle.max()), .65)
        self.assertLess(float(np.ptp(middle)), .06)
        ramp = np.repeat(np.linspace(.01, .9, 96, dtype=np.float32)[None, :, None], 3, 2)
        ramp = np.repeat(ramp, 48, 0)
        rendered = film.apply_film(ramp, self.params)[24]
        self.assertTrue(np.all(np.diff(rendered, axis=0) >= -.003))
        self.assertGreater(float(rendered[-1].mean()-rendered[0].mean()), .65)

    def test_film_paper_and_exposure_controls_change_real_output(self):
        base = film.apply_film(self.rgb, self.params)
        for delta in ({"film_stock": "kodak_gold_200"},
                      {"film_paper": "fujifilm_crystal_archive_typeii"},
                      {"film_exposure": 1.0}):
            with self.subTest(delta=delta):
                out = film.apply_film(self.rgb, {**self.params, **delta})
                self.assertGreater(float(np.abs(out-base).mean()), .003)

    def test_reversal_bypasses_paper(self):
        first = film.apply_film(self.rgb, {**self.params, "film_stock": "fujifilm_provia_100f"})
        second = film.apply_film(self.rgb, {**self.params, "film_stock": "fujifilm_provia_100f",
                                          "film_paper": "kodak_2383"})
        np.testing.assert_array_equal(first, second)

    def test_fixed_seed_grain_is_repeatable_and_visible(self):
        p = {**self.params, "film_grain": 80, "film_format_mm": 6}
        first = film.apply_film(self.rgb, p)
        second = film.apply_film(self.rgb, p)
        np.testing.assert_array_equal(first, second)
        base = film.apply_film(self.rgb, self.params)
        self.assertGreater(float(np.abs(first-base).mean()), .0005)

    def test_halation_preserves_flat_field_and_changes_highlight_edges(self):
        gray = np.full((256, 256, 3), .18, np.float32)
        base = film.apply_film(gray, self.params)
        halo = film.apply_film(gray, {**self.params, "film_halation": 100})
        self.assertLess(float(np.abs(halo-base).max()), .035)
        scene = np.full((256, 256, 3), .005, np.float32)
        scene[100:156, 120:136] = 2.0
        base = film.apply_film(scene, self.params)
        halo = film.apply_film(scene, {**self.params, "film_halation": 100,
                                       "film_format_mm": 6})
        self.assertGreater(float(np.abs(halo-base).max()), .015)

    def test_amount_blends_display_result(self):
        full = film.apply_film(self.rgb, self.params)
        half = film.apply_film(self.rgb, {**self.params, "film_amount": 50})
        expected = linear_to_srgb(self.rgb) + np.float32(.5)*(full-linear_to_srgb(self.rgb))
        np.testing.assert_array_equal(half, expected)

    def test_threaded_calls_are_serialized_and_repeatable(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(film.apply_film, self.rgb, self.params) for _ in range(2)]
            a, b = [f.result(timeout=30) for f in tasks]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
