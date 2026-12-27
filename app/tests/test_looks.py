from pathlib import Path
import tempfile
import unittest

import numpy as np

from qingying.looks import CubeFormatError, PRESETS, apply_cube, load_cube


def cube_text(size=2, function=lambda r, g, b: (r, g, b), headers=""):
    lines = [f"LUT_3D_SIZE {size}", headers]
    for b in np.linspace(0, 1, size):
        for g in np.linspace(0, 1, size):
            for r in np.linspace(0, 1, size):
                lines.append(" ".join(str(float(value)) for value in function(r, g, b)))
    return "\n".join(lines) + "\n"


class CubeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "test.cube"

    def tearDown(self):
        self.directory.cleanup()

    def load(self, text):
        self.path.write_text(text, encoding="utf-8")
        return load_cube(self.path)

    def test_identity_3d_and_endpoints(self):
        lut = self.load(cube_text(5))
        source = np.random.default_rng(42).uniform(0, 1, (31, 27, 3)).astype(np.float32)
        source[0, 0] = [0, 0, 0]
        source[0, 1] = [1, 1, 1]
        result = apply_cube(source, lut)
        np.testing.assert_allclose(result, source, atol=2e-7)
        self.assertEqual(result.dtype, np.float32)

    def test_red_fastest_order_is_not_blue_fastest(self):
        lut = self.load(cube_text(function=lambda r, g, b: (b, r, g)))
        source = np.array([[[0.2, 0.4, 0.8], [1, 0, 0]]], dtype=np.float32)
        np.testing.assert_allclose(apply_cube(source, lut), [[[0.8, 0.2, 0.4], [0, 1, 0]]], atol=1e-7)

    def test_strided_and_fortran_inputs(self):
        lut = self.load(cube_text())
        base = np.random.default_rng(7).uniform(0, 1, (8, 9, 3)).astype(np.float32)
        for source in (base[::2, ::2], np.asfortranarray(base), base.transpose(1, 0, 2)):
            with self.subTest(strides=source.strides):
                np.testing.assert_allclose(apply_cube(source, lut), source, atol=2e-7)

    def test_trilinear_mixed_corner_term(self):
        lut = self.load(cube_text(function=lambda r, g, b: (r * g * b, r * b, g * b)))
        source = np.array([[0.25, 0.5, 0.75]], dtype=np.float32)
        np.testing.assert_allclose(apply_cube(source, lut), [[0.09375, 0.1875, 0.375]], atol=1e-7)

    def test_amount_and_input_immutability(self):
        lut = self.load(cube_text(function=lambda r, g, b: (1-r, 1-g, 1-b)))
        source = np.array([[0.1, 0.4, 0.8]], dtype=np.float32)
        original = source.copy()
        np.testing.assert_array_equal(apply_cube(source, lut, 0), source)
        np.testing.assert_allclose(apply_cube(source, lut, 50), [[0.5, 0.5, 0.5]], atol=1e-7)
        np.testing.assert_array_equal(source, original)
        self.assertFalse(np.shares_memory(apply_cube(source, lut, 0), source))

    def test_domain_clamp_per_channel(self):
        lut = self.load(cube_text(headers="DOMAIN_MIN -1 0 0.25\nDOMAIN_MAX 1 2 0.75"))
        source = np.array([[0, 1, 0.5], [-4, 8, 0.5]], dtype=np.float32)
        np.testing.assert_allclose(apply_cube(source, lut), [[0.5, 0.5, 0.5], [0, 1, 0.5]], atol=1e-7)

    def test_bom_comments_and_quoted_title(self):
        lut = self.load('\ufeffTITLE "Warm # title" # note\n' + cube_text(headers="# comment\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1"))
        self.assertEqual(lut.title, "Warm # title")
        self.assertFalse(lut.values.flags.writeable)

    def test_reject_invalid_cube_inputs(self):
        valid = cube_text()
        invalid = [
            "LUT_1D_SIZE 2\n0 0 0\n1 1 1",
            valid.replace("LUT_3D_SIZE 2", "LUT_3D_SIZE 1"),
            valid.replace("LUT_3D_SIZE 2", "LUT_3D_SIZE 65"),
            valid.replace("LUT_3D_SIZE 2", "LUT_3D_SIZE 2.0"),
            "\n".join(valid.splitlines()[:-1]),
            valid + "1 1 1\n",
            valid + "DOMAIN_MIN 0 0 0\n",
            "LUT_3D_SIZE 2\n" + valid,
            valid.replace("0.0 0.0 0.0", "NaN 0 0", 1),
            valid.replace("0.0 0.0 0.0", "Inf 0 0", 1),
            cube_text(headers="DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 0 1"),
            cube_text(headers="LUT_3D_INPUT_RANGE 0 1"),
            cube_text(headers="UNKNOWN_DIRECTIVE 1"),
            cube_text(headers="TITLE \"unterminated"),
        ]
        for text in invalid:
            with self.subTest(text=text[:65]):
                with self.assertRaises(CubeFormatError):
                    self.load(text)

    def test_reject_invalid_amount_and_pixels(self):
        lut = self.load(cube_text())
        for amount in (-1, 101, float("nan"), float("inf"), True):
            with self.subTest(amount=amount):
                with self.assertRaises(ValueError):
                    apply_cube(np.zeros((2, 3), np.float32), lut, amount)
        for source in (np.zeros((2, 4)), np.array([[0, np.nan, 1]]), np.array([[0, np.inf, 1]])):
            with self.assertRaises(ValueError):
                apply_cube(source, lut)

    def test_presets_are_deltas_and_black_white_is_desaturated(self):
        self.assertEqual(PRESETS["自然"], {})
        self.assertEqual(PRESETS["黑白"]["saturation"], -100)


if __name__ == "__main__":
    unittest.main()
