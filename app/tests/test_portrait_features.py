"""Behavior checks for local portrait tools using synthetic, non-private data."""
import unittest

import cv2
import numpy as np

from qingying.portrait_features import apply_features, FEATURE_KEYS, FACE_KEYS, SKIN_KEYS


def synthetic_face(open_mouth=False):
    points = np.full((478, 2), 0.5, np.float32)
    oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,
            400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
    for i, index in enumerate(oval):
        theta = i / len(oval) * np.pi * 2
        points[index] = [.5+.3*np.sin(theta), .5-.4*np.cos(theta)]

    def ellipse(indices, cx, cy, rx, ry, reverse=True):
        for i, index in enumerate(indices):
            theta = np.pi - i/len(indices)*np.pi*2 if reverse else i/len(indices)*np.pi*2
            points[index] = [cx+rx*np.cos(theta), cy+ry*np.sin(theta)]

    ellipse([33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], .38,.4,.075,.025)
    ellipse([263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466], .62,.4,.075,.025,False)
    ellipse([70,63,105,66,107,55,65,52,53,46], .38,.33,.075,.018)
    ellipse([336,296,334,293,300,276,283,282,295,285], .62,.33,.075,.018)
    ellipse([61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185], .5,.69,.13,.055)
    ellipse([78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191], .5,.69,.10,.028 if open_mouth else .001)
    for index, xy in {50:[.34,.58],187:[.33,.62],280:[.66,.58],411:[.67,.62],
                      98:[.44,.55],327:[.56,.55],1:[.5,.51],234:[.2,.5],454:[.8,.5]}.items():
        points[index] = xy
    return {"landmarks": points.tolist(), "bbox": [.2,.1,.6,.8], "face_count": 1}


class PortraitFeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(190)
        self.photo = (rng.random((240, 240, 3), dtype=np.float32)*.05+
                      np.array([.60,.43,.35], np.float32)).astype(np.float32)
        self.mask = np.zeros((240, 240), np.float32)
        self.mask[70:180, 65:175] = 1
        self.face = synthetic_face()

    def test_zero_controls_exact_identity_and_no_mutation(self):
        original = self.photo.copy()
        result = apply_features(self.photo, self.mask, self.face, {key:0 for key in FEATURE_KEYS})
        np.testing.assert_array_equal(result, original)
        np.testing.assert_array_equal(self.photo, original)

    def test_feature_controls_without_face_are_exact_noop(self):
        result = apply_features(self.photo, self.mask, None, {key:100 for key in FACE_KEYS})
        np.testing.assert_array_equal(result, self.photo)

    def test_skin_corrections_never_touch_unmasked_pixels(self):
        original = self.photo.copy()
        for key in SKIN_KEYS:
            with self.subTest(key=key):
                result = apply_features(self.photo, self.mask, None, {key:80})
                np.testing.assert_array_equal(result[self.mask == 0], original[self.mask == 0])
                self.assertTrue(np.isfinite(result).all())
                self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(self.photo, original)

    def test_empty_mask_disables_skin_and_cheek_adjustments(self):
        result = apply_features(self.photo, np.zeros_like(self.mask), self.face,
                                {key:100 for key in SKIN_KEYS+("under_eye","nasolabial","blush")})
        np.testing.assert_array_equal(result, self.photo)

    def test_closed_mouth_whitening_cannot_change_lips_or_skin(self):
        # Even a misleading bright patch behind a closed lip geometry is safe.
        self.photo[158:176, 98:143] = [.88,.84,.74]
        result = apply_features(self.photo, self.mask, self.face, {"teeth_whiten":100})
        np.testing.assert_array_equal(result, self.photo)

    def test_open_mouth_whitening_targets_only_inner_mouth(self):
        self.photo[158:175, 96:144] = [.88,.84,.74]
        result = apply_features(self.photo, self.mask, synthetic_face(True), {"teeth_whiten":100})
        self.assertGreater(float(np.abs(result-self.photo).max()), .005)
        outside = np.ones(self.mask.shape, bool); outside[156:178,94:147] = False
        np.testing.assert_array_equal(result[outside], self.photo[outside])

    def test_lip_color_does_not_recolor_teeth(self):
        self.photo[158:175, 96:144] = [.88,.84,.74]
        result = apply_features(self.photo, self.mask, synthetic_face(True),
                                {"lip_tint":100,"lip_saturation":100})
        np.testing.assert_array_equal(result[164:168,108:132], self.photo[164:168,108:132])
        self.assertGreater(float(np.abs(result-self.photo).max()), .005)

    def test_spot_suppression_changes_small_dark_red_candidate(self):
        self.photo[:] = [.65,.48,.39]
        cv2.circle(self.photo,(120,120),1,(.52,.25,.23),-1)
        result = apply_features(self.photo,self.mask,None,{"skin_blemish":100})
        self.assertGreater(float(result[120,120,1]), float(self.photo[120,120,1]))
        np.testing.assert_array_equal(result[self.mask==0],self.photo[self.mask==0])

    def test_original_lip_colour_exact_identity(self):
        result=apply_features(self.photo,self.mask,self.face,{"lip_tint":100,"lip_color":"original"})
        np.testing.assert_array_equal(result,self.photo)

    def test_lip_palette_preserves_lightness_and_differs_in_chroma(self):
        nude=apply_features(self.photo,self.mask,self.face,{"lip_tint":100,"lip_color":"nude"})
        berry=apply_features(self.photo,self.mask,self.face,{"lip_tint":100,"lip_color":"berry"})
        self.assertGreater(float(np.abs(berry-nude).max()),.02)
        original_l=cv2.cvtColor(self.photo,cv2.COLOR_RGB2Lab)[...,0]
        for result in (nude,berry):
            changed_l=cv2.cvtColor(result,cv2.COLOR_RGB2Lab)[...,0]
            self.assertLess(float(np.abs(changed_l-original_l).max()),.3)

    def test_controls_validate_finite_supported_ranges(self):
        for value in (101, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                apply_features(self.photo, self.mask, self.face, {"skin_uniform":value})

    def test_combined_high_strength_remains_finite_and_bounded(self):
        result = apply_features(self.photo, self.mask, self.face, {key:90 for key in FEATURE_KEYS})
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.all((result>=0)&(result<=1)))
        np.testing.assert_array_equal(result[:15], self.photo[:15])


if __name__ == "__main__":
    unittest.main()
