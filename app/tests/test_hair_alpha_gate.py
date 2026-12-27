"""Dot's 13 contract tests for the experimental hair-only edit gate (not wired into the product)."""
import unittest
import numpy as np
from qingying.hair_alpha_gate import hair_edit_gate, blend_hair_edit
class GateTests(unittest.TestCase):
 def setUp(self):
  self.s=(20,30); self.one=np.ones(self.s,np.float32);self.hair=np.zeros(self.s,np.float32);self.hair[:5,5:25]=1
  self.protect=np.zeros(self.s,np.float32);self.protect[4:18,8:22]=1
  self.kw=dict(person_alpha=self.one,semantic_hair=self.hair,selection=self.one,protected=self.protect,source_alpha=self.one,coordinate_space='oriented_source_pre_geometry',shape=self.s)
 def gate(self,**kw):return hair_edit_gate(**(self.kw|kw))
 def test_person_alpha_not_enough(self):
  with self.assertRaises(ValueError):self.gate(semantic_hair=None)
 def test_required_protection(self):
  with self.assertRaises(ValueError):self.gate(protected=None)
 def test_protected_and_outside_exact(self):
  rng=np.random.default_rng(1);rgb=rng.random((*self.s,3),dtype=np.float32);before=rgb.copy();g=self.gate();out=blend_hair_edit(rgb,np.zeros_like(rgb),g)
  np.testing.assert_array_equal(out[g==0],rgb[g==0]);np.testing.assert_array_equal(rgb,before)
  np.testing.assert_array_equal(out[self.protect>0],rgb[self.protect>0]);self.assertTrue((out[g>0]!=rgb[g>0]).any())
 def test_shape_rejected(self):
  with self.assertRaises(ValueError):self.gate(person_alpha=np.ones((10,15)))
 def test_geometry_rejected(self):
  with self.assertRaises(ValueError):self.gate(coordinate_space='post_geometry')
 def test_nan_rejected(self):
  a=self.one.copy();a[0,0]=np.nan
  with self.assertRaises(ValueError):self.gate(person_alpha=a)
 def test_range_rejected(self):
  with self.assertRaises(ValueError):self.gate(person_alpha=self.one*255)
 def test_transparent_pixels_blocked(self):
  a=self.one.copy();a[:3]=.99;self.assertTrue((self.gate(source_alpha=a)[:3]==0).all())
 def test_low_confidence_fail_closed(self):
  self.assertTrue((self.gate(semantic_hair=self.hair*.89)==0).all())
 def test_selection_limits_edits(self):
  a=self.one.copy();a[:,:15]=0;self.assertTrue((self.gate(selection=a)[:,:15]==0).all())
 def test_no_input_mutation(self):
  old=[x.copy() for x in [self.one,self.hair,self.protect]];self.gate()
  for a,b in zip(old,[self.one,self.hair,self.protect]):np.testing.assert_array_equal(a,b)
 def test_empty_noop(self):
  rgb=np.full((*self.s,3),.1234567,np.float32);np.testing.assert_array_equal(blend_hair_edit(rgb,rgb*.5,self.one*0),rgb)
 def test_nonfinite_candidate_rejected(self):
  rgb=np.ones((*self.s,3),np.float32);bad=rgb.copy();bad[0,0]=np.nan
  with self.assertRaises(ValueError):blend_hair_edit(rgb,bad,self.gate())
if __name__=='__main__':unittest.main(verbosity=2)
