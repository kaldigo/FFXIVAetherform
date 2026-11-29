"""Wrap invariants: exact mapped corners, reference-surface fit and sound joins."""
import json,unittest
import numpy as np
import wrap_remaining_surface as w
import build_hybrid_uv_map as h
import refine_hybrid_uv_map as r

@unittest.skipUnless((w.OUT/'report.json').exists(),'Local wrapped candidate absent')
class FixedCornerWrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=np.load(w.OUT/'mapping.npz');cls.old=np.load(w.SOURCE);cls.af=np.load(h.AF);cls.vf=np.load(h.VF);cls.report=json.loads((w.OUT/'report.json').read_text())

    def test_all_native_and_donor_pins_and_addresses_are_bitwise_fixed(self):
        m,old=self.m,self.old;locked=old['lockedUvGuidedVertex'];self.assertEqual(int(locked.sum()),9057)
        for key in ['mappedPosition','vanillaFace','vanillaBary']:np.testing.assert_array_equal(m[key][locked],old[key][locked])
        for key in ['triangles','alignedUv','cornerHasNativeReference','cornerTargetPosition','donorCornerOwner','donorCornerTargetPosition']:
            np.testing.assert_array_equal(m[key],old[key])

    def test_free_vertices_are_wrapped_to_the_actual_vanilla_surface(self):
        m=self.m;free=m['wrappedFreeVertex'];self.assertEqual(int(free.sum()),3232)
        replay=np.einsum('ni,nij->nj',m['vanillaBary'],self.vf['position'][self.vf['triangles'][m['vanillaFace']]])
        np.testing.assert_allclose(m['mappedPosition'],replay,atol=1e-8,rtol=0)
        self.assertLess(self.report['finalWrapEnergy'],self.report['initialWrapEnergy'])
        self.assertGreater(self.report['wrapMovementMm']['maximum'],1e-3)

    def test_orientation_and_centre_trace_remain_valid(self):
        m=self.m;self.assertFalse(r.defects(m['mappedPosition'],m['triangles'],self.vf,self.af['group']).any())
        _,trace,_,_=r.centre_trace(m['afPosition'],m['triangles'],m['mappedPosition'],self.old['mode'])
        self.assertEqual(len(trace),492);self.assertLess(float(abs(trace[:,0]).max()),1e-8)

    def test_wrap_does_not_add_triangle_intersections(self):
        self.assertEqual(self.report['newIntersectionPairs'],[])

    def test_inputs_including_accepted_meshes_and_old_handoff_are_unchanged(self):
        for path,value in self.report['inputHashes'].items():self.assertEqual(h.sha(path),value,path)

if __name__=='__main__':unittest.main()
