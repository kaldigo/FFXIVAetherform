"""Checks that armpit diagnosis uses reference geometry and corner order."""
import json,unittest
import numpy as np
import inspect_armpit_triangles as a
from align_uv_boundaries import cross2

@unittest.skipUnless((a.OUT/'report.json').exists(),'Local armpit audit absent')
class ArmpitDiagnosticsTests(unittest.TestCase):
    def test_reference_uv_order_verifies_the_fold_independently_of_lighting(self):
        d=np.load(a.OUT/'diagnostics.npz');available=d['cornerHasNativeUv'].all(1)
        expected=d['expectedUv'][available];actual=d['recoveredUv'][available]
        before=cross2(expected[:,1]-expected[:,0],expected[:,2]-expected[:,0])
        after=cross2(actual[:,1]-actual[:,0],actual[:,2]-actual[:,0])
        self.assertEqual(int(available.sum()),10)
        self.assertTrue((before*after<0).all())
        report=json.loads((a.OUT/'report.json').read_text())
        for row in report['faces']:
            for c,kind in enumerate(row['cornerKinds']):
                if kind=='native':np.testing.assert_allclose(row['expectedAlignedUv'][c],row['recoveredVanillaUv'][c],atol=1e-10,rtol=0)

    def test_donor_projection_crosses_into_the_known_native_domain(self):
        report=json.loads((a.OUT/'report.json').read_text())
        self.assertTrue(report['allFlaggedFacesMixNativeAndLunar'])
        self.assertEqual(report['donorVerticesLandingInKnownNativeSkin'],8)
        self.assertEqual(report['collapsedFaces'],0)
        for row in report['donorBindings']:
            self.assertFalse(row['hasDirectNativeReference'])
            self.assertEqual(row['source'],'lunar_top')
            if row['targetHasRetainedNativeUv']:
                self.assertGreater(row['uvDisplacementPixels2048'],6)

    def test_audit_did_not_change_its_sources(self):
        report=json.loads((a.OUT/'report.json').read_text())
        for path,value in report['inputHashes'].items():self.assertEqual(a.h.sha(path),value,path)

if __name__=='__main__':unittest.main()
