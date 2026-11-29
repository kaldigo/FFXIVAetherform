"""Validate one-variable frame comparisons and unchanged source trials."""
import json,unittest
import numpy as np
from diagnose_two_b_v2 import OUT,V2
import build_hybrid_uv_map as h

@unittest.skipUnless((OUT/'report.json').exists(),'Local diagnostic controls absent')
class DiagnosticTests(unittest.TestCase):
    def test_body_rotation_is_orthonormal_and_retains_offset_length(self):
        d=np.load(OUT/'ablations.npz');a=np.load(V2/'attachments.npz');r=d['bodyDerivedRotation']
        np.testing.assert_allclose(r@r.transpose(0,2,1),np.broadcast_to(np.eye(3),r.shape),atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.linalg.det(r),1.,atol=1e-12)
        carried=np.einsum('nij,nj->ni',r,a['sourceOffset'])
        np.testing.assert_allclose(d['bodyRotation'],a['effectiveTargetAnchor']+carried,atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.linalg.norm(carried,axis=1),np.linalg.norm(a['sourceOffset'],axis=1),atol=1e-12,rtol=0)

    def test_intersection_comparison_and_uv_backed_example_are_recorded(self):
        self.assertEqual(len(np.load(OUT/'V2_normal_rotation-crossings.npy')),36)
        self.assertEqual(len(np.load(OUT/'body_rotation_control-crossings.npy')),0)
        evidence=json.loads((OUT/'circled-region-trace.json').read_text());self.assertEqual(evidence['uvBackedVertices'],6);self.assertEqual(evidence['estimatedVertices'],22)
        self.assertTrue(evidence['example']['uvBacked']);self.assertGreater(evidence['example']['normalBasedRotationDegrees'],50);self.assertLess(evidence['example']['bodyDerivedRotationDegrees'],3.)

    def test_sources_and_reconstruction_normals_are_unchanged(self):
        report=json.loads((OUT/'report.json').read_text());self.assertEqual(report['exportedNormalsVsRecalculationMaxError'],0.)
        for path,value in report['inputHashes'].items():self.assertEqual(h.sha(path),value,path)

if __name__=='__main__':unittest.main()
