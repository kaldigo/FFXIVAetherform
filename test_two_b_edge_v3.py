"""Independent invariants for smooth relief and exact-pin panty-edge constraints."""
import json,unittest
import numpy as np
from refit_two_b_edge_v3 import OUT,edge_constraints
from redo_two_b_offsets import OUT as V2
from diagnose_two_b_v2 import OUT as DIAG
from reference_surface import areas
from mesh_crossings import crossing_pairs
import build_hybrid_uv_map as h

@unittest.skipUnless((OUT/'report.json').exists(),'Local V3 trial absent')
class EdgeTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=np.load(OUT/'reconstruction/normal-map-reference.npz');cls.m=np.load(OUT/'refit.npz');cls.a=np.load(OUT/'attachments.npz');cls.old=np.load(V2/'reconstruction/normal-map-reference.npz');cls.report=json.loads((OUT/'report.json').read_text());cls.review=json.loads((OUT/'comparison-audit.json').read_text())

    def test_bulge_controls_and_curves_are_bitwise_unchanged(self):
        g=self.g;fixed=g['fixedProfileVertex'];self.assertEqual(len(fixed),1709)
        np.testing.assert_array_equal(g['position'][fixed],g['authoredCurveBaseline'][fixed]);np.testing.assert_array_equal(g['authoredCurveBaseline'],self.old['authoredCurveBaseline'])

    def test_skin_relief_is_smoother_without_changing_cloth_relief(self):
        data=self.review['skinRelief'];self.assertLess(data['V3']['heightBendingEnergy'],.1*data['V2']['heightBendingEnergy']);self.assertLess(data['V3']['cuffReliefMm']['maximum'],.15)
        t=self.g['triangles'];skin=np.zeros(len(self.g['position']),bool);cloth=skin.copy();skin[np.unique(t[self.g['group']=='legs_skin'])]=True;cloth[np.unique(t[self.g['group']!='legs_skin'])]=True
        np.testing.assert_allclose(self.g['position'][cloth&~skin],self.old['position'][cloth&~skin],atol=1e-8,rtol=0)

    def test_uv_backed_points_and_body_attachment_targets_remain_exact(self):
        a=self.a;fixed=a['uvBackedVertex'];self.assertEqual(int(fixed.sum()),3111)
        np.testing.assert_array_equal(self.m['position'][fixed],a['initialBodyRotationPosition'][fixed]);np.testing.assert_array_equal(a['effectiveTargetAnchor'][fixed],a['previousEffectiveTargetAnchor'][fixed])
        edge=a['edgeVertex'];pins=edge[fixed[edge]];self.assertEqual(len(pins),78);oldcontrol=np.load(DIAG/'ablations.npz')['bodyRotation'];np.testing.assert_array_equal(self.m['position'][pins],oldcontrol[pins])

    def test_original_edge_curvature_match_improves_between_pins(self):
        self.assertEqual(len(self.report['edgeLoops']),2)
        for row in self.report['edgeLoops']:
            self.assertEqual(row['fixedUvVertices'],39);self.assertLess(row['curvatureErrorAccepted'],.8*row['curvatureErrorBefore'])
        self.assertEqual(self.review['initialFixedEndpointAngleDegrees'],self.review['finalFixedEndpointAngleDegrees'])

    def test_edge_constraint_does_not_deform_an_identity_fit(self):
        p=self.g['position'];t=self.g['triangles'];R=np.broadcast_to(np.eye(3),(len(p),3,3));ids,q,_,_=edge_constraints(p,t,self.g['group'],p,R,self.a['uvBackedVertex'])
        np.testing.assert_allclose(q[ids],p[ids],atol=1e-8,rtol=0)

    def test_offsets_topology_weights_and_cloth_uvs_survive(self):
        a=self.a;m=self.m;np.testing.assert_allclose(m['position'],a['effectiveTargetAnchor']+a['transportedOffset'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.linalg.norm(a['transportedOffset'],axis=1),np.linalg.norm(a['sourceOffset'],axis=1),atol=1e-12,rtol=0)
        np.testing.assert_array_equal(m['triangles'],self.g['triangles']);np.testing.assert_array_equal(m['weights'],self.g['weights']);cloth=self.g['group']!='legs_skin';np.testing.assert_array_equal(m['uv'][cloth],self.g['uv'][cloth]);np.testing.assert_allclose(m['weights'].sum(-1),1,atol=1e-12)

    def test_no_collapses_or_self_intersections(self):
        p=self.m['position'];t=self.m['triangles'];self.assertGreater(float(areas(p[t]).min()),1e-9)
        self.assertEqual(len(crossing_pairs(p[t],p[t],self_faces=t)),0)

    def test_all_source_trials_and_body_resources_are_unchanged(self):
        for path,value in self.report['inputHashes'].items():self.assertEqual(h.sha(path),value,path)

if __name__=='__main__':unittest.main()
