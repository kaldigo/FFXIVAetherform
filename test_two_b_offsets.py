"""Preserved source profiles, invariant UV anchors, and full offset transport."""
import json,unittest
import numpy as np
from reference_surface import weld
from reconstruct_normal_map import integrate_height,geometric
from redo_two_b_offsets import OUT,OLD,rotate_offsets
import build_hybrid_uv_map as h

class OffsetMathTests(unittest.TestCase):
    def test_rotation_preserves_normal_distance_and_identity(self):
        offsets=np.array([[2.,3.,4.],[-4.,1.,2.],[1.,2.,3.]])
        a=np.array([[0.,0.,1.],[0.,1.,0.],[0.,0.,1.]])
        b=np.array([[1.,0.,0.],[0.,-1.,0.],[0.,0.,1.]])
        q=rotate_offsets(offsets,a,b)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),np.linalg.norm(offsets,axis=1),atol=1e-12)
        np.testing.assert_allclose(np.sum(q*b,axis=1),np.sum(offsets*a,axis=1),atol=1e-12)
        np.testing.assert_array_equal(rotate_offsets(offsets,a,a),offsets)

    def test_normal_reconstruction_keeps_an_interior_shape_pin(self):
        x,y=np.meshgrid(np.arange(5.),np.arange(5.));v=np.c_[x.ravel(),y.ravel(),np.zeros(25)];t=[]
        for j in range(4):
            for i in range(4):
                a=j*5+i;t.extend([[a,a+1,a+5],[a+1,a+6,a+5]])
        t=np.array(t);shape=v.copy();shape[12,2]=.1;directions=np.tile([0.,0.,1.],(25,1))
        p=integrate_height(v,t,geometric(shape,t),np.ones(len(t),bool),directions,1e-8,fixed_vertices=np.array([12]))
        np.testing.assert_array_equal(p[12],v[12])

@unittest.skipUnless((OUT/'comparison-audit.json').exists(),'Local V2 offset trial absent')
class OffsetTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=np.load(OUT/'reconstruction/normal-map-reference.npz');cls.m=np.load(OUT/'offset-refit.npz');cls.a=np.load(OUT/'attachments.npz');cls.report=json.loads((OUT/'report.json').read_text());cls.audit=json.loads((OUT/'comparison-audit.json').read_text())

    def test_native_controls_and_stocking_profile_curves_are_exact(self):
        g=self.g;s=np.load(OLD/'reconstruction/source-reference.npz');v,_=weld(s['sourcePosition']);np.testing.assert_array_equal(g['position'][g['fixedNativeVertex']],v)
        ids=g['fixedProfileVertex'];self.assertGreater(len(ids),len(v));np.testing.assert_array_equal(g['position'][ids],g['authoredCurveBaseline'][ids])
        self.assertEqual(self.audit['newCuffControlMovementMm']['maximum'],0.)

    def test_uv_anchors_and_panty_openings_do_not_move_after_transfer(self):
        a=self.a;p=self.m['position'];fixed=a['uvBackedVertex'];self.assertEqual(int(fixed.sum()),3111)
        np.testing.assert_array_equal(a['effectiveTargetAnchor'][fixed],a['targetAnchor'][fixed]);np.testing.assert_array_equal(p[fixed],a['unfilteredPosition'][fixed])
        self.assertGreaterEqual(self.audit['uvBackedPantyOpeningVertices'],70);self.assertEqual(self.audit['uvOpeningFinalPositionErrorMm']['maximum'],0.)
        self.assertEqual(len(a['uvConflictVertices']),8)

    def test_all_offsets_are_carried_without_projection_or_distance_loss(self):
        a=self.a;p=self.m['position'];np.testing.assert_allclose(p,a['effectiveTargetAnchor']+a['transportedOffset'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.linalg.norm(p-a['effectiveTargetAnchor'],axis=1),np.linalg.norm(a['sourceOffset'],axis=1),atol=2e-12,rtol=0)
        np.testing.assert_allclose(np.sum((p-a['effectiveTargetAnchor'])*a['targetNormal'],axis=1),np.sum(a['sourceOffset']*a['sourceNormal'],axis=1),atol=2e-12,rtol=0)

    def test_topology_cloth_uvs_weights_and_inputs_are_preserved(self):
        g,m=self.g,self.m;np.testing.assert_array_equal(m['triangles'],g['triangles']);np.testing.assert_array_equal(m['weights'],g['weights']);cloth=g['group']!='legs_skin';np.testing.assert_array_equal(m['uv'][cloth],g['uv'][cloth])
        np.testing.assert_allclose(m['weights'].sum(-1),1,atol=1e-12)
        for path,value in self.report['inputHashes'].items():self.assertEqual(h.sha(path),value,path)

if __name__=='__main__':unittest.main()
