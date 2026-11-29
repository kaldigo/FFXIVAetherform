"""Plane, donor-bias and saved refined-candidate invariants."""
import json,unittest
import numpy as np
import refine_hybrid_uv_map as r

class RefinementTests(unittest.TestCase):
    def test_plane_binding_keeps_requested_x_at_surface_and_edges(self):
        v=np.array([[-1.,0,-.5],[1,0,.5],[1,1,.5],[-1,1,-.5]])
        t=np.array([[0,1,2],[0,2,3]])
        q=np.array([[0.,.3,2],[-.5,.2,-3],[1.,2,0]])
        p,f,b=r.plane_bind(q,v,t,np.array(['legs_skin','legs_skin']))
        np.testing.assert_allclose(p,[[0,.3,0],[-.5,.2,-.25],[1,1,.5]],atol=1e-12)
        np.testing.assert_allclose(p,np.einsum('ni,nij->nj',b,v[t[f]]),atol=1e-12)
        self.assertTrue((b>=0).all())

    def test_measured_donor_translation_is_removed_without_changing_uv(self):
        uv=np.array([[[.1,.1],[.9,.1],[.9,.9]],[[.1,.1],[.9,.9],[.1,.9]]])
        stock=np.concatenate((uv,np.zeros((2,3,1))),axis=2)*100
        corrected,report=r.donor_bias(uv,stock+[2,3,4],uv,stock)
        np.testing.assert_allclose(corrected,stock,atol=1e-7)
        self.assertEqual(report['unsupportedVertices'],0)

    @unittest.skipUnless((r.OUT/'mapping.npz').exists(),'Local game-derived candidate absent')
    def test_real_candidate_centre_trace_and_unchanged_uv_anchors(self):
        m=np.load(r.OUT/'mapping.npz');prior=np.load(r.PRIOR/'mapping.npz');vf=np.load(r.h.VF)
        p=m['mappedPosition'];t=m['triangles']
        np.testing.assert_array_equal(t,prior['triangles'])
        source,trace,_,_=r.centre_trace(m['afPosition'],t,p,m['mode'])
        self.assertGreater(len(trace),100)
        np.testing.assert_allclose(trace[:,0],0,atol=1e-9)
        pin=(m['donor']>=0)&(m['donor']<2);pin[m['centreConstrainedVertex']]=False
        np.testing.assert_allclose(p[pin],prior['preJoinRepairPosition'][pin],atol=1e-9,rtol=0)
        replay=np.einsum('ni,nij->nj',m['vanillaBary'],vf['position'][vf['triangles'][m['vanillaFace']]])
        np.testing.assert_allclose(p,replay,atol=1e-8,rtol=0)
        self.assertTrue(np.isfinite(p).all())
        area=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
        self.assertTrue((area>1e-9).all())
        report=json.loads((r.OUT/'report.json').read_text())
        self.assertEqual(report['remainingFlagCount'],0)

if __name__=='__main__':unittest.main()
