"""Material-address and surface-binding invariants for the mapping experiment."""
import json,unittest
import numpy as np
from build_hybrid_uv_map import addresses,OUT,AF,VF

class MaterialLookupTests(unittest.TestCase):
    def test_both_windings_edges_and_absent_points(self):
        uv=np.array([[[0.,0.],[.4,0.],[0.,.4]],[[.6,.6],[.6,1.],[1.,.6]],[[.5,.5],[.5,.5],[.5,.5]]])
        q=np.array([[.1,.1],[.7,.7],[.2,.2],[.5,.1]])
        f,b=addresses(uv,q)
        np.testing.assert_array_equal(f,[0,1,0,-1])
        np.testing.assert_allclose(np.einsum('ni,nij->nj',b[:3],uv[f[:3]]),q[:3],atol=1e-12)
        self.assertTrue((b[:3]>=0).all())

    @unittest.skipUnless((OUT/'mapping.npz').exists(),'Local game-derived candidate not present')
    def test_candidate_keeps_topology_and_replays_every_surface_address(self):
        m=np.load(OUT/'mapping.npz');af=np.load(AF);vf=np.load(VF)
        np.testing.assert_array_equal(m['triangles'],af['triangles'])
        np.testing.assert_array_equal(m['afPosition'],af['position'])
        b=m['vanillaBary'];f=m['vanillaFace']
        self.assertTrue((f>=0).all());self.assertTrue((b>=-1e-9).all())
        np.testing.assert_allclose(b.sum(1),1,atol=1e-10)
        p=np.einsum('ni,nij->nj',b,vf['position'][vf['triangles'][f]])
        np.testing.assert_allclose(p,m['mappedPosition'],atol=1e-8,rtol=0)
        self.assertTrue(np.isfinite(p).all())
        cross=np.cross(p[m['triangles'][:,1]]-p[m['triangles'][:,0]],p[m['triangles'][:,2]]-p[m['triangles'][:,0]])
        self.assertTrue((np.linalg.norm(cross,axis=1)>1e-9).all())
        report=json.loads((OUT/'report.json').read_text())
        self.assertEqual(report['status'],'Diagnostic candidate; not accepted or installed')

if __name__=='__main__':unittest.main()
