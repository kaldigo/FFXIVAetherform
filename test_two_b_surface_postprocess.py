"""Preservation and geometry checks for the separate post-process trial."""
import json,unittest
import numpy as np
from scipy.sparse.linalg import spsolve
from postprocess_two_b_surface import OUT,SOURCE,curvature_system
from mesh_crossings import crossing_pairs
from reference_surface import areas
import build_hybrid_uv_map as h

class SurfacePostprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before=np.load(SOURCE/'refit.npz');cls.after=np.load(OUT/'refit.npz');cls.d=np.load(OUT/'postprocess.npz');cls.a=np.load(SOURCE/'attachments.npz');cls.s=np.load(SOURCE/'reconstruction/normal-map-reference.npz');cls.r=json.loads((OUT/'report.json').read_text())

    def test_protections_are_exact(self):
        d=self.d;p=self.before['position'];q=self.after['position']
        np.testing.assert_array_equal(q[d['protectedVertex']],p[d['protectedVertex']])
        for ids in [self.a['uvBackedVertex'],self.a['edgeVertex'],self.s['fixedProfileVertex']]:np.testing.assert_array_equal(q[ids],p[ids])

    def test_topology_uv_weights_and_replay_are_preserved(self):
        for key in self.before.files:
            if key!='position':np.testing.assert_array_equal(self.after[key],self.before[key])
        np.testing.assert_allclose(self.after['position'],self.before['position']+self.d['displacement'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.linalg.norm(self.d['displacement'],axis=1),self.d['movementMm'],atol=1e-12)

    def test_residual_improves_with_bounded_displacement(self):
        r=self.r;self.assertLess(r['excessCurvatureEnergyAfter'],.75*r['excessCurvatureEnergyBefore']);self.assertLessEqual(self.d['movementMm'].max(),2.)

    def test_identity_and_rigid_motion_have_no_correction(self):
        p=self.s['position'];t=self.s['triangles'];angle=.3;R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        for rotation in [np.eye(3),R]:
            q=p@rotation.T+np.array([3.,-2.,7.]);*_,Q,rhs=curvature_system(p,t,q,np.broadcast_to(rotation,(len(p),3,3)))
            correction=spsolve(Q.tocsc(),rhs);self.assertLess(np.linalg.norm(correction,axis=1).max(),1e-8)

    def test_no_collapses_reversals_or_crossings(self):
        t=self.after['triangles'];p=self.before['position'][t];q=self.after['position'][t]
        self.assertGreater(areas(q).min(),1e-9)
        self.assertTrue((np.sum(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])*np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)>0).all())
        self.assertEqual(len(crossing_pairs(q,q,self_faces=t)),0)

    def test_original_trials_and_body_resources_unchanged(self):
        for path,value in self.r['inputHashes'].items():self.assertEqual(h.sha(path),value,path)

if __name__=='__main__':unittest.main()
