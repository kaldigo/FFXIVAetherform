import unittest
import numpy as np
from reference_surface import patches,evaluate


class SurfacePatchTests(unittest.TestCase):
    def fixture(self):
        v=np.array([[0.,0,0],[2,0,0],[0,2,0],[0,0,2],[0,-2,0]])
        t=np.array([[0,1,2],[1,0,3]])
        n=np.array([[[1.,0,1],[0,0,1],[0,0,1]],[[0,1,0],[0,1,0],[0,1,0]]]);n/=np.linalg.norm(n,axis=2)[:,:,None]
        return v,t,n

    def test_shared_edge_has_one_curve_with_reversed_corner_order(self):
        v,t,n=self.fixture();c,fixed=patches(v[t],n,t)
        np.testing.assert_allclose(c[2,1,0][0],[.5,0,-1/6],atol=1e-15)
        np.testing.assert_array_equal(c[2,1,0][0],c[1,2,0][1]);self.assertEqual(fixed,4)
        u=np.linspace(0,1,21);left=evaluate(c,np.zeros(21,int),np.c_[1-u,u,np.zeros(21)]);right=evaluate(c,np.ones(21,int),np.c_[u,1-u,np.zeros(21)])
        np.testing.assert_allclose(left,right,atol=1e-15)

    def test_flat_face_and_nonmanifold_edges_stay_straight(self):
        v,t,n=self.fixture();c,fixed=patches(v[t],n,t,np.array([True,False]))
        np.testing.assert_allclose(c[2,1,0][0],[2/3,0,0]);self.assertEqual(fixed,5)
        t=np.vstack((t,[0,1,4]));n=np.concatenate((n,n[:1]));c,fixed=patches(v[t],n,t)
        np.testing.assert_allclose(c[2,1,0][[0,2]],[[2/3,0,0]]*2);self.assertEqual(fixed,7)

    def test_single_precision_controls_retain_their_dtype(self):
        v,t,n=self.fixture();c,_=patches(v[t].astype(np.float32),n.astype(np.float32),t)
        self.assertTrue(all(a.dtype==np.float32 for a in c.values()))
