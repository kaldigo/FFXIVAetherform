import unittest
import numpy as np
from adaptive_work_density import edge_limits


class AdaptiveDensityTests(unittest.TestCase):
    def test_flat_interior_coarse_curves_and_joins_dense(self):
        tri=np.repeat(np.array([[[0.,0,0],[20.,0,0],[0,20.,0]]]),4,axis=0);normal=np.tile([0.,0,1.],(4,3,1));normal[1,1]=[np.sin(.7),0,np.cos(.7)]
        skin=np.array([False,False,True,False]);feature=np.array([False,False,False,True]);limit,_=edge_limits(tri,normal,12.,2,skin,feature)
        self.assertEqual(limit[0],40.);self.assertLess(limit[1],12.);self.assertLessEqual(limit[2],12.);self.assertLessEqual(limit[3],12.)

    def test_rotation_invariance(self):
        tri=np.array([[[0.,0,0],[20.,0,0],[0,20.,0]]]);normal=np.array([[[0.,0,1],[.3,0,np.sqrt(.91)],[0,0,1]]]);z=np.zeros(1,bool);a,_=edge_limits(tri,normal,12.,2,z,z);b,_=edge_limits(tri[:,:,[2,0,1]],normal[:,:,[2,0,1]],12.,2,z,z);np.testing.assert_allclose(a,b)


if __name__=='__main__':unittest.main()
