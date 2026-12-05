import unittest
import numpy as np
from reconstruction_layers import witnesses


class SourceLayerSamplingTests(unittest.TestCase):
    def test_opposing_cloth_faces_do_not_require_a_shared_vertex_normal(self):
        skin=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        p=np.r_[skin,skin+[0,0,.5]]
        t=np.array([[0,1,2],[3,4,5],[3,5,4]])
        result=witnesses(p,t,np.array([True,False,False]),1.)
        self.assertGreater(len(result['sourceGapMm']),0)
        np.testing.assert_allclose(result['sourceGapMm'],.5)
        np.testing.assert_allclose(result['normal'],np.tile([0.,0,1],(len(result['normal']),1)))
