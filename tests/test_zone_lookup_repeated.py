import unittest
import numpy as np
from zone_binding import lookup


class RepeatedLookupTests(unittest.TestCase):
    def test_repeated_corners_retain_addresses_missing_and_overlap_rejections(self):
        uv=np.array([[[0.,0],[1,0],[0,1]],[[2.,0],[3,0],[2,1]],[[2.,0],[3,0],[2,1]]])
        surface=np.pad(uv,((0,0),(0,0),(0,1)))
        surface[2,:,2]=4.
        query=np.tile(np.array([[.1,.1],[2.1,.1],[5,5],[0,0]]),(30,1))
        expected=[lookup(uv,p[None],surface) for p in query]
        face,bary,ambiguous=lookup(uv,query,surface)
        np.testing.assert_array_equal(face,np.array([row[0][0] for row in expected]))
        np.testing.assert_array_equal(bary,np.array([row[1][0] for row in expected]))
        self.assertEqual(ambiguous,[i for i,row in enumerate(expected) if row[2]])
