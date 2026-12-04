import unittest
import numpy as np
from reconstruction_layers import newly_collapsed_faces


class SourceAreaPreservationTests(unittest.TestCase):
    def test_unchanged_positive_native_sliver_is_not_a_new_collapse(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1e-9,0]])
        self.assertFalse(newly_collapsed_faces(p,p.copy(),np.array([[0,1,2]])).any())

    def test_collapsing_a_tiny_native_face_still_fails(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1e-9,0]]);q=p.copy();q[2,1]*=1e-5
        self.assertTrue(newly_collapsed_faces(p,q,np.array([[0,1,2]])).all())
        q[2,1]=0.;self.assertTrue(newly_collapsed_faces(p,q,np.array([[0,1,2]])).all())

    def test_collapsing_a_regular_face_to_a_sliver_still_fails(self):
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0]]);q=p.copy();q[2,1]=1e-9
        self.assertTrue(newly_collapsed_faces(p,q,np.array([[0,1,2]])).all())
