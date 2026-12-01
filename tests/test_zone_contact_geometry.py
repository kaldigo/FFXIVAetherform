import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools/zone-analysis'))
from zone_contact_geometry import proper

class FiniteContact(unittest.TestCase):
    def test_point_contact_and_shared_boundary_are_not_penetrations(self):
        a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        self.assertFalse(proper(a,np.array([[0.,0,0],[-1,0,1],[0,-1,1]])))
        self.assertFalse(proper(a,np.array([[0.,0,0],[2,0,0],[1,-1,1]])))

    def test_an_edge_passing_through_a_face_is_a_penetration(self):
        a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        self.assertTrue(proper(a,np.array([[.5,.5,-1],[.5,.5,1],[1,.5,1]])))
        self.assertTrue(proper(a,np.array([[.2,.2,0],[.8,.2,0],[.5,.2,1]])))

    def test_coplanar_area_overlap_is_distinct_from_boundary_touch(self):
        a=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        self.assertTrue(proper(a,np.array([[.1,.1,0],[1,.1,0],[.1,1,0]])))
        self.assertFalse(proper(a,np.array([[0.,0,0],[2,0,0],[1,-1,0]])))

    def test_contact_classification_is_stable_at_body_world_coordinates(self):
        offset=np.array([300.,1250,40]);a=np.array([[0.,0,0],[2,0,0],[0,2,0]])+offset
        self.assertFalse(proper(a,np.array([[0.,0,0],[2,0,0],[1,-1,0]])+offset))
        self.assertTrue(proper(a,np.array([[.1,.1,0],[1,.1,0],[.1,1,0]])+offset))

if __name__=='__main__':unittest.main()
