import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools/zone-analysis'))
from zone_contact_geometry import proper,proper_mask

class FiniteContact(unittest.TestCase):
    def joined_fixture(self):
        a=np.array([[0.,0,0],[10,0,0],[0,10,0]])+1000
        b=np.array([[1e-5,10-3e-5,-1e-5],[0,11,1],[10,20,-1]])+1000
        q=np.r_[a,b];source=q.copy();source[3]=a[2]+[0,3e-6,3e-6]
        return source,q,np.array([[0,1,2],[3,4,5]]),np.array([[0,1]])

    def test_existing_join_rounding_contact_is_recorded_without_repairing_the_mesh(self):
        source,q,t,pairs=self.joined_fixture();before=q.copy()
        self.assertTrue(proper_mask(q,t,pairs)[0])
        self.assertFalse(proper_mask(q,t,pairs,source=source)[0])
        np.testing.assert_array_equal(q,before)

    def test_native_precision_does_not_excuse_contact_without_a_source_join(self):
        source,q,t,pairs=self.joined_fixture();source[3]+=[1,1,1]
        self.assertTrue(proper_mask(q,t,pairs,source=source)[0])

    def test_existing_join_cannot_excuse_a_representable_penetration(self):
        source,q,t,pairs=self.joined_fixture();q[3]+=[.01,-.03,-.01]
        self.assertTrue(proper_mask(q,t,pairs,source=source)[0])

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
