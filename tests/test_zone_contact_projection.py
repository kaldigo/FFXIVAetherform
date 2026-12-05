import unittest
import numpy as np
from zone_adaptive_contacts import source_contact_rows
from zone_layers import enforce_layers
from zone_contact_geometry import proper_mask


class ContactProjectionTests(unittest.TestCase):
    def test_finite_witness_projection_uses_the_measured_separation_direction(self):
        p=np.array([[-10.,0,0],[10,0,10],[-10,20,0],[0,0,0],[10,0,0],[0,10,0]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[:3,2]-=6
        C,b=source_contact_rows(p,q,t,np.array([[0,1]]),np.zeros(2,bool))
        self.assertIsNotNone(C);self.assertGreater(len(b),0);nonzero=False
        for row in C.toarray():
            coefficient=row.reshape(-1,3);direction=coefficient[:3].sum(0);direction/=np.linalg.norm(direction)
            child=coefficient[:3]@direction;host=-coefficient[3:]@direction
            witness=child@q[:3]-host@q[3:]
            self.assertLess(np.linalg.norm(np.cross(witness,direction)),1e-9)
            nonzero|=np.linalg.norm(witness)>.01
        self.assertTrue(nonzero)

    def fixture(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[12,0,0],[22,0,0],[12,10,0]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,0]-=5
        return p,t,q

    def test_coplanar_overlap_produces_real_separating_plane_rows(self):
        p,t,q=self.fixture();pairs=np.array([[0,1]])
        C,b=source_contact_rows(p,q,t,pairs,np.zeros(2,bool))
        self.assertEqual(len(b),9);self.assertTrue(proper_mask(q,t,pairs)[0])
        self.assertGreater(float((b-C@q.ravel()).max()),1.)
        self.assertGreaterEqual(float((C@p.ravel()-b).min()),-1e-10)

    def test_coplanar_clearance_can_finish_without_reopening_the_same_projection(self):
        p,t,q=self.fixture();pairs=np.array([[0,1]]);skin=np.zeros(2,bool)
        report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0,1]));fixed=np.array([True]*3+[False]*3)
        C,b=source_contact_rows(p,q,t,pairs,skin)
        result,audit=enforce_layers(p,t,q,q,np.tile(np.eye(3),(6,1,1)),fixed,report,graph,separation=(C,b),repair_vertices=np.arange(3,6))
        self.assertTrue(audit['accepted']);np.testing.assert_array_equal(result[:3],q[:3]);self.assertFalse(proper_mask(result,t,pairs)[0])
        C,b=source_contact_rows(p,result,t,pairs,skin)
        self.assertLess(float((b-C@result.ravel()).max()),1e-3)
