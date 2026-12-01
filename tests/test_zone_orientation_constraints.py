import sys,unittest
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,eye
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_shell_coherence import conform
from zone_layers import enforce_layers
from zone_layer_quadratic import quadratic

class SourceOrientationConstraints(unittest.TestCase):
    def test_partial_shell_pairing_cannot_reverse_a_valid_panel(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,1,0]]);q=p.copy();q[3:]+=np.array([3.,3,0]);t=np.array([[0,1,2],[3,5,4]]);reference=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]])
        after,r=conform(p,q,np.tile(np.eye(3),(6,1,1)),np.array([[0,3]]),np.zeros(6,bool),t,reference)
        normal=np.cross(after[t[:,1]]-after[t[:,0]],after[t[:,2]]-after[t[:,0]])
        self.assertTrue(np.all(np.sum(normal*reference,axis=1)>0));self.assertEqual(r['orientationLimitedVertices'],2);np.testing.assert_array_equal(after[[1,2,4,5]],q[[1,2,4,5]])

    def test_clearance_cannot_cross_source_facing_while_retaining_previous_normal(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);q=np.array([[0.,0,0],[1,0,0],[0,.1,1]]);t=np.array([[0,1,2]]);C=coo_matrix(([-1.],([0],[7])),shape=(1,9)).tocsr();fixed=np.array([True,True,False]);report=dict(zones=[dict(model='supported-sheet')]);graph=dict(faceZone=np.array([0]));reference=np.array([[0.,0,1]])
        after,r=enforce_layers(p,t,q,q,np.tile(np.eye(3),(3,1,1)),fixed,report,graph,separation=(C,np.array([.1])),repair_vertices=np.array([2]),source_reference_normals=reference)
        self.assertGreater(after[2,1],0);self.assertFalse(r['accepted']);np.testing.assert_array_equal(after[:2],q[:2])

    def test_stationary_primal_conflict_stops_without_claiming_convergence(self):
        C=coo_matrix(([1.,-1.],([0,1],[0,0])),shape=(2,1)).tocsc();state={};_,iterations,_,_=quadratic(eye(1,format='csc'),C,np.ones(2),1e-4,2000,state)
        self.assertLess(iterations,2000);self.assertFalse(state['converged']);self.assertTrue(state['stalled']);self.assertGreater(state['retainedViolation'],.9)

if __name__=='__main__':unittest.main()
