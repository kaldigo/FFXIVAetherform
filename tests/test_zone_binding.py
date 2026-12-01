"""A geometric seam must agree without merging unrelated UV addresses."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_binding import reconcile_seams
from reference_surface import patches,evaluate

class SeamBinding(unittest.TestCase):
    def fixture(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[10,10,0]]);t=np.array([[0,1,2],[1,3,2]]);atlas=dict(bodyTriangles=t,mappedPosition=p)
        controls,_=patches(p[t],np.tile([0.,0,1],(2,3,1)),t)
        return atlas,controls

    def test_source_aliases_share_target_edge_and_keep_per_face_uv_addresses(self):
        atlas,controls=self.fixture();face=np.array([0,1]);bc=np.array([[.1,.45,.45],[.45,.1,.45]]);target=evaluate(controls,face,bc);source=np.array([[5.,5,0],[5,5,0]])
        rows=reconcile_seams(np.array([7,7]),np.ones(2,bool),source,target,face,bc,atlas,controls)
        self.assertEqual(len(rows),1);np.testing.assert_allclose(target,[[5,5,0],[5,5,0]]);np.testing.assert_allclose(bc,[[0,.5,.5],[.5,0,.5]]);np.testing.assert_array_equal(face,[0,1])

    def test_distinct_source_points_are_not_reconciled(self):
        atlas,controls=self.fixture();face=np.array([0,1]);bc=np.array([[.1,.45,.45],[.45,.1,.45]]);target=evaluate(controls,face,bc);old=target.copy()
        rows=reconcile_seams(np.array([7,7]),np.ones(2,bool),np.array([[5.,5,0],[6,5,0]]),target,face,bc,atlas,controls)
        self.assertEqual(rows,[]);np.testing.assert_array_equal(target,old)

    def test_remote_common_vertex_is_not_used_as_a_seam(self):
        atlas,controls=self.fixture();face=np.array([0,1]);bc=np.array([[.9,.05,.05],[.05,.9,.05]]);target=evaluate(controls,face,bc);old=target.copy()
        rows=reconcile_seams(np.array([7,7]),np.ones(2,bool),np.array([[5.,5,0],[5,5,0]]),target,face,bc,atlas,controls)
        self.assertEqual(rows,[]);np.testing.assert_array_equal(target,old)

if __name__=='__main__':unittest.main()
