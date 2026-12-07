"""Carried layer offsets must rotate with a corrected parent surface."""
from pathlib import Path
import sys,unittest
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'runtime/refit'),str(root/'tools/zone-analysis'),str(root/'vendor/solver-libraries')]
from local_sheet_clearance import carried_positions


class CarriedClearanceOffsets(unittest.TestCase):
    def test_rotation_preserves_positive_parent_gap_and_detail_shape(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[2,3,.01],[4,1,2]])
        a=np.radians(50);R=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
        shift=np.array([3.,8,-2]);q=p@R.T+shift
        host=np.array([[0,1,2],[0,1,2]]);b=np.array([[.5,.2,.3],[.5,.4,.1]])
        moved=carried_positions(p,q,host,b,np.array([3,4]))
        np.testing.assert_allclose(moved,q[3:],atol=1e-12)
        n=R@np.array([0.,0,1]);gap=(moved-np.einsum('ni,nij->nj',b,q[host]))@n
        np.testing.assert_allclose(gap,[.01,2],atol=1e-12)

    def test_translation_keeps_the_existing_carried_offset(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[2,3,.5]])
        q=p+[2,5,8];moved=carried_positions(p,q,np.array([[0,1,2]]),np.array([[.5,.2,.3]]),np.array([3]))
        np.testing.assert_allclose(moved,q[[3]],atol=1e-12)

if __name__=='__main__':unittest.main()
