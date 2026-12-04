import unittest
import numpy as np
from garment_skin_mapping import reconcile
from reference_surface import patches


class SkinChartConflictTests(unittest.TestCase):
    def data(self):
        p=np.array([[10.,0,0],[12,0,0],[10,2,0],[10,4,0],[12,4,0],[10,6,0]])
        t=np.array([[0,1,2],[3,4,5]])
        controls,_=patches(p[t],np.broadcast_to([0.,0,1],(2,3,3)),t)
        return dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),controls

    def test_only_proven_conflict_uses_existing_physical_address(self):
        atlas,c=self.data();face=np.array([0,1]);bary=np.array([[.5,.25,.25]]*2)
        render_face=face.copy();render_bary=bary.copy()
        source,target,records=reconcile(np.array([0,0]),face,bary,atlas,c,c,np.array([[10.5,.5,0]]),np.array([0]),np.array([[.5,.25,.25]]),[0])
        np.testing.assert_array_equal(source[0],source[1])
        np.testing.assert_array_equal(target[0],target[1])
        np.testing.assert_array_equal(face,[0,0])
        np.testing.assert_array_equal(render_face,[0,1])
        np.testing.assert_array_equal(render_bary,[[.5,.25,.25]]*2)
        self.assertTrue(records[0]['textureCornersRetained'])

    def test_unproven_or_remote_conflicts_still_fail(self):
        atlas,c=self.data()
        for conflicts,position in [([],[[10.5,.5,0]]),([0],[[100.,.5,0]])]:
            with self.assertRaisesRegex(ValueError,'no common body edge'):
                reconcile(np.array([0,0]),np.array([0,1]),np.array([[.5,.25,.25]]*2),atlas,c,c,np.array(position),np.array([0]),np.array([[.5,.25,.25]]),conflicts)
