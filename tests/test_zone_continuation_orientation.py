import unittest
from unittest.mock import patch
import numpy as np
import zone_continuation as continuation
import zone_stage_geometry as stage_geometry

class ContinuationOrientation(unittest.TestCase):
    def run_case(self,fixed):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        mesh=dict(position=p,triangles=np.array([[0,1,2]]),sourceFace=np.array([0]))
        target=p.copy();target[2,1]=-1.
        binding=dict(bodyRotation=np.tile(np.eye(3),(3,1,1)),uvBackedVertex=fixed)
        zones=dict(zones=[dict(id=0,model='body-relative',models={})])
        graph=dict(faceZone=np.array([0]),order=[0],roots={0:np.array([],int)})
        seen=[]
        def clearance(mesh,q,seed,*a,**k):
            np.testing.assert_array_equal(q[fixed],seed[fixed])
            seen.append(float(np.cross(q[1]-q[0],q[2]-q[0])[2]))
            return q,dict(adopted=True,remainingNovelSkinClothPairs=0,remainingClothingPairs=0)
        with patch.object(stage_geometry,'conform',side_effect=lambda p,q,*a,**k:(q,{})),patch.object(continuation,'clearance',side_effect=clearance):
            result,audit,history=continuation.advance(mesh,target,binding,zones,graph,None,(np.empty((0,2),int),[],None),{})
        return result,history,seen

    def test_interior_cloth_is_untangled_before_clearance(self):
        result,history,seen=self.run_case(np.zeros(3,bool))
        self.assertTrue(history['accepted'])
        self.assertTrue(all(x>0 for x in seen))
        self.assertTrue(any(x['orientationRepair']['initialInvalidFaces']>0 for x in history['steps']))

    def test_fixed_triangle_is_still_rejected(self):
        result,history,seen=self.run_case(np.ones(3,bool))
        self.assertIsNone(result)
        self.assertFalse(history['accepted'])
        self.assertLess(history['reachedFraction'],1.)
