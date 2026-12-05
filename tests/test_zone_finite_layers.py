"""Finite geometry, rather than shading or edge crossings, drives clearance."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_skin_clearance import repair
from zone_layers import layer_rows

class FiniteLayers(unittest.TestCase):
    def test_entire_cloth_triangle_behind_skin_is_detected_without_edge_crossing(self):
        p=np.array([[0.,0,0],[20,0,0],[0,20,0],[4,4,.5],[8,4,.5],[4,8,.5]]);t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=-1
        report=dict(zones=[dict(model='skin'),dict(model='body-relative')]);graph=dict(faceZone=np.array([0,1]),roots={0:np.empty(0,int),1:np.empty(0,int)})
        binding=dict(bodyRotation=np.tile(np.eye(3),(6,1,1)),uvBackedVertex=np.zeros(6,bool))
        after,audit=repair(p,t,q,q,binding,report,graph,np.arange(2),None,np.empty((0,2),int),True,rigid_shells=False)
        self.assertEqual(audit['initialNovelSkinClothPairs'],0);np.testing.assert_array_equal(after[:3],q[:3]);self.assertGreaterEqual(after[3:,2].min(),.009)
        self.assertTrue(audit['passes'][0]['finiteOrderDeficits']>0)

if __name__=='__main__':unittest.main()
