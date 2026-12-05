"""Native shell proof must survive density differences without hiding folds."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools/zone-analysis')]
from zone_native_shells import detect,counterpart_contact

class NativeShells(unittest.TestCase):
    def mesh(self):
        front=np.array([[[0.,0,0],[2,0,0],[0,2,0]],[[2.,0,0],[2,2,0],[0,2,0]],[[2.,0,0],[4,0,0],[2,-2,0]],[[10.,0,0],[12,0,0],[10,2,0]]])
        p=np.r_[front,front[:,[0,2,1]]+[0,0,.005]]
        w=np.zeros((8,3,2));w[:,:,0]=1
        return dict(sourcePosition=p,sourceWeights=w,sourceMaterial=np.zeros(8,int)),dict(zones=[dict(model='supported-sheet',sourceFaces=list(range(8)))])

    def test_native_counterparts_and_shared_edges_are_recognized(self):
        mesh,report=self.mesh();proof=detect(mesh,report)
        self.assertEqual(proof['pairedNativeFaces'],8)
        self.assertTrue(counterpart_contact(proof,0,4));self.assertTrue(counterpart_contact(proof,0,5))
        self.assertFalse(counterpart_contact(proof,0,6));self.assertFalse(counterpart_contact(proof,0,7))
        self.assertFalse(counterpart_contact(proof,0,1))

    def test_different_rig_or_material_is_not_a_verified_shell(self):
        mesh,report=self.mesh();mesh['sourceWeights'][4,0]=[.5,.5];mesh['sourceMaterial'][5]=1
        proof=detect(mesh,report)
        self.assertEqual(proof['partner'][0],-1);self.assertEqual(proof['partner'][1],-1)

    def test_ambiguous_duplicate_is_not_paired(self):
        mesh,report=self.mesh();mesh={k:np.concatenate([v,v[4:5]]) for k,v in mesh.items()};report['zones'][0]['sourceFaces'].append(8)
        proof=detect(mesh,report);self.assertEqual(proof['partner'][0],-1)

    def test_native_sheet_identity_handles_a_sharp_fold_without_hiding_same_side_contacts(self):
        mesh,_=self.mesh();front=np.array([[[0.,0,0],[2,0,0],[0,2,0]],[[0.,0,0],[0,2,0],[0,0,2]]]);mesh={k:v[:4] for k,v in mesh.items()};mesh['sourcePosition']=np.r_[front,front[:,[0,2,1]]+[0,0,.005]]
        report=dict(zones=[dict(model='supported-sheet',sheet=0,sourceFaces=[0,1]),dict(model='supported-sheet',sheet=1,sourceFaces=[2,3])])
        proof=detect(mesh,report);self.assertTrue(counterpart_contact(proof,0,3));self.assertFalse(counterpart_contact(proof,0,1))

if __name__=='__main__':unittest.main()
