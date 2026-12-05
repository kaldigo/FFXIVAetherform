import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_shell_contacts import classifier

class LocalShellEvidence(unittest.TestCase):
    def test_verified_patch_does_not_exempt_distant_folds_or_same_side_faces(self):
        a=np.array([[0.,0,0],[2,0,0],[0,2,0]]);source=np.array([a,a[[0,2,1]],a+np.array([100,0,0]),a[[0,2,1]]+np.array([100,0,0])]);p=source.reshape(-1,3);t=np.arange(12).reshape(-1,3);mesh=dict(position=p,triangles=t,sourceFace=np.arange(4),sourcePosition=source);zones=np.array([0,1,0,1]);check=classifier(mesh,zones,np.array([[0,3]]),None)
        self.assertTrue(check(0,1));self.assertFalse(check(0,3));self.assertFalse(check(0,2))

if __name__=='__main__':unittest.main()
