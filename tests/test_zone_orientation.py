"""A clearance repair may restore an existing fold, but not invent a new one."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools/zone-analysis'),str(ROOT/'runtime/refit')]
from zone_orientation import audit

class OrientationProof(unittest.TestCase):
    def test_body_reference_accepts_source_verified_unfolding(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);t=np.array([[0,1,2]]);bad=np.array([[0.,0,0],[0,.4,0],[1,0,0]])
        mesh=dict(position=p,triangles=t);binding=dict(bodyRotation=np.tile(np.eye(3),(3,1,1)));report=dict(zones=[dict(model='body-relative')]);graph=dict(faceZone=np.array([0]))
        restored=audit(mesh,bad,p,binding,report,graph);self.assertEqual(restored['verifiedRestorations'],1);self.assertEqual(restored['unverifiedChanges'],0)
        reversed_=audit(mesh,p,bad,binding,report,graph);self.assertEqual(reversed_['unverifiedChanges'],1)

    def test_carrier_reference_handles_rotation_and_rejects_an_inverted_parent(self):
        p=np.array([[0.,0,0],[10,0,0],[0,10,0],[1,1,1],[2,1,1],[1,2,1]]);t=np.array([[0,1,2],[3,4,5]])
        R=np.array([[1.,0,0],[0,0,-1],[0,1,0]]);after=p@R.T;before=after.copy();bad=p[3:].copy();bad[1]=bad[0]+.4*(p[5]-p[3]);bad[2]=p[4];before[3:]=bad@R.T
        mesh=dict(position=p,triangles=t);binding=dict(bodyRotation=np.tile(R,(6,1,1)));report=dict(zones=[dict(model='body-relative'),dict(model='carrier-relative',carrier=dict(zone=0))]);graph=dict(faceZone=np.array([0,1]))
        proof=audit(mesh,before,after,binding,report,graph);self.assertEqual(proof['verifiedRestorations'],1);self.assertIn('carrier',proof['faces'][0]['reference'])
        before[[1,2]]=before[[2,1]];proof=audit(mesh,before,after,binding,report,graph);self.assertGreater(proof['unverifiedChanges'],0)

    def test_supported_sheet_without_source_frame_does_not_get_an_exception(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);before=p[[0,2,1]]
        proof=audit(dict(position=p,triangles=np.array([[0,1,2]])),before,p,dict(bodyRotation=np.tile(np.eye(3),(3,1,1))),dict(zones=[dict(model='supported-sheet')]),dict(faceZone=np.array([0])))
        self.assertEqual(proof['unverifiedChanges'],1)

if __name__=='__main__':unittest.main()
