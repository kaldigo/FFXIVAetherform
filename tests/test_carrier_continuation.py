import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit')]
from zone_solve import solve


class CarrierContinuationTests(unittest.TestCase):
    def test_sheet_wide_continuation_without_local_rim_keeps_body_driver(self):
        p=np.array([[0.,0,0],[3,0,0],[0,3,0],[0,0,1],[1,0,1],[0,1,1]])
        t=np.array([[0,1,2],[3,4,5]]);initial=p.copy();initial[:,0]*=1.4;initial[:,2]+=2.
        zones=[dict(id=0,model='body-relative',models={}),dict(id=1,model='carrier-relative',effectiveModel='articulated-shell',carrier=dict(zone=0,kind='articulated-continuation'),models={})]
        graph=dict(faceZone=np.array([0,1]),order=[0,1],roots={0:np.array([],int),1:np.array([],int)})
        q,report=solve(p,t,initial,np.tile(np.eye(3),(6,1,1)),np.zeros(6,bool),dict(zones=zones),graph)
        np.testing.assert_array_equal(q,initial)
        self.assertFalse(report['zones'][0]['mechanicalFasteningInferred'])

    def test_joint_driven_shell_needs_no_fabricated_geometric_attachment(self):
        p=np.array([[0.,0.,0.],[10.,0.,0.],[0.,8.,0.]])
        t=np.array([[0,1,2]]);target=p.copy();target[:,0]*=1.5;target+=[20.,30.,40.]
        rotation=np.tile(np.eye(3),(3,1,1));zones=[dict(id=0,model='articulated-shell',models=dict(evidence=dict(armorJointMass=1.)))]
        graph=dict(faceZone=np.array([0]),order=[0],roots={0:np.array([],int)})
        q,report=solve(p,t,target,rotation,np.zeros(3,bool),dict(zones=zones),graph)
        np.testing.assert_allclose(q.mean(0),target.mean(0),atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(q[:,None]-q[None,:],axis=2),np.linalg.norm(p[:,None]-p[None,:],axis=2),atol=1e-12)
        self.assertEqual(report['zones'][0]['method'],'joint-driven-rigid-body-field')
        self.assertFalse(report['zones'][0]['mechanicalFasteningInferred'])

    def test_partial_carrier_rim_does_not_flatten_body_field_outside_host(self):
        p=np.array([[0.,1.,0.],[1.,1.,0.],[3.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
        t=np.array([[0,1,4],[0,3,2],[0,2,1]])
        target=p.copy();target[:,0]*=2
        rotations=np.tile(np.eye(3),(len(p),1,1));fixed=np.array([True,True,False,False,False])
        zones=[dict(id=0,model='body-relative',models={}),dict(id=1,model='carrier-relative',effectiveModel='body-relative',carrier=dict(zone=0,kind='articulated-continuation'),models={})]
        graph=dict(faceZone=np.array([0,1,1]),order=[0,1],roots={0:np.array([0,1,4]),1:np.array([0,1])})
        q,report=solve(p,t,target,rotations,fixed,dict(zones=zones),graph)
        np.testing.assert_allclose(q,target,atol=1e-12)
        self.assertEqual(report['maximumProtectedErrorMm'],0)
        self.assertEqual(report['zones'][0]['method'],'body-derived-field-with-carrier-rim')


if __name__=='__main__':unittest.main()
