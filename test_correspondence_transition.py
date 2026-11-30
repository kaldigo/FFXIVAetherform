import unittest
import numpy as np
from garment_correspondence_transition import transition
from reference_surface import unit
from garment_donor_evidence import apply_to_binding

def fixture():
    v=np.array([[x,y,0.] for y in range(7) for x in range(7)]);t=[]
    for y in range(6):
        for x in range(6):
            i=y*7+x;t.extend([[i,i+1,i+7],[i+1,i+8,i+7]])
    t=np.array(t);R=np.array([[0.,-1,0],[1,0,0],[0,0,1.]])
    target=v@R.T+[5.,6,7];p=v+[0,0,.2];uv=v[t,:2]/6
    normal=np.tile(np.array([0.,0,1.]),(len(t),3,1))
    atlas=dict(mappedPosition=v,bodyTriangles=t,targetPosition=target,targetNormal=normal,sourcePosition=v,sourceTriangles=t,bodyRegion=np.full(len(t),'surface'),sourceRegion=np.full(len(t),'surface'),targetUv=uv)
    face=np.zeros(len(v),int);bary=np.zeros((len(v),3))
    for i in range(len(v)):
        f,k=np.argwhere(t==i)[0];face[i]=f;bary[i,k]=1
    trusted=(np.arange(len(v))%7==0)|(np.arange(len(v))%7==6)|(np.arange(len(v))<7)|(np.arange(len(v))>=42)
    b=dict(sourceAnchor=v.copy(),targetAnchor=target.copy(),effectiveTargetAnchor=target.copy(),bodyRotation=np.tile(R,(len(v),1,1)),bodyFace=face.copy(),bodyBary=bary.copy(),sourceFace=face.copy(),sourceBary=bary.copy(),uvBackedVertex=trusted,uv=uv.copy())
    mesh=dict(position=p,triangles=t);analysis=dict(skinFace=list(range(len(t))))
    mapping=dict(lockedNativeCornerVertex=np.ones(len(v),bool),donorGuidedVertex=np.zeros(len(v),bool))
    lookup=dict(cornerVertex=t.ravel(),sourceFace=np.where(trusted[t.ravel()],np.repeat(np.arange(len(t)),3),-1),bodyFace=np.repeat(np.arange(len(t)),3),bodyBary=np.tile(np.eye(3),(len(t),1)))
    return mesh,b,atlas,analysis,mapping,lookup,R

class CorrespondenceTransitionTests(unittest.TestCase):
    def test_direct_donor_handoff_retains_coherent_rigid_transfer(self):
        mesh,b,atlas,a,m,lookup,R=fixture();known=np.zeros(len(mesh['position']),bool);known[24]=True
        evidence=dict(known=known,sourcePoint=atlas['sourcePosition'],sourceFace=b['sourceFace'],sourceBary=b['sourceBary'],bodyFace=b['bodyFace'],bodyBary=b['bodyBary'])
        new,data,report=apply_to_binding(mesh,b,atlas,a,evidence)
        self.assertTrue(new['donorSourceGuidedVertex'][24]);self.assertTrue(new['uvBackedVertex'][24])
        np.testing.assert_array_equal(new['sourceAnchor'][24],evidence['sourcePoint'][24])
        q=new['effectiveTargetAnchor']+np.einsum('nij,nj->ni',new['bodyRotation'],mesh['position']-new['sourceAnchor'])
        np.testing.assert_allclose(q,mesh['position']@R.T+[5,6,7],atol=1e-8)
        self.assertEqual(report['trustedInitialMaximumChangeMm'],0.)

    def test_coherent_rigid_transfer_and_native_pins(self):
        mesh,b,atlas,a,m,lookup,R=fixture();new,data,report=transition(mesh,b,atlas,a,m,lookup)
        p=mesh['position'];q=new['effectiveTargetAnchor']+np.einsum('nij,nj->ni',new['bodyRotation'],p-new['sourceAnchor'])
        np.testing.assert_allclose(q,p@R.T+[5,6,7],atol=1e-8)
        self.assertGreater(report['guidedSkinVertices'],0)
        fixed=b['uvBackedVertex']
        for key in ['sourceAnchor','targetAnchor','effectiveTargetAnchor','bodyRotation','sourceFace','sourceBary','bodyFace','bodyBary']:np.testing.assert_array_equal(new[key][fixed],b[key][fixed])

    def test_offsets_and_source_trace_are_consistent(self):
        mesh,b,atlas,a,m,lookup,R=fixture();new,data,_=transition(mesh,b,atlas,a,m,lookup);p=mesh['position'];offset=p-new['sourceAnchor'];carried=np.einsum('nij,nj->ni',new['bodyRotation'],offset)
        np.testing.assert_allclose(np.linalg.norm(offset,axis=1),np.linalg.norm(carried,axis=1),atol=1e-10)
        np.testing.assert_allclose(np.linalg.det(new['bodyRotation']),1.,atol=1e-8)
        foot=np.einsum('ni,nij->nj',new['sourceBary'],atlas['sourcePosition'][atlas['sourceTriangles'][new['sourceFace']]])
        np.testing.assert_allclose(foot+new['sourceAnchorResidual'],new['sourceAnchor'],atol=1e-8)
        np.testing.assert_array_equal(new['uv'][b['uvBackedVertex'][mesh['triangles']]],b['uv'][b['uvBackedVertex'][mesh['triangles']]])

if __name__=='__main__':unittest.main()
