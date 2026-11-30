import unittest
import numpy as np
from garment_surface_reference import fit,references
from reference_surface import unit


def fixture():
    p=np.array([[x*2.,y*2.,0.] for y in range(9) for x in range(9)]);t=[]
    for y in range(8):
        for x in range(8):
            i=y*9+x;t.extend([[i,i+1,i+9],[i+1,i+10,i+9]])
    t=np.array(t);a=dict(skinFace=list(range(len(t))),curves=[])
    return p,t,a


def reference(p,t):
    return dict(bodyNormal=np.tile([0.,0,1.],(len(p),1)),faceGoalNormal=unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])),validFace=np.ones(len(t),bool),referencePosition=p)


class SurfaceReferenceTests(unittest.TestCase):
    def test_removes_ripple_without_flattening_reference_bulge(self):
        p,t,a=fixture();p[:,2]=.6*np.exp(-((p[:,0]-8)**2+(p[:,1]-8)**2)/25)
        q=p.copy();q[:,2]+=.15*np.sin(q[:,0]*1.6)*np.sin(q[:,1]*1.6)
        result,data,report=fit(p,q,t,a,reference(p,t))
        self.assertLess(report['normalReferenceErrorAfter']['rmsDegrees'],report['normalReferenceErrorBefore']['rmsDegrees'])
        self.assertLess(np.sqrt(np.mean((result[:,2]-p[:,2])**2)),np.sqrt(np.mean((q[:,2]-p[:,2])**2)))
        self.assertGreater(result[40,2],.45)
        np.testing.assert_array_equal(result[data['protectedVertex']],q[data['protectedVertex']])

    def test_exact_reference_is_noop(self):
        p,t,a=fixture();result,_,_=fit(p,p,t,a,reference(p,t))
        np.testing.assert_allclose(result,p,atol=1e-12)

    def test_limits_are_part_of_the_solve(self):
        p,t,a=fixture();q=p.copy();q[40,2]=2
        result,data,report=fit(p,q,t,a,reference(p,t),maximum_movement=.1)
        self.assertLessEqual(report['maximumMovementMm'],.100000001)
        self.assertEqual(report['optimizer']['method'],'bounded-normal-height')
        self.assertEqual(report['acceptedFraction'],1.)

    def test_movement_limit_can_be_removed_without_releasing_joins(self):
        p,t,a=fixture();q=p.copy();q[40,2]=3
        result,data,report=fit(p,q,t,a,reference(p,t),maximum_movement=None)
        self.assertIsNone(report['movementCapMm'])
        self.assertEqual(report['optimizer']['method'],'unconstrained')
        self.assertGreater(report['maximumMovementMm'],2.)
        np.testing.assert_array_equal(result[data['protectedVertex']],q[data['protectedVertex']])

    def test_clothing_and_join_vertices_do_not_move(self):
        p,t,a=fixture();a['skinFace']=list(range(len(t)//2));q=p.copy();q[:,2]=.1*np.sin(q[:,0])
        result,_,_=fit(p,q,t,a,reference(p,t))
        cloth=np.unique(t[len(t)//2:]);np.testing.assert_array_equal(result[cloth],q[cloth])

    def test_source_slopes_use_inverse_transpose_stretch(self):
        p,t,a=fixture();target=p.copy();target[:,:2]*=2
        face=np.zeros(len(p),int);bary=np.zeros((len(p),3))
        for i in range(len(p)):
            f=np.flatnonzero((t==i).any(1))[0];face[i]=f;bary[i,np.flatnonzero(t[f]==i)[0]]=1
        ng=unit(np.array([-.2,0,1.]));gear=p.copy();gear[:,2]=.3+.2*gear[:,0]
        s=dict(position=gear,triangles=t,sourceFace=np.arange(len(t)),sourceBarycentric=np.tile(np.eye(3),(len(t),1,1)),sourceNormal=np.tile(ng,(len(t),3,1)))
        binding=dict(sourceFace=face,sourceBary=bary,bodyFace=face,bodyBary=bary,sourceAnchor=p,bodyRotation=np.tile(np.eye(3),(len(p),1,1)))
        atlas=dict(sourcePosition=p,sourceTriangles=t,mappedPosition=p,bodyTriangles=t,targetPosition=target,targetNormal=np.tile([0.,0,1.],(len(t),3,1)))
        r,report=references(s,binding,atlas,a)
        np.testing.assert_allclose(np.linalg.norm(r['targetRelativeSlope'],axis=1),.1,atol=1e-10)
        np.testing.assert_allclose(r['goalNormal'],np.tile(unit(np.array([-.1,0,1.])),(len(p),1)),atol=1e-10)
        np.testing.assert_allclose(r['sourceBodyHeightMm'],gear[:,2],atol=1e-10)
        self.assertEqual(report['unreliableSkinFaces'],0)

    def test_correction_tapers_at_unsupported_guide_boundary(self):
        p,t,a=fixture();ref=reference(p,t);ref['validFace']=p[t].mean(1)[:,0]>8
        ref['referencePosition']=p+[0,0,1.]
        raw,_,_=fit(p,p,t,a,ref,maximum_movement=None,transition_radius=0)
        tapered,data,_=fit(p,p,t,a,ref,maximum_movement=None,transition_radius=6)
        first=(p[:,0]==10)&(p[:,1]>2)&(p[:,1]<14)
        self.assertLess(np.linalg.norm(tapered[first]-p[first]),np.linalg.norm(raw[first]-p[first]))
        np.testing.assert_array_equal(tapered[data['protectedVertex']],p[data['protectedVertex']])


if __name__=='__main__':unittest.main()
