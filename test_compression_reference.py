import unittest
import numpy as np
from garment_compression_reference import remove_shared_bend
from garment_surface_reference import references
from clean_reference import normals
from garment_geometry import body_rotations
from reference_surface import unit
from test_surface_reference import fixture


def scene(body,gear,target,t,a):
    face=np.zeros(len(body),int);bary=np.zeros((len(body),3))
    for i in range(len(body)):
        f=np.flatnonzero((t==i).any(1))[0];face[i]=f;bary[i,np.flatnonzero(t[f]==i)[0]]=1
    s=dict(position=gear,triangles=t,sourceFace=np.arange(len(t)),sourceBarycentric=np.tile(np.eye(3),(len(t),1,1)),sourceNormal=normals(gear,t)[t])
    binding=dict(sourceFace=face,sourceBary=bary,bodyFace=face,bodyBary=bary,sourceAnchor=body,bodyRotation=body_rotations(body,target,t))
    atlas=dict(sourcePosition=body,sourceTriangles=t,mappedPosition=body,bodyTriangles=t,targetPosition=target,targetNormal=normals(target,t)[t])
    return s,binding,atlas


class CompressionReferenceTests(unittest.TestCase):
    def test_absent_body_detail_does_not_become_inverse_fold(self):
        body=np.array([[1.,0,0],[1,0,0],[1,0,0],[1,0,0]])
        gear=np.array([[0.,0,0],[.4,0,0],[1.,0,0],[1.5,.2,0]])
        residual,amount=remove_shared_bend(gear,body)
        np.testing.assert_allclose(residual,[[0,0,0],[0,0,0],[0,0,0],[.5,.2,0]])
        self.assertTrue(np.all((amount>=0)&(amount<=1)))

    def test_opposite_real_gear_detail_is_not_removed(self):
        gear=np.array([[-.5,.2,0]]);body=np.array([[1.,0,0]])
        residual,_=remove_shared_bend(gear,body);np.testing.assert_array_equal(residual,gear)

    def test_body_bend_alone_does_not_transfer_as_compression(self):
        p,t,a=fixture();body=p.copy();body[:,2]=1.2*np.exp(-((p[:,0]-8)**2)/5)
        s,b,atlas=scene(body,body,p,t,a);r,meta=references(s,b,atlas,a)
        np.testing.assert_allclose(r['compressionNormalDetail'],0,atol=1e-6)
        np.testing.assert_allclose(r['compressionHeightMm'],0,atol=1e-6)
        np.testing.assert_allclose(r['goalNormal'],np.tile([0.,0,1.],(len(p),1)),atol=1e-6)

    def test_body_fold_compensation_is_suppressed_when_gear_is_flat(self):
        p,t,a=fixture();body=p.copy();body[:,2]=1.2*np.exp(-((p[:,0]-8)**2+(p[:,1]-8)**2)/5)
        s,b,atlas=scene(body,p,p,t,a);r,_=references(s,b,atlas,a)
        self.assertLess(np.max(abs(r['compressionHeightMm'])),np.max(abs(r['sourceBodyHeightMm']))*.5)
        self.assertLess(np.max(np.linalg.norm(r['targetCompressionGradient'],axis=1)),.1)

    def test_real_source_bulge_retains_its_height(self):
        p,t,a=fixture();gear=p.copy();gear[:,2]=.6*np.exp(-((p[:,0]-8)**2+(p[:,1]-8)**2)/36)
        s,b,atlas=scene(p,gear,p,t,a);r,_=references(s,b,atlas,a)
        self.assertGreater(r['compressionHeightMm'][40],.48)
        self.assertGreater(np.linalg.norm(r['targetCompressionGradient'],axis=1).max(),.02)

    def test_uv_offsets_do_not_change_physical_compression_measurements(self):
        p,t,a=fixture();gear=p.copy();gear[:,2]=.3+.1*np.exp(-((p[:,0]-8)**2)/16)
        s,b,atlas=scene(p,gear,p,t,a);r,_=references(s,b,atlas,a,target_position=gear)
        shifted={k:v.copy() for k,v in b.items()};order=np.roll(np.arange(len(p)),3)
        for key in ['sourceFace','sourceBary','sourceAnchor','bodyFace','bodyBary']:shifted[key]=shifted[key][order]
        r2,_=references(s,shifted,atlas,a,target_position=gear)
        for key in ['compressionHeightMm','compressionSourceFoot','targetBodyPosition','goalNormal']:
            np.testing.assert_allclose(r[key],r2[key],atol=1e-8)


if __name__=='__main__':unittest.main()
