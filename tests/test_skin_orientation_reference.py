import unittest
from unittest.mock import patch
import numpy as np
from zone_final_acceptance import source_orientation

class SkinOrientationReference(unittest.TestCase):
    def test_body_reference_uses_reconciled_render_address(self):
        from zone_binding import bind
        binding=dict(bodyFace=np.zeros(3,int),bodyBary=np.tile([1.,0,0],(3,1)))
        atlas=dict(targetNormal=np.tile([0.,0,1],(2,3,1)),nativeTargetNormal=np.array([[[0.,0,1]]*3,[[0.,1,0]]*3]))
        def mapped(mesh,analysis,atlas,binding,report):
            binding['bodyFace'][:]=1;report['skinOffsetPolicy']='off';return binding,report
        with patch('garment_surface_domains.native_skin_parts',return_value=(np.empty(0,int),[])),patch('zone_binding._bind_charts',return_value=(binding,{})),patch('garment_skin_mapping.apply',side_effect=mapped):
            result,_=bind(dict(triangles=np.array([[0,1,2]])),dict(skinFace=[0]),atlas)
        np.testing.assert_array_equal(result['targetBodyNormal'],np.tile([0.,1,0],(3,1)))

    def test_continuation_reference_advances_with_the_body(self):
        mesh,binding,report,graph=self.fixture()
        binding['targetBodyNormal']=np.tile([0.,1,0],(3,1))
        binding['bodyMorphFraction']=0.
        self.assertEqual(source_orientation(mesh,mesh['position'],binding,report,graph,np.eye(3))['opposedFaces'],[])
        binding['bodyMorphFraction']=.5
        q=mesh['position'].copy();q[2,2]=0.
        self.assertEqual(source_orientation(mesh,q,binding,report,graph,np.eye(3))['opposedFaces'],[])
        binding['bodyMorphFraction']=1.
        self.assertEqual(source_orientation(mesh,mesh['position'],binding,report,graph,np.eye(3))['opposedFaces'],[0])

    def fixture(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,2.]])
        mesh=dict(position=p,triangles=np.array([[0,1,2]]),sourceFace=np.array([0]),sourceNormal=np.array([[[0.,0,1]]*3]),sourceBarycentric=np.eye(3)[None])
        binding=dict(bodyRotation=np.tile(np.eye(3),(3,1,1)),targetBodyNormal=np.tile([0.,0,1],(3,1)),sourceUvBackedCorner=np.ones((1,3),bool),uvBackedVertex=np.ones(3,bool))
        return mesh,binding,dict(zones=[dict(id=0,model='skin')]),dict(faceZone=np.array([0]))

    def test_nonrigid_outward_surface_is_not_a_reversal(self):
        mesh,binding,report,graph=self.fixture();q=mesh['position'].copy();q[2,2]=-2.
        self.assertLess(np.cross(*(mesh['position'][1:]-mesh['position'][0]))@np.cross(*(q[1:]-q[0])),0)
        audit=source_orientation(mesh,q,binding,report,graph,np.eye(3))
        self.assertEqual(audit['opposedFaces'],[])
        q[[1,2]]=q[[2,1]]
        self.assertEqual(source_orientation(mesh,q,binding,report,graph,np.eye(3))['opposedFaces'],[0])

    def test_estimated_skin_retains_transport_reference(self):
        mesh,binding,report,graph=self.fixture();q=mesh['position'].copy();q[2,2]=-2.
        binding['sourceUvBackedCorner'][0,0]=False
        self.assertEqual(source_orientation(mesh,q,binding,report,graph,np.eye(3))['opposedFaces'],[0])

    def test_native_winding_does_not_depend_on_reconstructed_slopes(self):
        mesh,binding,report,graph=self.fixture()
        native=mesh['position'].copy();mesh['sourcePosition']=native[None]
        mesh['position']=native*np.array([1.,-1,1])
        self.assertEqual(source_orientation(mesh,native,binding,report,graph,np.eye(3))['opposedFaces'],[])
        inward=native.copy();inward[[1,2]]=inward[[2,1]]
        self.assertEqual(source_orientation(mesh,inward,binding,report,graph,np.eye(3))['opposedFaces'],[0])
