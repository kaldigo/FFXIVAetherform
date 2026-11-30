"""Neutral solve input is separate from unchanged final material normal maps."""
import unittest
from unittest.mock import patch
import numpy as np
from normal_field import NormalField
from garment_pipeline import reconstruction_field
from render_garment_materials import material_frames,calibration
from compare_rebuilt_material_normals import MaterialSampler,rebuilt_frames


class Field(NormalField):
    def __init__(self,*args):
        self.strength=[1.];self.maps=[np.tile([.8,.5],(2,2,1))];self.n=np.tile([0.,0,1.],(1,3,1));self.t=np.tile([1.,0,0.],(1,3,1));self.b=np.tile([0.,1,0.],(1,3,1));self.uv=np.zeros((1,3,2));self.material=np.array([0])


class NeutralReconstructionTests(unittest.TestCase):
    def test_default_retains_authored_normals_and_original_texture_pixels(self):
        with patch('garment_pipeline.GearNormalField',Field):field=reconstruction_field({},None,None)
        np.testing.assert_allclose(field.sample(np.array([0]),np.full((1,3),1/3)),[[0,0,1.]])
        np.testing.assert_array_equal(field.maps[0],Field().maps[0]);self.assertEqual(field.settings['sourceMaterialNormalStrengths'],[1.]);self.assertEqual(field.settings['reconstructionNormalInput'],'neutral')

    def test_full_input_remains_available_for_historical_replay(self):
        with patch('garment_pipeline.GearNormalField',Field):field=reconstruction_field({},None,None,'full')
        np.testing.assert_allclose(field.sample(np.array([0]),np.full((1,3),1/3)),[[.6,0,.8]])
        self.assertEqual(field.strength,[1.])

    def test_neutral_input_does_not_change_a_separate_render_field(self):
        with patch('garment_pipeline.GearNormalField',Field):neutral=reconstruction_field({},None,None);render=Field()
        self.assertEqual(neutral.strength,[0.]);self.assertEqual(render.strength,[1.])

    def test_unknown_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unknown reconstruction normal input'):reconstruction_field({},None,None,'typo')


class CollapsedUvMaterialTests(unittest.TestCase):
    def fixture(self):
        t=np.array([[0,1,2]]);s=dict(uv=np.zeros((1,3,2)),sourceFace=np.array([0]),sourceBarycentric=np.eye(3)[None],sourceMaterial=np.array([0]));return t,s,Field()

    def test_collapsed_uv_uses_transported_tangents_and_current_geometry_normal(self):
        t,s,field=self.fixture();p=np.array([[0.,0,0],[1,0,0],[0,0,1.]])
        frames,count=material_frames(p,t,s,field,{0:[1.,1.]});self.assertEqual(count,1)
        result=MaterialSampler(s,field,frames).sample(np.array([0]),np.full((1,3),1/3));np.testing.assert_allclose(result,[[.6,-.8,0]],atol=1e-12)
        field.maps[0][:]=.5;result=MaterialSampler(s,field,frames).sample(np.array([0]),np.full((1,3),1/3));np.testing.assert_allclose(result,[[0,-1,0]],atol=1e-12)

    def test_opposite_normals_do_not_produce_a_singular_frame(self):
        t,s,field=self.fixture();p=np.array([[0.,0,0],[0,1,0],[1,0,0.]])
        frames,count=material_frames(p,t,s,field,{0:[1.,1.]})
        for frame in frames:self.assertTrue(np.isfinite(frame).all());np.testing.assert_allclose(np.linalg.norm(frame,axis=2),1.)
        np.testing.assert_allclose(np.sum(frames[0]*frames[1],axis=2),0.,atol=1e-12)

    def test_regular_uv_frames_keep_the_existing_material_frame_convention(self):
        t,s,field=self.fixture();s['uv']=np.array([[[0.,0],[1,0],[0,1.]]]);p=np.array([[0.,0,0],[1,0,0],[0,1,0.]])
        frames,count=material_frames(p,t,s,field,{0:[1.,1.]});self.assertEqual(count,0)
        expected=rebuilt_frames(p,t,s['uv'],np.array([0]),{0:[1.,1.]})
        for first,second in zip(frames,expected):np.testing.assert_allclose(first,second)

    def test_calibration_excludes_collapsed_faces_before_normalizing_derivatives(self):
        field=Field();field.material=np.array([0,0]);field.t=np.tile([1.,0,0],(2,3,1));field.b=np.tile([0.,1,0],(2,3,1));s=dict(sourcePosition=np.tile([[0.,0,0],[1,0,0],[0,1,0]],(2,1,1)),sourceUv=np.array([[[0.,0],[1,0],[0,1]],[[0.,0],[0,0],[0,0]]]))
        self.assertEqual(calibration(s,field),{0:[1.,1.]})

    def test_entirely_collapsed_uv_material_defers_to_stored_source_frames(self):
        field=Field();s=dict(sourcePosition=np.array([[[0.,0,0],[1,0,0],[0,1,0]]]),sourceUv=np.zeros((1,3,2)))
        self.assertEqual(calibration(s,field),{0:[1.,-1.]})


if __name__=='__main__':unittest.main()
