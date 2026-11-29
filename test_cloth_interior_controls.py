"""Analysis releases cloth samples while preserving construction evidence."""
import unittest
import numpy as np
from garment_analysis import analyze
from test_garment_features import fixture


class ClothControlTests(unittest.TestCase):
    def cloth(self):
        s,c=fixture();s['sourceMaterial'][:]=3;return s,c

    def test_cloth_interior_is_free_and_open_outline_remains_hard(self):
        s,c=self.cloth();a=analyze(s,c,role_overrides={'3':'cloth'});p=c['position'];center=int(np.argmin(np.linalg.norm(p-[2,2,0],axis=1)))
        self.assertIn(center,a['reconstructionReleasedNativeVertices']);outline=np.flatnonzero((p[:,:2].min(1)==0)|(p[:,:2].max(1)==4))
        self.assertTrue(set(outline)<=set(a['reconstructionHardVertices']));self.assertNotIn(center,a['reconstructionProtectedVertices'])

    def test_explicit_attachment_and_support_interface_remain_hard(self):
        s,c=self.cloth();center=int(np.argmin(np.linalg.norm(c['position']-[2,2,0],axis=1)))
        # Fixture is already native-resolution, so these vertex address spaces match.
        for kwargs in [dict(native_attachment_vertices=[center]),dict(extra_protected_vertices=[center])]:
            a=analyze(s,c,role_overrides={'3':'cloth'},**kwargs);self.assertIn(center,a['reconstructionHardVertices']);self.assertNotIn(center,a['reconstructionReleasedNativeVertices'])

    def test_rigid_skin_and_unknown_interiors_are_never_released(self):
        s,c=self.cloth()
        for role in ['rigid','skin','unknown']:
            a=analyze(s,c,role_overrides={'3':role});self.assertEqual(a['reconstructionReleasedNativeVertices'],[])

    def test_uv_chart_boundary_does_not_pin_a_cloth_interior(self):
        s,c=self.cloth();s['sourceUv']=s['sourcePosition'][...,:2].copy();side=s['sourcePosition'].mean(1)[:,0]>2;s['sourceUv'][side,:,0]+=10
        a=analyze(s,c,role_overrides={'3':'cloth'});center=int(np.argmin(np.linalg.norm(c['position']-[2,2,0],axis=1)));self.assertTrue(a['uvSeamNativeEdges']);self.assertIn(center,a['reconstructionReleasedNativeVertices'])

    def test_polygon_angle_alone_does_not_pin_a_cloth_interior(self):
        s,c=self.cloth();c['position'][:,2]=abs(c['position'][:,0]-2);s['sourcePosition']=c['position'][c['triangles']];center=int(np.argmin(np.linalg.norm(c['position']-[2,2,0],axis=1)));a=analyze(s,c,role_overrides={'3':'cloth'});self.assertTrue(a['sharpNativeEdges']);self.assertIn(center,a['reconstructionReleasedNativeVertices'])

    def test_rigid_construction_is_preserved_even_with_a_cloth_shader(self):
        s,c=self.cloth();center=int(np.argmin(np.linalg.norm(c['position']-[2,2,0],axis=1)));faces=np.flatnonzero((c['triangles']==center).any(1))
        a=analyze(s,c,role_overrides={'3':'cloth'},native_rigid_faces=faces)
        self.assertIn(center,a['reconstructionHardVertices']);self.assertNotIn(center,a['reconstructionReleasedNativeVertices'])
        self.assertTrue(any(curve['kind']=='construction_boundary' for curve in a['curves']))

    def test_fixed_join_gap_compatibility_does_not_relax_movable_or_overlapping_constraints(self):
        from reconstruction_layers import fixed_join_clearance
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,.5],[1,0,.5],[0,1,.5]]);t=np.array([[0,1,2],[3,4,5]]);w=dict(skinFace=np.array([0]),clothFace=np.array([1]),skinBary=np.array([[1.,0,0]]),clothBary=np.array([[1.,0,0]]),normal=np.array([[0.,0,1.]]),sourceGapMm=np.array([1.]))
        q,r=fixed_join_clearance(w,p,t,np.ones(6,bool));self.assertEqual(q['sourceGapMm'][0],.5);self.assertEqual(q['authoredSourceGapMm'][0],1.)
        fixed=np.ones(6,bool);fixed[3]=False;q,r=fixed_join_clearance(w,p,t,fixed);self.assertEqual(q['sourceGapMm'][0],1.)
        p[3:,2]=-.5;q,r=fixed_join_clearance(w,p,t,np.ones(6,bool));self.assertEqual(q['sourceGapMm'][0],1.)

    def test_curved_rest_clearance_stays_positive_and_does_not_accept_scaffold_overlap(self):
        from reconstruction_layers import scaffold_clearance
        p=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0,0,.5],[1,0,.5],[0,1,.5]]);t=np.array([[0,1,2],[3,4,5]]);w=dict(skinFace=np.array([0]),clothFace=np.array([1]),skinBary=np.array([[1.,0,0]]),clothBary=np.array([[1.,0,0]]),normal=np.array([[0.,0,1.]]),sourceGapMm=np.array([1.]))
        q,r=scaffold_clearance(w,p,t);self.assertEqual(q['sourceGapMm'][0],.5);self.assertEqual(q['authoredSourceGapMm'][0],1.)
        p[3:,2]=-.5;q,r=scaffold_clearance(w,p,t);self.assertEqual(q['sourceGapMm'][0],1.)


if __name__=='__main__':unittest.main()
