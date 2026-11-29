"""Regression tests for chart registration and exact corner correspondence."""
import json,unittest
from pathlib import Path
import numpy as np
import align_uv_boundaries as u
import remap_aligned_corners as r
from refine_hybrid_uv_map import centre_trace,KEYS

class CurveTests(unittest.TestCase):
    def test_two_uv_sides_use_one_curve_parameter(self):
        curve=np.array([[[0.,0.],[1.,0.]],[[0.,1.],[1.,1.]]])
        arc=np.array([0.,np.sqrt(2)])
        parameter,distance,edge,fraction=u.project_curve(np.array([[[0.,.25],[1.,.75]]]),curve,arc)
        np.testing.assert_allclose(fraction,[.5],atol=1e-12)
        np.testing.assert_allclose(parameter,[np.sqrt(2)/2],atol=1e-12)

@unittest.skipUnless((r.OUT/'mapping.npz').exists(),'Local registered mapping not present')
class RegisteredCornerTests(unittest.TestCase):
    def test_original_conflicts_close_without_losing_their_references(self):
        original=np.load('outputs/hybrid-corner-audit-v1/corner-bindings.npz');new=np.load(r.AUDIT)
        oldconflict=original['vertexHasConflictingNativeBinding']
        self.assertGreater(int(oldconflict.sum()),0)
        self.assertTrue(new['vertexHasConsistentNativeBinding'][oldconflict].all())
        prior_corner_references=original['cornerHasNativeReference']&oldconflict[original['triangles']]
        self.assertTrue(new['cornerHasNativeReference'][prior_corner_references].all())
        self.assertFalse(new['vertexHasConflictingNativeBinding'].any())
        self.assertLess(float(new['vertexReferenceSpreadMm'].max()),1e-8)

    def test_three_chart_shoulder_junction_maps_to_the_native_junction(self):
        af=np.load(u.h.AF);aligned=np.load(r.ALIGN)['alignedUv'];hits=np.where(af['triangles']==726)
        source=np.unique(af['uv'][hits],axis=0);mapped=np.unique(aligned[hits],axis=0)
        self.assertEqual(len(source),3);self.assertEqual(len(mapped),3)
        trace=json.loads(Path('outputs/uv-target-conflict-trace/trace.json').read_text())[0]
        native=np.array(trace['exactNativeVertexSeamWitnesses'][0]['nativeUvAtSameVertex'])
        distance=np.linalg.norm(mapped[:,None]-native[None,:],axis=2)
        np.testing.assert_allclose(distance.min(1),0,atol=1e-9)

    def test_uv_registration_preserves_orientation_and_original_model_uvs(self):
        af=np.load(u.h.AF);alignment=np.load(r.ALIGN);a=alignment['originalUv'];b=alignment['alignedUv']
        np.testing.assert_array_equal(a,af['uv'])
        area=u.cross2(a[:,1]-a[:,0],a[:,2]-a[:,0]);new=u.cross2(b[:,1]-b[:,0],b[:,2]-b[:,0])
        self.assertFalse((area*new < -1e-16).any())
        self.assertFalse(((abs(new)<1e-13)&(abs(area)>1e-13)).any())

    def test_registered_donor_seams_share_one_physical_position(self):
        original=np.load('outputs/summer-uv-review/requested-donor-uv-arrays.npz');registered=np.load(u.OUT/'registered-donors.npz')
        for key in KEYS[2:]:
            p=original[key+'_p'].reshape(-1,3);q=registered[key+'_p'].reshape(-1,3)
            _,first,inv=np.unique(p.round(6),axis=0,return_index=True,return_inverse=True)
            np.testing.assert_array_equal(q,q[first][inv])
        m=np.load(r.OUT/'mapping.npz')
        for vertex in [403,405,867,870,872,910,957,4086]:
            self.assertTrue(m['donorGuidedVertex'][vertex])
            self.assertLess(float(m['donorVertexTargetSpreadMm'][vertex]),1e-8)

    def test_every_native_corner_binding_and_centre_trace_replay(self):
        m=np.load(r.OUT/'mapping.npz');vf=np.load(r.h.VF);af=np.load(r.h.AF);prior=np.load(r.SOURCE)
        p=m['mappedPosition'];t=m['triangles'];found=m['cornerHasNativeReference']
        np.testing.assert_array_equal(t,af['triangles'])
        error=np.linalg.norm(p[t]-m['cornerTargetPosition'],axis=2)
        self.assertLess(float(error[found].max()),1e-4)
        replay=np.einsum('ni,nij->nj',m['vanillaBary'],vf['position'][vf['triangles'][m['vanillaFace']]])
        np.testing.assert_allclose(replay,p,atol=1e-8,rtol=0)
        _,trace,_,_=centre_trace(m['afPosition'],t,p,prior['mode'])
        np.testing.assert_allclose(trace[:,0],0,atol=1e-9)
        report=json.loads((r.OUT/'report.json').read_text())
        self.assertEqual(report['donorGuidedVerticesWithInconsistentCornerTargets'],0)
        self.assertLess(report['donorSharedVertexTargetSpreadMm']['maximum'],1e-8)
        donor_reference=(m['donorCornerOwner']>=0)&m['donorGuidedVertex'][t]
        donor_error=np.linalg.norm(p[t]-m['donorCornerTargetPosition'],axis=2)
        self.assertLess(float(donor_error[donor_reference].max()),1e-8)
        # Corner agreement and facet orientation are separate checks. The
        # latter is retained in the report; do not move fixed bindings to
        # make an unrelated geometry-screen score disappear.
        cross=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        self.assertFalse((np.linalg.norm(cross,axis=1)<1e-9).any())

if __name__=='__main__':unittest.main()
