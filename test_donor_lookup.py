"""Regression checks for native-fixed donor continuation and regional selection."""
import json,unittest
import numpy as np
import build_hybrid_uv_map as h
import remap_donor_corners as c
from donor_surface_lookup import DonorLookup,OUT as LOOKUP
from refine_hybrid_uv_map import defects,centre_trace,KEYS

@unittest.skipUnless((c.OUT/'mapping.npz').exists(),'Local constrained donor candidate absent')
class DonorLookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=np.load(c.OUT/'mapping.npz');cls.old=np.load(c.SOURCE);cls.vf=np.load(h.VF);cls.af=np.load(h.AF);cls.lookup=DonorLookup(cls.vf);cls.report=json.loads((c.OUT/'report.json').read_text())

    def test_native_corners_and_surface_addresses_are_unchanged(self):
        m,old=self.m,self.old;native=old['lockedNativeCornerVertex']
        self.assertEqual(int(native.sum()),7457)
        for key in ['mappedPosition','vanillaFace','vanillaBary']:
            np.testing.assert_array_equal(m[key][native],old[key][native])
        for key in ['cornerHasNativeReference','cornerTargetPosition','alignedUv','triangles']:
            np.testing.assert_array_equal(m[key],old[key])
        native_error=np.linalg.norm(m['mappedPosition'][m['triangles']]-m['cornerTargetPosition'],axis=2)[m['cornerHasNativeReference']]
        self.assertLess(float(native_error.max()),1e-4)
        np.testing.assert_array_equal(m['triangles'],self.af['triangles'])

    def test_donor_projection_cannot_select_native_skin_even_for_bad_input(self):
        lookup=self.lookup;m=self.m;guide=m['donorGuidedVertex']
        self.assertEqual(int(guide.sum()),1600)
        self.assertFalse(lookup.native[m['vanillaFace'][guide]].any())
        # Deliberately feed positions inside the old wrong native target faces.
        ids=np.array([875,876,1177,3050]);faces=self.old['vanillaFace'][ids]
        self.assertTrue(lookup.native[faces].all())
        _,newface,_,_=lookup.bind('lunar_top',lookup.flat[faces].mean(1))
        self.assertFalse(lookup.native[newface].any())

    def test_regional_priority_uses_coverage_and_the_matching_body_part(self):
        report=self.report
        for region,order in report['regionalPriority'].items():
            scores=[report['coverage'][key][region]['areaMm2']for key in order]
            self.assertEqual(scores,sorted(scores,reverse=True))
            self.assertEqual(len({'legs'if'legs'in key else'top'for key in order}),1)
        self.assertEqual(report['regionalPriority']['outer_hip_waist'][0],'viera_legs')
        self.assertGreater(report['selectedDonors']['viera_legs'],report['selectedDonors']['lunar_legs'])

    def test_no_orientation_flags_or_collapsed_triangles_and_old_armpits_are_repaired(self):
        m=self.m;p=m['mappedPosition'];t=m['triangles']
        self.assertFalse(defects(p,t,self.vf,self.af['group']).any())
        review=json.loads((c.OUT/'geometry-review.json').read_text())
        self.assertEqual(len(review['originalFlagFaces']),12)
        # Actual 4x smooth normals at all three bound corners agree with these facets.
        self.assertGreater(np.min(review['originalFlagFacetToCornerSurfaceNormalDots']),0)
        area=np.linalg.norm(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),axis=1)
        self.assertGreater(float(area.min()),1e-9)

    def test_corner_aliases_remain_one_physical_target_and_surface_replays(self):
        m=self.m;t=m['triangles'];p=m['mappedPosition'];guide=m['donorGuidedVertex']
        self.assertLess(float(np.nanmax(m['donorVertexTargetSpreadMm'][guide])),1e-8)
        cc=m['donorCornerOwner']>=0
        error=np.linalg.norm(p[t]-m['donorCornerTargetPosition'],axis=2)
        self.assertLess(float(error[cc].max()),1e-8)
        replay=np.einsum('ni,nij->nj',m['vanillaBary'],self.vf['position'][self.vf['triangles'][m['vanillaFace']]])
        np.testing.assert_allclose(replay,p,atol=1e-8,rtol=0)

    def test_crotch_trace_stays_centred(self):
        m=self.m;_,trace,_,_=centre_trace(m['afPosition'],m['triangles'],m['mappedPosition'],self.old['mode'])
        self.assertEqual(len(trace),492);self.assertLess(float(abs(trace[:,0]).max()),1e-9)

    def test_no_new_nonadjacent_triangle_crossings(self):
        previous=set(map(tuple,np.load(c.OUT/'previous-triangle-crossings.npy').tolist()))
        current=set(map(tuple,np.load(c.OUT/'current-triangle-crossings.npy').tolist()))
        self.assertFalse(current-previous)
        self.assertEqual(len(previous-current),12)

    def test_protected_inputs_and_previous_candidates_are_unchanged(self):
        for path,value in self.report['inputHashes'].items():self.assertEqual(h.sha(path),value,path)
        for path,value in json.loads((LOOKUP/'report.json').read_text())['inputHashes'].items():self.assertEqual(h.sha(path),value,path)

if __name__=='__main__':unittest.main()
