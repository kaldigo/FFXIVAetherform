"""Checks for the experimental 2B density/reconstruction and rim-guided refit."""
import json,unittest
import numpy as np
from reference_surface import areas
from refit_two_b_trial import OUT
import build_hybrid_uv_map as h

@unittest.skipUnless((OUT/'reconstruction-and-cuff-audit.json').exists(),'Local 2B trial absent')
class TwoBTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=np.load(OUT/'reconstruction/normal-map-reference.npz');cls.source=np.load(OUT/'reconstruction/source-reference.npz');cls.m=np.load(OUT/'geometry-filtered.npz');cls.audit=json.loads((OUT/'reconstruction-and-cuff-audit.json').read_text())

    def test_density_and_orientation_constrained_normal_reconstruction(self):
        r=json.loads((OUT/'reconstruction/normal-map-report.json').read_text());self.assertTrue(r['solver']['success']);self.assertLess(abs(r['density']['reconstructedAFDensityBySlot']['legs']-4),.1);self.assertEqual(r['reversedMeasuredFaces'],0)
        self.assertLess(self.audit['heldOutAreaWeightedNormalRmsDegrees'],6.)

    def test_source_uvs_and_named_weights_survive_refinement(self):
        g=self.g
        for key,source in [('uv','sourceUv'),('weights','sourceWeights')]:
            expected=np.einsum('fci,fij->fcj',g['sourceBarycentric'],self.source[source][g['sourceFace']]);np.testing.assert_allclose(g[key],expected,atol=1e-12)
        self.assertGreaterEqual(float(self.m['weights'].min()),0);np.testing.assert_allclose(self.m['weights'].sum(-1),1,atol=1e-12)
        np.testing.assert_array_equal(self.m['triangles'],g['triangles']);np.testing.assert_array_equal(self.m['weights'],g['weights']);np.testing.assert_array_equal(self.m['uv'][g['group']!='legs_skin'],g['uv'][g['group']!='legs_skin'])

    def test_both_stocking_rims_reduce_introduced_height_ripple(self):
        rows=json.loads((OUT/'stocking-rim-review.json').read_text());self.assertEqual(len(rows),2)
        for row in rows:self.assertLess(row['variants']['filtered']['highFrequencyHeightRmsMm'],.8*row['variants']['raw']['highFrequencyHeightRmsMm'])

    def test_skin_above_stockings_keeps_curved_af_sections(self):
        for row in self.audit['sections']:
            self.assertLess(row['skinSectionDistanceFromCurvedAfMm']['rms'],.15);self.assertLess(row['skinSectionDistanceFromCurvedAfMm']['maximum'],.5)

    def test_remaining_defects_are_recorded_outside_the_stocking_top_region(self):
        r=json.loads((OUT/'geometry-audit.json').read_text());self.assertEqual(r['collapsedTriangles'],0);self.assertGreater(r['skinOpposedAfSurfaceNormals'],0)
        faces=np.array(r['skinFacesWithOpposedNormals']);source_y=self.g['position'][self.g['triangles'][faces],1]
        self.assertGreater(float(source_y.min()),845.)

    def test_preserved_body_resources_and_trial_sources_unchanged(self):
        for path,value in json.loads((OUT/'refit-report.json').read_text())['inputHashes'].items():self.assertEqual(h.sha(path),value,path)
        index=json.loads(__import__('pathlib').Path('body-resources-v1.json').read_text());self.assertEqual(h.sha(__import__('pathlib').Path(index['localFolder'])/'manifest.json'),index['manifestSha256'])

if __name__=='__main__':unittest.main()
