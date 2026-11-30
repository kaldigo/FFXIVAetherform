import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-surface-reference-v3')


@unittest.skipUnless((ROOT/'report.json').exists(),'Requires saved surface-reference trial')
class SurfaceReferenceResultTests(unittest.TestCase):
    def test_inputs_payload_and_correspondence_remain_unchanged(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)
        original=np.load('outputs/2b-body-field-v6/mls/bindings.npz')
        for mode in ['geometric','authored']:
            self.assertTrue(all(report['cases'][mode]['payloadUnchanged'].values()))
            new=np.load(ROOT/mode/'bindings.npz')
            for key in ['sourceAnchor','sourceFace','sourceBary','bodyFace','bodyBary','bodyRotation','uv','uvBackedVertex']:
                np.testing.assert_array_equal(original[key],new[key])

    def test_reference_slope_and_height_errors_both_improve(self):
        report=json.loads((ROOT/'report.json').read_text())
        for mode in ['geometric','authored']:
            r=report['cases'][mode]
            self.assertLess(r['normalReferenceErrorAfter']['rmsDegrees'],r['normalReferenceErrorBefore']['rmsDegrees'])
            self.assertLess(r['bodyRelativeHeightRmsAfterMm'],r['bodyRelativeHeightRmsBeforeMm'])
            self.assertLessEqual(r['maximumMovementMm'],2.+1e-10)
            self.assertEqual(r['skinClothContactPairs'],0);self.assertEqual(r['newReversedTriangles'],0)

    def test_protected_edges_and_clothing_stay_exact(self):
        before=np.load('outputs/2b-body-field-v6/mls/deformation/mesh.npz')['position']
        for mode in ['geometric','authored']:
            after=np.load(ROOT/mode/'mesh.npz')['position'];data=np.load(ROOT/mode/'fit.npz')
            np.testing.assert_array_equal(after[data['protectedVertex']],before[data['protectedVertex']])
            r=json.loads((ROOT/mode/'report.json').read_text());self.assertEqual(r['maximumClothingChangeMm'],0.)
            self.assertGreater(r['maximumInteriorUvTargetChangeMm'],.1)


if __name__=='__main__':unittest.main()
