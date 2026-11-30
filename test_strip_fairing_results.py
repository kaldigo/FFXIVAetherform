import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-strip-fairing-v4')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires strip trial')
class StripResultTests(unittest.TestCase):
    def test_original_inputs_and_code_snapshots(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)

    def test_interfaces_source_ridges_and_payload_remain_exact(self):
        original=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz')
        for name in ['length-20','length-40']:
            mesh=np.load(ROOT/name/'mesh.npz');data=np.load(ROOT/name/'strips.npz');report=json.loads((ROOT/name/'report.json').read_text())
            for mask in ['protectedVertex','sourceFeatureVertex']:
                np.testing.assert_array_equal(mesh['position'][data[mask]],original['position'][data[mask]])
            for key in original.files:
                if key!='position':np.testing.assert_array_equal(mesh[key],original[key])
            self.assertGreater(report['sourceFeatureVertices'],0)
            self.assertEqual(report['newReversedTriangles'],0);self.assertEqual(report['newSkinClothContactPairs'],0)
            self.assertLessEqual(report['broadPatchAverageMovementMaximumMm'],report['broadMovementLimitMm'])

    def test_both_strips_improve_their_measured_objective_without_claiming_uniform_success(self):
        for length in [20,40]:
            report=json.loads((ROOT/f'length-{length}/report.json').read_text());data=np.load(ROOT/f'length-{length}/strips.npz')
            self.assertEqual(report['lengthMm'],length);self.assertEqual(report['acceptedFraction'],1.)
            self.assertLess(report['weightedStripResidualAfter'],report['weightedStripResidualBefore'])
            self.assertLess(report['mappedStripExcessRmsAfter'],report['mappedStripExcessRmsBefore'])
            self.assertEqual(len(data['afterNormalDetail']),report['activeStripFits'])

if __name__=='__main__':unittest.main()
