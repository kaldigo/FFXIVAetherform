"""Preservation and geometry checks for the separate saved field-filter trial."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-field-smoothing-v2')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires saved field-filter trial')
class FieldSmoothingResultTests(unittest.TestCase):
    def test_inputs_and_code_snapshots_preserved(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)

    def test_boundaries_payload_and_geometry_checks(self):
        before=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz')
        for name in ['radius-12','radius-20']:
            mesh=np.load(ROOT/name/'mesh.npz');data=np.load(ROOT/name/'field.npz');report=json.loads((ROOT/name/'report.json').read_text())
            np.testing.assert_array_equal(mesh['position'][data['protectedVertex']],before['position'][data['protectedVertex']])
            for key in before.files:
                if key!='position':np.testing.assert_array_equal(mesh[key],before[key])
            self.assertEqual(report['newReversedTriangles'],0);self.assertEqual(report['newSkinClothContactPairs'],0)
            self.assertEqual(report['acceptedFraction'],1.);self.assertEqual(report['contactBackoffFraction'],1.)
            self.assertGreater(report['maximumMovementMm'],0.)

if __name__=='__main__':unittest.main()
