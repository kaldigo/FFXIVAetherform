import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-surface-fairing-v2')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires saved surface-fairing trial')
class SurfaceFairingResultTests(unittest.TestCase):
    def test_resources_and_snapshot_hashes(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)

    def test_interfaces_payload_and_own_smoothness_metrics(self):
        original=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz')
        for name in ['average-4','average-8']:
            mesh=np.load(ROOT/name/'mesh.npz');data=np.load(ROOT/name/'fairing.npz');report=json.loads((ROOT/name/'report.json').read_text())
            np.testing.assert_array_equal(mesh['position'][data['protectedVertex']],original['position'][data['protectedVertex']])
            for key in original.files:
                if key!='position':np.testing.assert_array_equal(mesh[key],original[key])
            self.assertEqual(report['newSkinClothContactPairs'],0);self.assertEqual(report['newReversedTriangles'],0)
            self.assertLess(report['excessNormalDetailAfter']['rms'],report['excessNormalDetailBefore']['rms'])
            self.assertLess(report['broadAverageMovementMaximumMm'],.06)

if __name__=='__main__':unittest.main()
