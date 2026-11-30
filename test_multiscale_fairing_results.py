import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-multiscale-fairing-v3')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires multiscale fairing trial')
class MultiscaleResultTests(unittest.TestCase):
    def test_inputs_and_code_snapshots_unchanged(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)

    def test_preserved_payload_interfaces_and_reported_geometry(self):
        original=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz');new=np.load(ROOT/'candidate/mesh.npz');data=np.load(ROOT/'candidate/fairing.npz');report=json.loads((ROOT/'candidate/report.json').read_text())
        np.testing.assert_array_equal(new['position'][data['protectedVertex']],original['position'][data['protectedVertex']])
        for name in original.files:
            if name!='position':np.testing.assert_array_equal(new[name],original[name])
        self.assertEqual(report['newSkinClothContactPairs'],0);self.assertEqual(report['newReversedTriangles'],0)
        self.assertLessEqual(report['broadPatchAverageMovementMaximumMm'],report['broadMovementLimitMm'])

    def test_local_crease_is_measured_and_unmet_budget_is_not_claimed_solved(self):
        original=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz');data=np.load(ROOT/'candidate/fairing.npz');report=json.loads((ROOT/'candidate/report.json').read_text())
        ids=np.unique(original['triangles'][[1713,1927,1755,1757]]);local=np.searchsorted(data['skinVertex'],ids)
        self.assertTrue(np.any(data['detailBefore'][local]>data['allowance'][local]))
        self.assertLess(report['excessRmsAfter'],report['excessRmsBefore'])
        self.assertGreater(report['remainingExcessVertices'],0)
        history=[row['excessRms'] for row in report['history']]
        self.assertTrue(all(b<=a for a,b in zip(history,history[1:])))

if __name__=='__main__':unittest.main()
