"""Evidence checks for texture-driven shoulder peaks in Ao Dai reconstruction."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest


@unittest.skipUnless(Path('outputs/ao-dai-shoulder-normal-probes-v1/report.json').exists(),'Local shoulder diagnostics unavailable')
class ShoulderDiagnosisTests(unittest.TestCase):
    def test_local_texture_replay_matches_the_full_shoulder_peaks(self):
        r=json.loads(Path('outputs/ao-dai-shoulder-normal-probes-v1/report.json').read_text())
        for p in r['probes']['centroid-normal'].values():self.assertLess(p['currentReplayErrorMm'],.02);self.assertGreater(p['verticalMoveMm'],8.)

    def test_texture_removal_removes_the_peaks_and_dense_sampling_does_not(self):
        r=json.loads(Path('outputs/ao-dai-shoulder-normal-probes-v1/report.json').read_text())
        for key,p in r['probes']['no-texture'].items():
            self.assertLess(p['movementFromScaffoldMm'],.25)
            self.assertGreater(r['probes']['16-sample-normal'][key]['verticalMoveMm'],8.)

    def test_layer_separation_is_not_the_source_at_the_examined_peaks(self):
        base=Path('outputs/ao-dai-cloth-interiors-v2/run/reconstruction');a=np.load(base/'normal-map-reference.npz')['position'];b=np.load(base/'coupling.npz')['before'];ids=[10481,13474,4829,7991];np.testing.assert_array_equal(a[ids],b[ids])

    def test_source_working_and_refit_assets_remain_unchanged(self):
        r=json.loads(Path('outputs/ao-dai-shoulder-diagnosis-v1/report.json').read_text())
        for path,sha in r['inputHashes'].items():self.assertEqual(digest(path),sha,path)


if __name__=='__main__':unittest.main()
