"""Verify the cause is introduced before refitting, with frozen source addresses."""
import json
import unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/etoile-shoulder-diagnosis-v2')


@unittest.skipUnless((ROOT/'report.json').exists(),'Local game-derived diagnosis unavailable')
class ShoulderReconstructionDiagnosisTests(unittest.TestCase):
    def test_clear_source_starts_clipping_before_refit(self):
        r=json.loads((ROOT/'report.json').read_text())
        for side,stages in r['regions'].items():
            self.assertEqual(stages['Native flat']['insideSkinOver01Mm'],0,side)
            self.assertGreater(stages['Native flat']['minimumSignedGapMm'],.4)
            self.assertLess(stages['Authored curve']['minimumSignedGapMm'],-.9)
            self.assertLess(stages['Normal reconstruction']['minimumSignedGapMm'],-2.7)

    def test_skin_curve_and_cloth_relief_are_independent_contributors(self):
        r=json.loads((ROOT/'reconstruction-ablation.json').read_text());data=np.load(ROOT/'reconstruction-ablation.npz')
        for side,a in r.items():
            self.assertTrue(a['frozenSourceFootprint'])
            self.assertEqual(a['variants']['clothCurveOnly']['overlapSamples'],0)
            self.assertGreater(a['variants']['skinCurveOnly']['overlapSamples'],1000)
            c=a['affectedContributionsMeanMm']
            self.assertGreater(c['skinCurveOutward'],1.5)
            self.assertLess(c['clothReliefOutward'],-1.3)
            self.assertLess(abs(c['skinReliefOutward']),.15)
            self.assertEqual(a['affectedSamples'],a['sourceCoveredAffectedSamples'])
            bary=data[side+'_sourceSkinBarycentric']
            np.testing.assert_allclose(bary.sum(1),1.,atol=1e-10)
            self.assertGreaterEqual(bary.min(),-1e-10)

    def test_working_inputs_are_unchanged(self):
        for path,sha in json.loads((ROOT/'report.json').read_text())['inputHashes'].items():
            self.assertEqual(digest(path),sha,path)


if __name__=='__main__':unittest.main()
