"""Full-run preservation checks for analysis-driven cloth-interior release."""
import json,unittest
from pathlib import Path
from garment_analysis import digest


@unittest.skipUnless(Path('outputs/ao-dai-cloth-interiors-v2/preservation-and-shape-audit.json').exists(),'Local full refit unavailable')
class AoDaiInteriorResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path('outputs/ao-dai-cloth-interiors-v2');cls.report=json.loads((cls.root/'preservation-and-shape-audit.json').read_text())

    def test_fixed_seams_supports_and_uv_attachments_remain_exact(self):
        r=self.report
        for k in ['hardReconstructionMovementMaximumMm','supportReconstructionMovementMaximumMm','uvAttachmentFinalDriftMaximumMm']:self.assertEqual(r[k],0.)
        self.assertEqual(r['postprocess']['maximum'],0.);self.assertEqual(r['drapeRouting']['protectedMovementMm']['maximum'],0.)
        self.assertGreater(r['supportInterfaceVertices'],0)

    def test_all_circled_sites_are_released_and_pinching_is_reduced(self):
        r=self.report;self.assertGreater(r['releasedNativeClothVertices'],0);self.assertEqual(len(r['sourcePinSites']),5)
        for site in r['sourcePinSites']:
            self.assertTrue(site['released']);self.assertGreater(site['nativeMovementMm'],0.)
            self.assertLess(abs(site['newSignedRecessMm']),.3*abs(site['previousSignedRecessMm']))

    def test_full_refit_preserves_payload_and_previous_resources(self):
        r=self.report;self.assertTrue(all(r['payloadUnchanged'].values()));self.assertTrue(all(r['finalPayloadUnchanged'].values()));self.assertTrue(r['finalClothingUvUnchanged'])
        for path,sha in r['preservedInputHashes'].items():self.assertEqual(digest(path),sha)

    def test_full_run_finishes_all_stages_without_reusing_an_old_refit(self):
        r=json.loads((self.root/'run/run.json').read_text());self.assertEqual(r['status'],'completed-shape-preview')
        self.assertEqual(r['completedStages'],['fresh-analysis','fresh-reconstruction','fresh-bindings','fresh-refit','fresh-postprocess','all-drape-support-routing','full-garment-comparison'])
        self.assertTrue((self.root/'full-refit-comparison.png').exists())


if __name__=='__main__':unittest.main()
