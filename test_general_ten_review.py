"""Regression checks for the unrestricted analysis-driven ten-piece run."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/ten-current-general-analysis-v4')


@unittest.skipUnless((ROOT/'batch-report.json').exists(),'Completed general batch unavailable')
class GeneralTenReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((ROOT/'batch-report.json').read_text());cls.manifest=json.loads((ROOT/'cases.json').read_text())

    def test_all_ten_use_automatic_analysis_and_full_fresh_stages(self):
        self.assertEqual(len(self.rows),10)
        for row in self.rows:
            self.assertEqual(row['status'],'current-preview-complete',row['name']+': '+row.get('error',''))
            root=Path(row['folder'])/'run';r=json.loads((root/'run.json').read_text());self.assertIn('automatic-construction-analysis',r['completedStages']);self.assertIn('current-support-routing',r['completedStages']);self.assertEqual(r['reusedUnchangedPhases'],['native density preparation only'])
            policy=json.loads((root/'automatic-construction/policy.json').read_text());self.assertEqual(policy['classification'],'source-construction-all-domains-v1')
            self.assertTrue(all('centroidHalfspace' not in s and s.get('minimumRelativeArea',0)==0 for s in policy['supportDomains']))

    def test_classified_hanging_faces_are_all_routed_and_no_body_pins_remain_inside_them(self):
        for row in self.rows:
            root=Path(row['folder'])/'run';policy=json.loads((root/'automatic-construction/policy.json').read_text());data=np.load(root/'deformation/construction.npz');declared=np.isin(data['sourceRegion'],policy['hangingSourceRegions'])&((data['operations']&32)==0)
            self.assertTrue(data['domainFace'][declared].all());self.assertFalse(data['bodyFollowingFace'][declared].any())

    def test_lunar_marks_are_released_and_panel_support_stage_is_not_missing(self):
        root=ROOT/'c0201e0769_dwn/run';a=json.loads((root/'analysis.json').read_text());self.assertTrue({616,622}<=set(a['reconstructionReleasedNativeVertices']))
        p=json.loads((root/'automatic-construction/policy.json').read_text());self.assertEqual(set(p['hangingSourceRegions']),{2,3,4});r=json.loads((root/'deformation/report.json').read_text());self.assertGreater(r['routedSupportFaces'],120000)

    def test_successes_preserve_hard_controls_payload_and_uv_attachments(self):
        for row in self.rows:
            r=row['preservation'];self.assertEqual(r['hardControlMaximumMovementMm'],0.);self.assertTrue(all(r['payloadUnchanged'].values()));self.assertTrue(r['clothingUvUnchanged']);self.assertEqual(row['geometryReview']['uvAttachmentMaximumDriftMm'],0.)

    def test_frozen_source_snapshot_matches_recorded_code(self):
        for path,sha in self.manifest['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/Path(path).name),sha)

    def test_layer_repairs_pass_orientation_and_clearance_without_moving_hard_controls(self):
        for row in self.rows:
            path=Path(row['folder'])/'run/reconstruction/layer-report.json'
            if not path.exists():continue
            r=json.loads(path.read_text())
            if not r.get('constraints'):continue
            self.assertEqual(r['reversedAgainstCandidate'],0);self.assertEqual(r['fixedMaximumMovementMm'],0.)
            self.assertLessEqual(r['maximumClearanceDeficitMm'],2e-4)
        r=json.loads((ROOT/'c0201e0038_top/run/reconstruction/layer-report.json').read_text())
        self.assertEqual(r['method'],'vector-clearance-with-orientation');self.assertGreater(r['scalarAttempt']['reversedTriangles'],0)


if __name__=='__main__':unittest.main()
