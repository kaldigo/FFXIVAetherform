"""Saved common-field trial: correspondence, source detail and continuity."""
import unittest,json
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-body-field-v6')


@unittest.skipUnless((ROOT/'report.json').exists(),'Requires saved body-field trial')
class BodyFieldResultTests(unittest.TestCase):
    def test_inputs_correspondence_and_payload_unchanged(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)
        detail=json.loads((ROOT/'curvature-review.json').read_text())
        for mode in ['control','consistent-pn','mls']:
            self.assertTrue(all(report['cases'][mode]['payloadUnchanged'].values()))
            self.assertTrue(all(detail[mode]['correspondenceArraysUnchanged'].values()))

    def test_offsets_pins_and_contacts_remain_valid(self):
        report=json.loads((ROOT/'report.json').read_text());detail=json.loads((ROOT/'curvature-review.json').read_text())
        for mode in ['control','consistent-pn','mls']:
            r=report['cases'][mode]
            self.assertEqual(r['skinClothContactPairs'],0)
            self.assertEqual(r['newReversedAgainstPrevious'],0)
            self.assertLess(r['maximumClearanceDeficitMm'],2e-4)
            self.assertEqual(r['uvTargetsLockedAfterEvaluationMaximumDriftMm'],0)
            self.assertLess(detail[mode]['uvBackedOffsetVectorMaximumErrorMm'],1e-9)

    def test_curvature_reduction_and_shared_edge_values(self):
        report=json.loads((ROOT/'curvature-review.json').read_text())
        self.assertGreater(report['curvatureReductionVsControlPercent'],15)
        edge=json.loads((ROOT/'edge-continuity.json').read_text())
        self.assertGreater(edge['sharedEdges'],200)
        self.assertLess(edge['maximumFieldDifferenceMm'],1e-9)


if __name__=='__main__':unittest.main()
