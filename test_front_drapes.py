"""Coverage and preservation checks for direction-independent drape routing."""
import json,unittest
from pathlib import Path
from garment_analysis import digest


class AllDrapePolicyTests(unittest.TestCase):
    def test_current_drape_policies_do_not_select_by_front_or_rear(self):
        for name in ['ao-dai','etoile','credendum']:
            policy=json.loads(Path('construction-'+name+'-all-drapes.json').read_text())
            self.assertTrue(policy['supportDomains'])
            self.assertTrue(all('centroidHalfspace' not in d for d in policy['supportDomains']))
        policy=json.loads(Path('construction-credendum-all-drapes.json').read_text())
        self.assertTrue(any(3 in d['sourceRegions'] for d in policy['supportDomains']))

    @unittest.skipUnless(Path('outputs/all-analyzed-drapes-v1/report.json').exists(),'Local drape comparison unavailable')
    def test_front_improves_while_attachments_and_accepted_rears_remain(self):
        rows=json.loads(Path('outputs/all-analyzed-drapes-v1/report.json').read_text())
        for row in rows:
            self.assertEqual(row['protectedMovementMm']['maximum'],0.)
            self.assertLess(row['rearChangeMm'],1e-6)
            self.assertLess(row['previousRearVsAcceptedMm'],3e-6)
            if row['name']!='etoile':
                self.assertGreater(row['additionalDrapeFaces'],10000)
                strain=row['frontSourceEdgeStrainP95Percent'];self.assertLess(strain['after'],strain['before']*.3)
            for p,h in row['inputHashes'].items():self.assertEqual(digest(p),h)


if __name__=='__main__':unittest.main()
