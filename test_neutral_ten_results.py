"""All-ten neutral rerun preserves saved analysis and renders actual normal maps."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/ten-neutral-mapped-v1')


@unittest.skipUnless((ROOT/'batch-report.json').exists(),'Completed neutral ten-piece batch unavailable')
class NeutralTenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.rows=json.loads((ROOT/'batch-report.json').read_text());cls.manifest=json.loads((ROOT/'cases.json').read_text())

    def test_every_original_piece_has_fresh_neutral_geometry_and_render(self):
        old=json.loads(Path('outputs/ten-current-general-analysis-v4/cases.json').read_text())['cases'];self.assertEqual({r['model'] for r in self.rows},{r['model'] for r in old});self.assertEqual(len(self.rows),10)
        for row in self.rows:
            self.assertEqual(row['status'],'current-preview-complete',row['name']+': '+row.get('error',''));m=json.loads((Path(row['folder'])/'run/run.json').read_text());self.assertTrue({'saved-analysis-and-constraints','fresh-reconstruction','fresh-bindings','fresh-refit','fresh-postprocess','current-support-routing','fresh-render'}<=set(m['completedStages']));self.assertNotIn('fresh-analysis',m['completedStages'])

    def test_saved_analysis_and_constraint_policies_are_unchanged(self):
        for row in self.rows:
            folder=Path(row['folder']);self.assertEqual(digest(folder/'run/analysis.json'),digest(row['analysisSource']));m=json.loads((folder/'run/run.json').read_text())
            for path,sha in m['inputHashes'].items():self.assertEqual(digest(path),sha,path)
            cfg=json.loads(Path(row['config']).read_text());old=json.loads((Path(row['base']).parent/'config.json').read_text());self.assertEqual(cfg['constructionAnalysis'],old['constructionAnalysis'])

    def test_all_solve_inputs_are_neutral_while_final_textures_keep_original_strength(self):
        for row in self.rows:
            root=Path(row['folder']);r=json.loads((root/'run/reconstruction/normal-map-report.json').read_text());self.assertEqual(r['normalFieldSettings']['reconstructionNormalInput'],'neutral');self.assertEqual(r['normalFieldSettings']['textureNormalInfluence'],0.)
            render=json.loads((root/'normal-map-render.json').read_text());self.assertTrue(render['allColumnsNormalMapped']);self.assertEqual(render['sourceNormalMapStrengths'],r['normalFieldSettings']['sourceMaterialNormalStrengths']);self.assertGreater(max(render['sourceNormalMapStrengths']),0.)

    def test_hard_controls_payload_and_uv_attachments_remain_exact(self):
        for row in self.rows:
            p=row['preservation'];self.assertEqual(p['hardControlMaximumMovementMm'],0.);self.assertTrue(all(p['payloadUnchanged'].values()));self.assertTrue(p['clothingUvUnchanged']);self.assertEqual(row['geometryReview']['uvAttachmentMaximumDriftMm'],0.)

    def test_every_explicitly_hanging_face_still_uses_its_saved_support_policy(self):
        for row in self.rows:
            cfg=json.loads(Path(row['config']).read_text());policy=json.loads(Path(cfg['constructionAnalysis']).read_text());data=np.load(Path(row['folder'])/'run/deformation/construction.npz');declared=np.isin(data['sourceRegion'],policy['hangingSourceRegions'])&((data['operations']&32)==0);self.assertTrue(data['domainFace'][declared].all());self.assertFalse(data['bodyFollowingFace'][declared].any())

    def test_layer_guards_are_active_and_collapsed_uvs_are_rendered(self):
        for row in self.rows:
            folder=Path(row['folder']);path=folder/'run/reconstruction/layer-report.json'
            if path.exists():
                r=json.loads(path.read_text())
                if r.get('constraints'):self.assertEqual(r['reversedAgainstCandidate'],0);self.assertLessEqual(r['maximumClearanceDeficitMm'],2e-4)
        for model in ['c0201e0769_dwn','c0201e0289_dwn','c0201e0038_top']:
            r=json.loads((ROOT/model/'normal-map-render.json').read_text());self.assertGreater(r['collapsedUvFrameFallbackFaces']['reconstruction'],0)

    def test_two_accepted_neutral_trials_reproduce_without_a_field_monkeypatch(self):
        for model in ['c0201e6063_top','c0201e0649_dwn']:
            old=np.load(Path('outputs/reconstruction-texture-input-trial-v1')/model/'neutral/reconstruction/normal-map-reference.npz')['position'];current=np.load(ROOT/model/'run/reconstruction/normal-map-reference.npz')['position'];np.testing.assert_array_equal(current,old)

    def test_code_snapshot_matches_the_exact_run(self):
        for path,sha in self.manifest['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/Path(path).name),sha)
        version=json.loads((ROOT/'render-version.json').read_text())
        for path,sha in version['codeHashes'].items():self.assertEqual(digest(ROOT/'render-code'/Path(path).name),sha)
        for row in self.rows:
            self.assertEqual(row['renderVersion']['codeHashes'],version['codeHashes'])
            for path,sha in row['geometryUnchangedForRerender'].items():self.assertEqual(digest(path),sha)


if __name__=='__main__':unittest.main()
