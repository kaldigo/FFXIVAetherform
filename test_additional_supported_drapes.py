"""Preservation and source-guide checks for Etoile and Credendum trials."""
import json,unittest
from pathlib import Path
import numpy as np
from audit_garment_batch import array_digest
from garment_analysis import digest

CASES=[('etoile','c0201e0694_top'),('credendum','c0201e0818_top')]


class AdditionalSupportedDrapeTests(unittest.TestCase):
    def test_fixed_positions_skin_and_outside_regions_are_exact(self):
        for name,model in CASES:
            with self.subTest(name=name):
                base=Path('outputs/ten-piece-generic-v2')/model/'run';out=Path('outputs')/(name+'-supported-rear-v1');old=np.load(base/'postprocess/mesh.npz');new=np.load(out/'mesh.npz');d=np.load(out/'guide.npz');a=np.load(base/'refit/attachments.npz')
                for mask in [d['fixedVertex'],d['bodyDrivenVertex'],a['uvBackedVertex']]:np.testing.assert_array_equal(new['position'][mask],old['position'][mask])
                outside=np.unique(old['triangles'][~d['domainFace']]);np.testing.assert_array_equal(new['position'][outside],old['position'][outside])

    def test_topology_uvs_weights_and_lineage_are_unchanged(self):
        for name,model in CASES:
            old=Path('outputs/ten-piece-generic-v2')/model/'run/postprocess/mesh.npz';new=Path('outputs')/(name+'-supported-rear-v1/mesh.npz')
            for key in ['triangles','uv','weights','boneNames','sourceFace','sourceBarycentric']:self.assertEqual(array_digest(old,key),array_digest(new,key),(name,key))

    def test_source_semantics_keep_bow_and_armour_fixed(self):
        for name,model,protected_regions in [('etoile','c0201e0694_top',[2]),('credendum','c0201e0818_top',[0,1,5,6,7,8,9,10,17])]:
            base=Path('outputs/ten-piece-generic-v2')/model/'run';old=np.load(base/'postprocess/mesh.npz');new=np.load(Path('outputs')/(name+'-supported-rear-v1/mesh.npz'));analysis=np.load(Path('outputs')/(name+'-support-analysis-v1/analysis.npz'));ids=np.unique(old['triangles'][np.isin(analysis['sourceRegion'],protected_regions)]);self.assertGreater(len(ids),0);np.testing.assert_array_equal(new['position'][ids],old['position'][ids])

    def test_source_metric_improves_and_orientation_is_preserved(self):
        for name,_ in CASES:
            r=json.loads((Path('outputs')/(name+'-supported-rear-v1/report.json')).read_text());self.assertLess(r['edgeRelativeLengthError']['supportDriven']['p95'],.2*r['edgeRelativeLengthError']['current']['p95']);self.assertEqual(r['sourceRelativeRearOrientationDisagreements']['supportDriven'],0);self.assertEqual(r['collapsedTriangles'],0);self.assertEqual(r['guide']['guideRotationDegrees'],0.)

    def test_historical_analysis_replays_and_inputs_are_unchanged(self):
        for name,_ in CASES:
            analysis=json.loads((Path('outputs')/(name+'-support-analysis-v1/transfer-report.json')).read_text());self.assertLess(analysis['sourceReplayMaximumMm'],1e-6);self.assertEqual(analysis['unmappedFaces'],0)
            for path,sha in analysis['inputHashes'].items():self.assertEqual(digest(path),sha,path)
            report=json.loads((Path('outputs')/(name+'-supported-rear-v1/report.json')).read_text())
            for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha,path)

    def test_previous_ao_dai_trial_and_gallery_are_unchanged(self):
        index=json.loads(Path('ao-dai-supported-skirt-trial.json').read_text())
        for a in index['artifacts'].values():self.assertEqual(digest(a['path']),a['sha256'],a['path'])
        original=json.loads(Path('ten-piece-shape-review.json').read_text())
        for a in original['artifacts'].values():self.assertEqual(digest(a['path']),a['sha256'],a['path'])
        for case in original['cases']:
            for a in case['artifacts'].values():self.assertEqual(digest(a['path']),a['sha256'],a['path'])

if __name__=='__main__':unittest.main()
