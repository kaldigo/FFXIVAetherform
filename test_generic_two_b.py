"""2B is a regression fixture only; the production stages have no 2B imports."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from garment_pipeline import stats
from mesh_crossings import crossing_pairs
from reference_surface import areas

ROOT=Path('outputs/garment-generic-2b-v2')

@unittest.skipUnless((ROOT/'postprocess/mesh.npz').exists(),'Local game-derived fixture is unavailable')
class GenericTwoBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=json.loads((ROOT/'analysis.json').read_text());cls.s=np.load(ROOT/'reconstruction/normal-map-reference.npz');cls.b=np.load(ROOT/'bindings/bindings.npz');cls.r=np.load(ROOT/'refit/mesh.npz');cls.p=np.load(ROOT/'postprocess/mesh.npz');cls.d=np.load(ROOT/'postprocess/postprocess.npz');cls.old=np.load('outputs/two-b-edge-refit-v3/reconstruction/normal-map-reference.npz');cls.olda=np.load('outputs/two-b-edge-refit-v3/attachments.npz')

    def test_detected_features_cover_original_profiles_and_openings(self):
        a=self.a;self.assertEqual(a['warnings'],[])
        self.assertTrue(set(self.old['fixedProfileVertex']).issubset(a['reconstructionProtectedVertices']))
        self.assertTrue(set(self.olda['edgeVertex']).issubset(a['featureVertices']))
        self.assertTrue(all(c['closed'] for c in a['curves']))

    def test_reconstruction_keeps_reference_native_and_bulge_profiles_exact(self):
        ids=self.old['fixedProfileVertex'];np.testing.assert_array_equal(self.s['position'][ids],self.old['position'][ids])
        ids=np.array(self.a['reconstructionProtectedVertices']);np.testing.assert_array_equal(self.s['position'][ids],self.s['authoredCurveBaseline'][ids])

    def test_uv_bindings_are_rebuilt_and_match_the_frozen_reference(self):
        b=self.b;old=self.olda;fixed=b['uvBackedVertex'];np.testing.assert_array_equal(fixed,old['uvBackedVertex'])
        np.testing.assert_allclose(b['sourceAnchor'][fixed],old['sourceAnchor'][fixed],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(b['effectiveTargetAnchor'][fixed],old['previousEffectiveTargetAnchor'][fixed])

    def test_postprocess_preserves_detected_features_and_uv_targets(self):
        pin=self.d['protectedVertex'];np.testing.assert_array_equal(self.p['position'][pin],self.r['position'][pin])
        r=np.load(ROOT/'refit/attachments.npz');fixed=r['uvBackedVertex'];np.testing.assert_array_equal(self.r['position'][fixed],r['initialBodyRotationPosition'][fixed])
        np.testing.assert_allclose(self.r['position'],r['effectiveTargetAnchor']+r['transportedOffset'],atol=1e-12,rtol=0)

    def test_shape_stays_close_with_original_topology_uvs_and_weights(self):
        prior=np.load('outputs/two-b-surface-postprocess-v1/refit.npz');move=np.linalg.norm(self.p['position']-prior['position'],axis=1)
        self.assertLess(np.percentile(move,95),.3);self.assertLess(move.max(),1.5)
        np.testing.assert_array_equal(self.p['triangles'],prior['triangles']);np.testing.assert_allclose(self.p['weights'],prior['weights'],atol=1e-12)
        np.testing.assert_array_equal(self.p['uv'],self.r['uv']);cloth=np.array([self.a['materialRoles'][str(int(m))]['role']!='skin' for m in self.s['sourceMaterial'][self.s['sourceFace']]])
        np.testing.assert_array_equal(self.p['uv'][cloth],self.s['uv'][cloth])

    def test_each_new_stage_has_no_collapses_or_intersections(self):
        for mesh in [self.s,self.r,self.p]:
            p=mesh['position'];t=mesh['triangles'];self.assertGreater(areas(p[t]).min(),1e-9);self.assertEqual(len(crossing_pairs(p[t],p[t],self_faces=t)),0)

    def test_frozen_reference_artifacts_and_new_input_hashes_match(self):
        for filename in ['two-b-edge-refit-trial.json','two-b-surface-postprocess-trial.json']:
            manifest=json.loads(Path(filename).read_text())
            for artifact in manifest['artifacts'].values():self.assertEqual(digest(artifact['path']),artifact['sha256'],artifact['path'])
        for name in ['bindings/report.json','refit/report.json','postprocess/report.json']:
            for path,sha in json.loads((ROOT/name).read_text())['inputHashes'].items():self.assertEqual(digest(path),sha,path)

if __name__=='__main__':unittest.main()
