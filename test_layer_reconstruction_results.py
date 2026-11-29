"""Source clearance, immutable controls and unchanged payload on actual garments."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from audit_garment_batch import array_digest
from reconstruction_layers import gaps

ROOT=Path('outputs/etoile-layered-reconstruction-v4')


@unittest.skipUnless((ROOT/'normal-map-reference.npz').exists(),'Local Etoile layer fixture unavailable')
class LayerResultTests(unittest.TestCase):
    def test_source_witnesses_replay_and_reconstructed_gaps_are_restored(self):
        base=Path('outputs/ten-piece-generic-v2/c0201e0694_top/run')
        s=np.load(ROOT/'normal-map-reference.npz');flat=np.load(base/'prepared/control.npz')['position'];w=dict(np.load(ROOT/'source-witnesses.npz'))
        np.testing.assert_allclose(gaps(flat,s['triangles'],w),w['sourceGapMm'],atol=1e-8,rtol=0)
        self.assertLess((w['sourceGapMm']-gaps(s['position'],s['triangles'],w)).max(),2e-4)
        self.assertGreater(gaps(s['position'],s['triangles'],w).min(),0.)

    def test_native_vertices_and_open_joins_are_exact(self):
        for folder in [ROOT,Path('outputs/two-b-layered-reconstruction-v1')]:
            s=np.load(folder/'normal-map-reference.npz');d=np.load(folder/'coupling.npz')
            np.testing.assert_array_equal(s['position'][d['fixedVertex']],d['before'][d['fixedVertex']])
            self.assertTrue(d['fixedVertex'][s['fixedNativeVertex']].all())
            self.assertTrue(d['fixedVertex'][s['fixedProfileVertex']].all())
            r=json.loads((folder/'layer-report.json').read_text())
            self.assertEqual(r['reversedAgainstCandidate'],0)
            self.assertGreater(r['minimumAreaMm2'],1e-9)

    def test_payload_and_inputs_unchanged(self):
        original=Path('outputs/ten-piece-generic-v2/c0201e0694_top/run/reconstruction/normal-map-reference.npz')
        for key in ['triangles','uv','weights','boneNames','sourceFace','sourceBarycentric','normalMapTarget']:
            self.assertEqual(array_digest(original,key),array_digest(ROOT/'normal-map-reference.npz',key),key)
        for path,sha in json.loads((ROOT/'report.json').read_text())['inputHashes'].items():self.assertEqual(digest(path),sha,path)

    def test_shoulder_crossings_are_only_the_original_contacts(self):
        r=json.loads((ROOT/'remaining-contact-audit.json').read_text())
        for side,a in r.items():
            self.assertEqual(a['newPairs'],[],side)
            self.assertEqual(a['originalPairs'],a['correctedPairs'])
            self.assertGreater(a['removedReconstructionPairs'],1900)
            # The remaining signed-distance flag uses a boundary-edge foot,
            # not an interior skin point. It has no corresponding new crossing.
            self.assertEqual(len(a['negativeSamples']),1)
            self.assertLess(min(a['negativeSamples'][0]['bary']),1e-8)

    def test_normal_fit_is_retained_while_coupling_layers(self):
        r=json.loads((ROOT/'layer-report.json').read_text())
        self.assertLess(r['normalErrorAfter']['rmsDegrees']-r['normalErrorBefore']['rmsDegrees'],.3)
        self.assertLess(r['clothMovementMm']['p95'],.01)


if __name__=='__main__':unittest.main()
