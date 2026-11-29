"""Check source-addressed evidence and scope of the dimple diagnosis."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from reference_surface import boundary_edges


@unittest.skipUnless(Path('outputs/ao-dai-dimple-control-probes-v1/front-sheet-ring-depths.json').exists(),'Local diagnostic assets unavailable')
class DimpleDiagnosisTests(unittest.TestCase):
    def test_pin_artifacts_begin_during_integration_and_relax_with_interior_controls(self):
        rows=json.loads(Path('outputs/ao-dai-dimple-control-probes-v1/front-sheet-ring-depths.json').read_text())['sites'];self.assertEqual(len(rows),5)
        for r in rows:
            s=r['stages'];self.assertLess(abs(s['scaffold']['anchorRecessBelowRingFitMm']),.01)
            self.assertGreater(abs(s['current']['anchorRecessBelowRingFitMm']),2.)
            self.assertLess(abs(s['relaxed']['anchorRecessBelowRingFitMm']),.7)
            self.assertLess(abs(s['relaxed']['anchorRecessBelowRingFitMm']),.3*abs(s['current']['anchorRecessBelowRingFitMm']))
            self.assertEqual(s['current']['anchorMovementMm'],0.)

    def test_layer_separation_did_not_create_the_five_sites(self):
        base=Path('outputs/nine-outfit-current-v1/c0201e6043_top/run/reconstruction');s=np.load(base/'normal-map-reference.npz');before=np.load(base/'coupling.npz')['before'];sites=json.loads(Path('outputs/ao-dai-dimple-diagnosis-v1/report.json').read_text())['sites'];t=s['triangles'];p=s['position'];centres=p[t].mean(1)
        for site in sites:
            local=np.linalg.norm(centres-site['reconstructionPositionMm'],axis=1)<32;ids=np.unique(t[local]);np.testing.assert_array_equal(p[ids],before[ids])

    def test_isolated_probe_keeps_open_boundaries_exact_and_replays_sites(self):
        root=Path('outputs/ao-dai-dimple-control-probes-v1');s=np.load(root/'probes.npz');boundary=np.unique(np.asarray(boundary_edges(s['triangles']),int)[:,:2]);v=s['baseline']
        for key in ['actual-texture-hard-controls','no-texture-hard-controls','actual-texture-relaxed-native-interior']:np.testing.assert_array_equal(s[key][boundary],v[boundary])
        report=json.loads((root/'report.json').read_text());self.assertLess(max(report['actual-texture-hard-controls']['siteReplayErrorsMm']),.3)

    def test_source_and_working_inputs_unchanged(self):
        report=json.loads(Path('outputs/ao-dai-dimple-diagnosis-v1/report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha,path)


if __name__=='__main__':unittest.main()
