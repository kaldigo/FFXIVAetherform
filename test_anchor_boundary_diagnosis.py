import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from diagnose_2b_anchor_boundary import blend_row

ROOT=Path('outputs/2b-anchor-boundary-v1')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires saved anchor-boundary diagnostic')
class AnchorBoundaryDiagnosisTests(unittest.TestCase):
    def test_inputs_and_code_snapshots_preserved(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)
        self.assertFalse(report['productionCodeChanged'])

    def test_lookup_replay_and_mixed_confidence_hit(self):
        report=json.loads((ROOT/'report.json').read_text());data=np.load(ROOT/'lookup-replay.npz');b=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/bindings/bindings.npz')
        np.testing.assert_array_equal(data['replayedUvBackedVertex'],b['uvBackedVertex'])
        self.assertEqual(sum(report['vertexReasonCounts'].values()),len(np.unique(data['cornerVertex'])))
        hits=data['cornerVertex']==1441
        self.assertTrue(np.all(data['sourceFace'][hits]<0));self.assertTrue(np.all(data['bodyFace'][hits]>=0));self.assertFalse(data['ambiguous'][hits].any())
        for i in [1452,1453,3709]:self.assertTrue(b['uvBackedVertex'][i])
        r=report['markedVertices']['1441'];self.assertGreater(r['nearestSourceUv']['texelsAt2048'],5.)
        provenance=r['wrappedTriangleProvenance']
        self.assertEqual(sum(provenance['native']),1);self.assertEqual(sum(provenance['donorGuided']),1);self.assertEqual(sum(provenance['freeWrapped']),1)

    def test_screened_row_reproduces_saved_displacement(self):
        root=Path('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run');s=np.load(root/'reconstruction/normal-map-reference.npz');b=np.load(root/'bindings/bindings.npz')
        row=blend_row(s['position'],s['triangles'],b,1441)
        self.assertLess(row['equationResidualMm'],1e-10)
        self.assertAlmostEqual(row['sourceDataWeightFraction']+row['neighbourWeightFraction'],1.)
        self.assertGreater(row['neighbourWeightFraction'],.95)
        report=json.loads((ROOT/'report.json').read_text());self.assertTrue(report['markedVertexAllIncidentFacesSkin'])
        probe=report['isolatedUvDisplacementProbe'];self.assertGreater(probe['afterTurnDegrees'],probe['beforeTurnDegrees'])

if __name__=='__main__':unittest.main()
