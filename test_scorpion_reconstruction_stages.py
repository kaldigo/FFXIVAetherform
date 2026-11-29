"""Stage attribution, immutable inputs and controlled Scorpion prior probe."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from diagnose_scorpion_reconstruction import sampling_audit

ROOT=Path('outputs/scorpion-reconstruction-stages-v1')


class SamplingAuditTests(unittest.TestCase):
    def test_constant_normal_field_has_no_sampling_disagreement(self):
        class Field:
            maps=[np.zeros((4,4,2))]
            def sample(self,parent,bary):return np.tile([0.,0,1.],(len(parent),1))
        s=dict(uv=np.array([[[0.,0],[1,0],[0,1]]]),sourceFace=np.array([0]),sourceMaterial=np.array([0]),sourceBarycentric=np.eye(3)[None],normalMapTarget=np.array([[0.,0,1.]]))
        report,data=sampling_audit(s,Field(),np.array([True]))
        self.assertEqual(report['uvTexelAreaPerTriangle']['median'],8.)
        self.assertLess(report['centroidVs16SampleMeanNormalDegrees']['maximum'],1e-5)
        np.testing.assert_allclose(data['meanNormal16'],[[0,0,1]])


@unittest.skipUnless((ROOT/'prior-probe-report.json').exists(),'Local Scorpion diagnosis unavailable')
class ScorpionStageTests(unittest.TestCase):
    def test_current_stages_and_native_lineage_replay(self):
        g=np.load(ROOT/'stages.npz');base=Path('outputs/nine-outfit-current-v1/c0201e6063_top/run');current=np.load(base/'reconstruction/normal-map-reference.npz');coupling=np.load(base/'reconstruction/coupling.npz')
        np.testing.assert_array_equal(g['separated'],current['position'])
        np.testing.assert_array_equal(g['normalIntegrated'],coupling['before'])
        np.testing.assert_array_equal(g['curved'],current['authoredCurveBaseline'])
        replay=np.einsum('fci,fij->fcj',g['sourceBarycentric'],current['sourcePosition'][g['sourceFace']])
        np.testing.assert_allclose(replay,g['linear'][g['triangles']],atol=1e-3,rtol=0)

    def test_shoulder_movement_is_before_the_separation_pass(self):
        r=json.loads((ROOT/'report.json').read_text());stages=r['regions']['rightShoulder']['stages']
        self.assertGreater(stages['curved']['movementFromPreviousMm']['maximum'],5.)
        self.assertGreater(stages['normalIntegrated']['movementFromPreviousMm']['maximum'],11.)
        self.assertLess(stages['separated']['movementFromPreviousMm']['maximum'],1e-4)
        self.assertGreater(stages['normalIntegrated']['movementFromLinearMm']['maximum'],16.)
        for stage in stages.values():self.assertLess(stage['nativeMovementMm']['maximum'],1e-3)

    def test_prior_probe_reproduces_current_solve_and_shows_tradeoff(self):
        r=json.loads((ROOT/'prior-probe-report.json').read_text())
        self.assertLess(r['currentWeightReplayMaximumMm'],1e-5)
        self.assertLess(r['strongerPrior']['movementFromScaffoldMm']['maximum'],.35*r['currentWeight']['movementFromScaffoldMm']['maximum'])
        self.assertGreater(r['strongerPrior']['normalError']['rmsDegrees'],r['currentWeight']['normalError']['rmsDegrees'])

    def test_outline_error_is_distinct_from_interior_vertex_motion(self):
        r=json.loads((ROOT/'report.json').read_text());side=r['shoulderSilhouettes']['side']['normalIntegrated']['symmetricBoundaryDistanceMm']
        self.assertLess(side['maximum'],4.)
        self.assertLess(side['p95'],2.5)

    def test_inputs_unchanged(self):
        for name in ['report.json','prior-probe-report.json','source-analysis-report.json']:
            for path,sha in json.loads((ROOT/name).read_text())['inputHashes'].items():self.assertEqual(digest(path),sha,path)


if __name__=='__main__':unittest.main()
