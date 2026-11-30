import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from reference_surface import patches,evaluate

ROOT=Path('outputs/2b-uv-estimate-transition-v2')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires two-level estimate audit')
class UvEstimateTransitionTests(unittest.TestCase):
    def test_resources_and_snapshots_preserved(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)

    def test_source_uv_observations_are_distinct_from_map_confidence(self):
        report=json.loads((ROOT/'report.json').read_text());d=np.load(ROOT/'coverage-levels.npz')
        self.assertTrue(report['markedFacesAllGearUvObserved']);self.assertTrue(d['gearUvObserved'][1441]);self.assertFalse(d['gearEstimated'][1441])
        self.assertGreater(d['afEstimatedCornerBaryWeight'][1441],.33)
        self.assertTrue(d['nativeSourceUvWithEstimatedMapCorner'][3709]);self.assertEqual(report['sourceNativeUvPinsUsingEstimatedMapCorner'],36)
        probe=report['estimatedGearOnlyProbe'];self.assertEqual(probe['beforeMarkedTurnDegrees'],probe['afterMarkedTurnDegrees'])

    def test_same_triangle_address_difference_reproduces(self):
        report=json.loads((ROOT/'report.json').read_text());atlas=np.load('outputs/generic-body-atlas-v1/atlas.npz');face=report['wrappedSourceTriangle'];a=np.array(report['uvSelectedBary']);b=np.array(report['projectedDonorBary'])
        self.assertGreaterEqual(b.min(),0.);self.assertAlmostEqual(float(b.sum()),1.)
        source=atlas['mappedPosition'][atlas['bodyTriangles'][face]];donor=np.array(report['donorSourcePoint'])
        self.assertLess(np.linalg.norm(b@source-donor),.05);self.assertGreater(np.linalg.norm(a@source-donor),2.4)
        control,_=patches(atlas['targetPosition'][atlas['bodyTriangles']],atlas['targetNormal'],atlas['bodyTriangles'])
        q=evaluate(control,np.array([face,face]),np.array([a,b]));self.assertAlmostEqual(float(np.linalg.norm(q[0]-q[1])),report['afTargetAddressDifferenceMm'])

if __name__=='__main__':unittest.main()
