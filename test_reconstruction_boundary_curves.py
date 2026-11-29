"""Normal-guided rim reconstruction must preserve anchors and paired sheets."""
import json,unittest
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from reference_surface import patches,evaluate,unit
from reconstruction_boundary_curves import normal_guided_tangents,apply_boundary_curves
from garment_analysis import digest


class BoundaryCurveTests(unittest.TestCase):
    def test_opposite_sheet_normals_do_not_cancel(self):
        angle=np.linspace(-1.,1.,7);p=np.c_[np.zeros(7),np.cos(angle),np.sin(angle)];n=unit(p)
        a=normal_guided_tangents(p,[[v] for v in n]);b=normal_guided_tangents(p,[[v,-v] for v in n])
        np.testing.assert_allclose(a[1],b[1],atol=1e-12)
        self.assertLess(max(a[2]),.01)

    def test_source_normals_change_curve_angles_while_anchors_stay_exact(self):
        p=np.array([[0.,0,0],[1,1,0],[2,0,0]])
        a=normal_guided_tangents(p,[[[0,0,1]]]*3);b=normal_guided_tangents(p,[[unit(np.array([.3,.2,.93]))]]*3)
        self.assertGreater(np.linalg.norm(a[1]-b[1]),.1)
        curve=CubicHermiteSpline(b[0],p,b[1]);np.testing.assert_allclose(curve(b[0]),p,atol=1e-12)

    def test_curves_are_inserted_into_paired_patches_and_other_edges_stay_exact(self):
        v=np.array([[0.,0,0],[1,0,1],[2,0,0],[1,-1,0]]);v=np.r_[v,v];t=np.array([[0,1,3],[1,2,3],[4,7,5],[5,7,6]]);source=dict(sourcePosition=v[t],sourceNormal=np.tile([0.,1,0],(4,3,1)));controls,_=patches(source['sourcePosition'],source['sourceNormal'],t)
        class Field:
            def sample(self,parent,bary):return np.array([[0.,1 if f<2 else -1,0] for f in parent])
        new,r=apply_boundary_curves(source,v,t,controls,Field(),[dict(id='free',kind='free_silhouette',nativeVertices=[0,1,2])]);self.assertEqual(r['curves'][0]['coincidentBoundaryCopiesPerSpan'],[2,2])
        u=np.linspace(0,1,21);front=evaluate(new,np.zeros(len(u),int),np.c_[1-u,u,np.zeros(len(u))]);back=evaluate(new,np.full(len(u),2),np.c_[1-u,np.zeros(len(u)),u]);np.testing.assert_allclose(front,back,atol=1e-12)
        np.testing.assert_array_equal(new[2,0,1][0],controls[2,0,1][0])
        length=np.sqrt(2.);left=3*(v[1]-new[1,2,0][0])/length;right=3*(new[2,1,0][1]-v[1])/length;np.testing.assert_allclose(left,right,atol=1e-12)
        for key in [(3,0,0),(0,3,0),(0,0,3)]:np.testing.assert_array_equal(new[key],controls[key])

    def test_absent_policy_is_exact_noop(self):
        controls={(3,0,0):np.array([[1.,2,3]])}
        new,r=apply_boundary_curves({},None,None,controls,None,[]);self.assertIs(new,controls);self.assertEqual(r['curves'],[])


@unittest.skipUnless(Path('outputs/scorpion-reconstructed-rim-v1/review-report.json').exists(),'Local reconstructed rim trial unavailable')
class ScorpionReconstructedRimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path('outputs/scorpion-reconstructed-rim-v1');cls.report=json.loads((cls.root/'review-report.json').read_text())

    def test_rim_is_smoothed_during_reconstruction_with_shared_sheet_geometry(self):
        r=self.report;before=r['rim']['previous']['sideViewSegmentTurnDegrees']['maximum'];after=r['rim']['normalGuidedReconstruction']['sideViewSegmentTurnDegrees']['maximum'];self.assertLess(after,5.);self.assertLess(after,.2*before)
        self.assertLess(r['rim']['normalGuidedReconstruction']['maximumCoincidentSheetGapMm'],1e-10)
        self.assertLess(r['curveConditionReplayErrorMm']['maximum'],1e-10)
        boundary=json.loads((self.root/'reconstruction/boundary-reconstruction-report.json').read_text());self.assertIn('Actual source normal map',boundary['curves'][0]['normalGuide'])

    def test_anchors_unselected_regions_and_payload_are_preserved(self):
        r=self.report
        for name in ['nativeVertexMovementMm','outsideSelectedShoulderMovementMm','otherBoundaryMovementMm']:self.assertEqual(r[name]['maximum'],0.)
        self.assertTrue(all(r['payloadUnchanged'].values()))

    def test_no_new_transverse_intersections_or_collapsed_faces(self):
        r=self.report;self.assertEqual(r['newProperCrossingPairs'],[]);self.assertEqual(r['normalGuidedReconstructionIntersectionAudit']['properTransverseCrossings'],0);self.assertGreater(r['minimumAreaMm2'],1e-9)

    def test_inputs_unchanged(self):
        for path,sha in self.report['inputHashes'].items():self.assertEqual(digest(path),sha,path)
        for path,sha in json.loads((self.root/'trial-inputs.json').read_text())['inputHashes'].items():self.assertEqual(digest(path),sha,path)


if __name__=='__main__':unittest.main()
