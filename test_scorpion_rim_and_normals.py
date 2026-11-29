"""Frozen rim lineage and actual normal-map frame conventions."""
import json,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from compare_rebuilt_material_normals import rebuilt_frames,MaterialSampler
from garment_analysis import digest


def fixture(mirrored=False,rg=(.8,.5)):
    p=np.array([[0.,0,0],[1,0,0],[0,1,0]]);t=np.array([[0,1,2]]);uv=np.array([[[0.,0],[1,0],[0,1]]])
    if mirrored:uv[:,:,0]=1-uv[:,:,0]
    s=dict(uv=uv,sourceMaterial=np.array([0]),sourceFace=np.array([0]));field=SimpleNamespace(maps=[np.tile(np.array(rg),(2,2,1))],strength=[1.])
    return p,t,s,field


class MaterialNormalFrameTests(unittest.TestCase):
    def test_original_axis_convention_and_mirrored_uv(self):
        for mirrored in [False,True]:
            p,t,s,f=fixture(mirrored);frames=rebuilt_frames(p,t,s['uv'],np.array([0]),{0:[1.,-1.]});sample=MaterialSampler(s,f,frames).sample(np.array([0]),np.array([[.2,.3,.5]]))
            np.testing.assert_allclose(sample,[[-.6 if mirrored else .6,0,.8]],atol=1e-12)

    def test_neutral_map_retains_geometry_normal(self):
        p,t,s,f=fixture(rg=(.5,.5));frames=rebuilt_frames(p,t,s['uv'],np.array([0]),{0:[1.,-1.]});sample=MaterialSampler(s,f,frames).sample(np.array([0]),np.array([[1/3]*3]));np.testing.assert_allclose(sample,[[0,0,1]],atol=1e-12)

    def test_rebuilt_frame_is_orthonormal_with_tilted_normals(self):
        p,t,s,f=fixture();n=np.tile([0.,.6,.8],(1,3,1));nn,tt,bb=rebuilt_frames(p,t,s['uv'],np.array([0]),{0:[1.,-1.]},n)
        for a in [nn,tt,bb]:np.testing.assert_allclose(np.linalg.norm(a,axis=2),1.,atol=1e-12)
        for a,b in [(nn,tt),(nn,bb),(tt,bb)]:np.testing.assert_allclose(np.sum(a*b,axis=2),0.,atol=1e-12)


@unittest.skipUnless(Path('outputs/scorpion-rim-diagnosis-v1/report.json').exists(),'Local Scorpion rim diagnosis unavailable')
class ScorpionRimResultTests(unittest.TestCase):
    def test_rim_is_original_straight_spans_frozen_at_every_stage(self):
        root=Path('outputs/scorpion-rim-diagnosis-v1');r=json.loads((root/'report.json').read_text())
        self.assertEqual(r['nativeArcSegments'],8);self.assertEqual(r['refinedArcEdgesIncludingCoincidentSheets'],128)
        self.assertTrue(r['allArcVerticesProtectedForNormalIntegration']);self.assertTrue(r['allArcVerticesFixedForSeparation'])
        self.assertGreater(max(r['sourceSegmentTurnAnglesDegrees']),25.)
        for stage in r['stages'].values():
            self.assertEqual(stage['maximumArcVertexMovementMm'],0.)
            self.assertLess(stage['maximumDepartureFromNativeStraightSpansMm'],1e-10)
        for path,sha in r['inputHashes'].items():self.assertEqual(digest(path),sha,path)

    def test_material_frame_source_control_is_close_to_stored_frame(self):
        path=Path('outputs/scorpion-material-normal-check-v1/report.json');r=json.loads(path.read_text());self.assertLess(r['sourceGeometryRebuiltFrameControlDegrees']['p95'],1.5)
        for path,sha in r['inputHashes'].items():self.assertEqual(digest(path),sha,path)


if __name__=='__main__':unittest.main()
