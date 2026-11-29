"""Construction-routing priority, accepted shape replay and no-support regression."""
import json
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
from garment_deformation import classify, route, select_domain
from garment_analysis import digest


CASES = [('ao-dai','c0201e6043_top','ao-dai-supported-skirt-bind-pose-v1'),
         ('etoile','c0201e0694_top','etoile-supported-rear-v1'),
         ('credendum','c0201e0818_top','credendum-supported-rear-v1')]


class ConstructionRoutingTests(unittest.TestCase):
    def test_body_and_skin_override_supported_operation(self):
        body, support = classify(np.array([1,2,32,4,5,6,36,8,0],np.uint16))
        np.testing.assert_array_equal(body,[1,1,1,0,1,1,1,0,0])
        np.testing.assert_array_equal(support,[0,0,0,1,0,0,0,0,0])

    def test_unreviewed_support_is_reported_and_left_exact(self):
        p=np.array([[0.,0,0],[10.,0,0],[0,10.,0]])
        current=p+3
        new,masks,r=route(p,np.array([[0,1,2]]),current,np.zeros(3,bool),np.array([4]),np.array([1]),{})
        np.testing.assert_array_equal(new,current)
        self.assertEqual(r['unresolvedSupportFaces'],1)
        self.assertEqual(r['routedSupportFaces'],0)

    def test_reviewed_domain_without_coverage_fails(self):
        with self.assertRaisesRegex(ValueError,'no eligible'):
            select_domain(np.eye(3),np.array([[0,1,2]]),np.array([False]),np.array([0]),dict(id='panel',sourceRegions=[0]))

    def test_shared_stage_reproduces_accepted_drapes(self):
        for name,model,accepted in CASES:
            with self.subTest(name=name):
                out=Path('outputs/general-construction-routing-v1')/name
                np.testing.assert_allclose(np.load(out/'mesh.npz')['position'],np.load(Path('outputs')/accepted/'mesh.npz')['position'],atol=1e-10,rtol=0)
                report=json.loads((out/'report.json').read_text())
                self.assertGreater(report['routedSupportFaces'],0)
                self.assertEqual(report['protectedMovementMm']['maximum'],0)
                self.assertFalse(report['geometryAccepted'])
                self.assertEqual(report['sourceAnalysis']['unmappedFaces'],0)
                for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)

    def test_two_b_without_support_operations_is_exact_noop(self):
        root=Path('outputs/general-construction-routing-v1/2b')
        old=np.load('outputs/ten-piece-generic-v2/c0201e0649_dwn/run/postprocess/mesh.npz')
        np.testing.assert_array_equal(np.load(root/'mesh.npz')['position'],old['position'])
        r=json.loads((root/'report.json').read_text())
        self.assertEqual(r['supportedFaces'],0)
        self.assertEqual(r['movementMm']['maximum'],0)

    def test_pipeline_reviews_the_routed_mesh(self):
        import run_garment_pipeline as pipeline
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);assets=root/'assets';assets.mkdir();(assets/'materials.json').write_text('[]')
            output=root/'run';config=root/'outfit.json'
            boundary=[dict(id='reviewed-free-rim',kind='free_silhouette',nativeVertices=[0,1,2])]
            config.write_text(json.dumps(dict(output=str(output),assets=str(assets),snapshot='source',densityReference='density',bodyAtlas='atlas',constructionAnalysis='construction',comparisonReference='old',reconstructionBoundaryCurves=boundary)))
            names=['prepare','save_analysis','reconstruct','refit','postprocess','review']
            from contextlib import ExitStack
            with ExitStack() as stack:
                stack.enter_context(patch('garment_construction_controls.construction_controls',return_value=([],[],{})))
                mocks={name:stack.enter_context(patch.object(pipeline,name)) for name in names}
                stack.enter_context(patch.object(pipeline.np,'load',return_value={}))
                stack.enter_context(patch.object(pipeline,'analyze',return_value={'warnings':[]}))
                stack.enter_context(patch.object(pipeline,'read_analysis',return_value={}))
                stack.enter_context(patch.object(pipeline,'bind',return_value=({},{})))
                stack.enter_context(patch.object(pipeline,'digest',return_value='fixture'))
                routing=stack.enter_context(patch.object(pipeline,'deform',return_value=({},dict(unresolvedSupportFaces=0))))
                result=pipeline.run(config)
                self.assertEqual(mocks['save_analysis'].call_args.args[1]['reconstructionBoundaryCurves'],boundary)
                self.assertEqual(Path(result['finalMesh']),output/'deformation/mesh.npz')
                self.assertEqual(mocks['review'].call_args.args[0],output/'deformation/mesh.npz')
                self.assertEqual(result['completedStages'][-2:],['deformation','review'])
                self.assertEqual(routing.call_args.args[1],output/'postprocess/mesh.npz')


if __name__=='__main__':unittest.main()
