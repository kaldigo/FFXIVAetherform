import json,unittest
from pathlib import Path
import numpy as np
from diagnose_2b_initial_transfer import split_transfer
from garment_analysis import digest

ROOT=Path('outputs/2b-initial-transfer-v1')

class TransferDecompositionTests(unittest.TestCase):
    def fixture(self):
        p=np.array([[0.,0,1],[2,0,2],[0,2,3],[2,2,4]])
        a=p-np.array([.2,.3,1.]);R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
        b=dict(sourceAnchor=a,effectiveTargetAnchor=a@R.T+[5,6,7],targetAnchor=a+[90,80,70],bodyRotation=np.tile(R,(len(p),1,1)),uvBackedVertex=np.array([1,0,1,0],bool))
        return p,b,R

    def test_exact_additive_split_uses_effective_anchors(self):
        p,b,R=self.fixture();v,d=split_transfer(p,b);off=p-b['sourceAnchor']
        np.testing.assert_allclose(v['combined'],p+d['anchorMovement']+d['rotationMovement'])
        np.testing.assert_allclose(v['anchorOnly'],b['effectiveTargetAnchor']+off)
        np.testing.assert_allclose(v['rotationOnly'],b['sourceAnchor']+off@R.T)
        np.testing.assert_allclose(d['anchorSmoothing'],b['effectiveTargetAnchor']-b['targetAnchor'])

    def test_coherent_rigid_transfer_preserves_shape(self):
        p,b,R=self.fixture();v,d=split_transfer(p,b)
        np.testing.assert_allclose(v['combined'],p@R.T+[5,6,7])
        np.testing.assert_allclose(np.linalg.norm(d['sourceOffset'],axis=1),np.linalg.norm(d['transportedOffset'],axis=1))
        np.testing.assert_allclose(np.linalg.norm(v['combined'][1:]-v['combined'][0],axis=1),np.linalg.norm(p[1:]-p[0],axis=1))


@unittest.skipUnless((ROOT/'report.json').exists(),'Requires saved initial-transfer diagnostic')
class SavedTransferDecompositionTests(unittest.TestCase):
    def test_inputs_code_and_saved_initial_reproduction(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)
        self.assertLess(report['savedInitialMaximumReproductionErrorMm'],1e-9)
        original=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/reconstruction/normal-map-reference.npz')
        attachment=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/refit/attachments.npz')
        np.testing.assert_allclose(np.load(ROOT/'combined/mesh.npz')['position'],attachment['initialBodyRotationPosition'],atol=1e-9)
        for name in ['source','anchorOnly','rotationOnly','combined']:
            mesh=np.load(ROOT/name/'mesh.npz')
            for key in ['triangles','uv','weights','boneNames','group','sourceFace','sourceBarycentric']:np.testing.assert_array_equal(mesh[key],original[key])

if __name__=='__main__':unittest.main()
