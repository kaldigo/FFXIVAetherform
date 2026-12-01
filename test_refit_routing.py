import gzip,json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from refit_routing import Analysis,digest,inspect_analysis,publish_analysis,select_route
from bake_runtime_correspondence import encode


class RoutingTests(unittest.TestCase):
    def test_missing_analysis_uses_existing_solver(self):
        r=select_route('runtime',Analysis(False,'missing-analysis'))
        self.assertEqual((r.requestedSolver,r.executableSolver,r.density),('legacy','legacy',None))

    def test_ready_runtime_is_exactly_one_x(self):
        r=select_route('runtime',Analysis(True,'usable-analysis','revision'),native_export=True,movement=True)
        self.assertEqual((r.requestedSolver,r.executableSolver,r.density),('analyzed','analyzed',1))

    def test_preview_cannot_be_installed_as_runtime(self):
        r=select_route('runtime',Analysis(True,'usable-analysis'))
        self.assertEqual(r.requestedSolver,'analyzed');self.assertEqual(r.executableSolver,'legacy')
        self.assertIn('native-export',r.readinessReason);self.assertIn('movement-validation',r.readinessReason)

    def test_runtime_cannot_request_higher_density(self):
        for factor in (2,4):
            with self.assertRaises(ValueError):select_route('runtime',Analysis(True,'usable-analysis'),factor,True,True)

    def test_high_res_custom_requires_analysis(self):
        for factor in (2,4):
            with self.assertRaises(ValueError):select_route('custom',Analysis(False,'missing-analysis'),factor)
            r=select_route('custom',Analysis(True,'usable-analysis'),factor)
            self.assertEqual((r.executableSolver,r.density),('analyzed',factor))

    def test_density_and_mode_validation(self):
        for factor in (0,3,8,True,1.5):
            with self.assertRaises(ValueError):select_route('custom',Analysis(True,'usable-analysis'),factor)
        with self.assertRaises(ValueError):select_route('automatic',Analysis(False,'missing-analysis'))

    def fixture(self,root):
        compiled=root/'compiled';compiled.mkdir();dense=root/'model-dense-input.npz';source=root/'source.mdl';source.write_bytes(b'source');sha=digest(source)
        parts=root/'parts.json';parts.write_text(json.dumps(dict(parts=[dict(id=7,role='hanging panel')])))
        np.savez(dense,t=np.zeros((2,3,3)),ids=[7,8])
        np.savez(compiled/'working.npz',factWorkingCell=[0,1],factWorkingBary=np.array([np.eye(3),np.eye(3)]),operations=np.array([4,32],dtype=np.uint16))
        np.savez(compiled/'facts.npz',data=[1]);(compiled/'source-relationships.json').write_text('{}')
        summary=dict(model='model',sourceHash=sha,inputHashes={str(dense):digest(dense),str(source):sha},program=dict(sourceCompilationReady=True,placementReview=0))
        (compiled/'summary.json').write_text(json.dumps(summary));bundle=root/'bundle.json'
        spec=dict(compiled=str(compiled),parts=str(parts));return spec,bundle,sha

    def test_sealed_complete_analysis_is_usable(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,bundle,sha=self.fixture(Path(directory));publish_analysis(spec,'model',sha,bundle)
            result=inspect_analysis(bundle,'model',sha)
            self.assertTrue(result.usable);self.assertEqual(result.revision,digest(bundle))

    def test_changed_model_and_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,bundle,sha=self.fixture(Path(directory));publish_analysis(spec,'model',sha,bundle)
            self.assertEqual(inspect_analysis(bundle,'other',sha).reason,'analysis-model-mismatch')
            self.assertEqual(inspect_analysis(bundle,'model','0'*64).reason,'analysis-source-mismatch')

    def test_changed_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,bundle,sha=self.fixture(Path(directory));publish_analysis(spec,'model',sha,bundle)
            (Path(spec['compiled'])/'working.npz').write_bytes(b'changed')
            self.assertEqual(inspect_analysis(bundle,'model',sha).reason,'analysis-payload-changed')

    def test_consumed_files_must_be_the_sealed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,bundle,sha=self.fixture(Path(directory));publish_analysis(spec,'model',sha,bundle)
            data=json.loads(bundle.read_text());data['constructionSource']['compiled']=str(Path(directory)/'different');bundle.write_text(json.dumps(data))
            self.assertEqual(inspect_analysis(bundle,'model',sha).reason,'analysis-payload-address-mismatch')

    def test_missing_roles_or_unreviewed_construction_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as directory:
            spec,bundle,sha=self.fixture(Path(directory));Path(spec['parts']).write_text('{"parts":[]}')
            with self.assertRaisesRegex(ValueError,'cloth regions'):publish_analysis(spec,'model',sha,bundle)
            summary=Path(spec['compiled'])/'summary.json';data=json.loads(summary.read_text());data['program']['placementReview']=1;summary.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'requires review'):publish_analysis(spec,'model',sha,bundle)

    def test_invalid_files_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'bad.json';p.write_text('{')
            a=inspect_analysis(p,'model','0'*64);self.assertFalse(a.usable);self.assertEqual(select_route('runtime',a).executableSolver,'legacy')
            p.write_text('[]');self.assertFalse(inspect_analysis(p,'model','0'*64).usable)

    def test_binary_consumer_layout(self):
        rest=np.array([[0.,0,0],[1,0,0],[0,1,0]]);tri=np.array([[0,1,2]]);host=np.zeros(3,int);bary=np.eye(3);residual=np.array([[.001,.002,.003]]*3)
        payload=gzip.decompress(encode(rest,tri,host,bary,residual,1,0))
        self.assertEqual(struct.unpack('<4s4i',payload[:20]),(b'AFW2',3,1,1,0));offset=20
        for expected,dtype in [(rest,'<f8'),(tri,'<i4'),(host,'<i4'),(bary,'<f4'),(residual,'<f4')]:
            size=np.asarray(expected,dtype).nbytes;actual=np.frombuffer(payload[offset:offset+size],dtype).reshape(expected.shape)
            np.testing.assert_allclose(actual,expected,atol=1e-9);offset+=size
        self.assertEqual(offset,len(payload))
        size=gzip.decompress(encode(rest,tri,host,bary,residual,1,0,True));self.assertEqual(struct.unpack('<4s3i',size[:16]),(b'AFS1',3,1,0))


if __name__=='__main__':unittest.main()
