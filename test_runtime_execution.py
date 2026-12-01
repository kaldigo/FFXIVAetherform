import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from refit_routing import Analysis,Route,digest
import run_refit


class RuntimeExecutionTests(unittest.TestCase):
    def test_declined_analyzed_job_runs_native_fallback_and_keeps_failure_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source.mdl';source.write_bytes(b'original')
            snapshot=root/'snapshot.json';snapshot.write_text(json.dumps(dict(sourcePath=str(source),sha256=digest(source))))
            request=dict(output=str(root/'out'),pipeline=dict(snapshot=str(snapshot)),legacy=dict(library=str(root)))
            route=Route('runtime','analyzed','analyzed',1,'usable-analysis','revision','')
            def native_fallback(command,**kwargs):
                cfg=json.loads(Path(command[-1]).read_text());Path(cfg['output']).write_bytes(b'fallback')
                Path(cfg['report']).write_text(json.dumps(dict(status='exported-game-model',outputSha256=digest(cfg['output']))))
            with patch.object(run_refit,'plan',return_value=(route,Analysis(True,'usable',construction={}),source,'test',digest(source))),patch('runtime_body.prepare',side_effect=ValueError('unsupported selected body')),patch.object(run_refit.subprocess,'run',side_effect=native_fallback):
                result=run_refit.execute(request)
            self.assertEqual(result['route']['executableSolver'],'legacy')
            self.assertEqual(result['analyzedFailure'],'unsupported selected body')
            self.assertEqual(result['status'],'exported-game-model')
            self.assertEqual(Path(result['finalModel']).read_bytes(),b'fallback')
            self.assertEqual(source.read_bytes(),b'original')

    def test_identical_temporary_native_source_is_accepted_but_changed_bytes_are_not(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);original=root/'original.mdl';temporary=root/'temporary.mdl';snapshot=root/'snapshot.json'
            original.write_bytes(b'same');temporary.write_bytes(b'same');snapshot.write_text(json.dumps(dict(sourcePath=str(original),sha256=digest(original))))
            request=dict(source=str(temporary),model='example',pipeline=dict(snapshot=str(snapshot)))
            self.assertEqual(run_refit.source_info(request)[0],temporary.resolve())
            temporary.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'source bytes'):run_refit.source_info(request)

if __name__=='__main__':unittest.main()
