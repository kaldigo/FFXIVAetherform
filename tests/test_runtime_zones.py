"""The packaged zone path must reach native export, or decline explicitly."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from refit_routing import Analysis,Route,digest,inspect_analysis
import run_refit

class ZoneRuntime(unittest.TestCase):
    def test_source_receipt_rejects_changed_materials_and_wrong_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);snapshot=p/'snapshot.json';snapshot.write_text(json.dumps(dict(sha256='a'*64)))
            materials=p/'materials.json';materials.write_text('[]');body=p/'body.gz';body.write_bytes(b'reference')
            receipt=p/'receipt.json';data=dict(schema=1,kind='af-zone-source-bundle-v1',model='gear',sourceSha256='a'*64,sourceCompilationReady=True,
                files={k:dict(path=v.name,sha256=digest(v)) for k,v in dict(snapshot=snapshot,materials=materials,bodyReference=body).items()})
            receipt.write_text(json.dumps(data))
            self.assertTrue(inspect_analysis(receipt,'gear','a'*64).usable)
            self.assertFalse(inspect_analysis(receipt,'gear','b'*64).usable)
            materials.write_text('[{}]');self.assertEqual(inspect_analysis(receipt,'gear','a'*64).reason,'analysis-payload-changed')

    def execute(self,root,fail=False):
        source=root/'gear.mdl';source.write_bytes(b'native')
        snapshot=root/'snapshot.json';snapshot.write_text(json.dumps(dict(sourcePath=str(source),sha256=digest(source))))
        assets=root/'materials';assets.mkdir();(assets/'materials.json').write_text('[]')
        request=dict(nativeParent=True,output=str(root/'out'),pipeline=dict(snapshot=str(snapshot),assets=str(assets),zoneBodyReference='body.gz'),legacy=dict(targets={'_top':'selected-medium.mdl'}))
        route=Route('runtime','analyzed','analyzed',1,'usable-source-zone-analysis','receipt','')
        def zones(cfg,case):
            self.assertEqual(cfg['nativeMeshMode'],'preserve-1x')
            self.assertEqual(json.loads(Path(cfg['snapshot']).read_text())['sourcePath'],str(source))
            self.assertEqual((Path(cfg['snapshot']).parent/'materials/materials.json').read_text(),'[]')
            if fail:raise ValueError('source-frame-triangle-reversal')
            (case/'result.json').write_text(json.dumps(dict(status='zone-runtime-candidate')))
            return dict(bodyBinding={})
        with patch.object(run_refit,'plan',return_value=(route,Analysis(True,'usable',construction={}),source,'gear',digest(source))), \
             patch('runtime_solver.bootstrap'), \
             patch('runtime_body.prepare',side_effect=lambda cfg,legacy,out:cfg) as body, \
             patch('runtime_zones.run',side_effect=zones) as solver, \
             patch('prepare_native_export.prepare',return_value=root/'payload.json') as export, \
             patch.object(run_refit.subprocess,'run',side_effect=AssertionError('Old pipeline must not run')):
            result=run_refit.execute(request)
            solver.assert_called_once();self.assertEqual(body.call_args.args[1]['targets'],request['legacy']['targets'])
            if fail:export.assert_not_called()
            else:export.assert_called_once()
        self.assertEqual(source.read_bytes(),b'native');return result

    def test_selected_body_zone_fit_reaches_parent_native_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            r=self.execute(Path(folder));self.assertEqual(r['status'],'native-export-payload');self.assertEqual(r['geometryMethod'],'source-zones-neutral-1x')

    def test_failed_zone_acceptance_cannot_masquerade_as_new_native_output(self):
        with tempfile.TemporaryDirectory() as folder:
            r=self.execute(Path(folder),True);self.assertEqual(r['status'],'failed');self.assertFalse(r['oldSolverUsed']);self.assertIn('source-frame',r['analyzedFailure']);self.assertEqual(r['route']['executableSolver'],'analyzed')

    def test_unknown_source_always_plans_fresh_analysis_without_a_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=p/'unknown.mdl';source.write_bytes(b'new gear')
            snapshot=p/'snapshot.json';snapshot.write_text(json.dumps(dict(sourcePath=str(source),sha256=digest(source))))
            request=dict(model='c0201e9999_top',source=str(source),pipeline=dict(snapshot=str(snapshot),zoneBodyReference='body.gz'))
            route,analysis,*_=run_refit.plan(request)
            self.assertEqual(route.executableSolver,'analyzed');self.assertEqual(analysis.reason,'runtime-source-analysis')
            request['analysis']=str(p/'does-not-exist.json')
            self.assertEqual(run_refit.plan(request)[0].executableSolver,'analyzed')
            with patch.object(run_refit,'ANALYZED_NATIVE_EXPORT',False):
                with self.assertRaisesRegex(ValueError,'no old solver'):run_refit.plan(request)

if __name__=='__main__':unittest.main()
