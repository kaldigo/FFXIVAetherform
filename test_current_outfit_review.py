"""A current review must render new final outputs and expose failed stages."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import garment_pipeline as stages
import review_garment_batch as renderer
import review_current_outfits as review


class CurrentOutfitReviewTests(unittest.TestCase):
    def test_final_routed_mesh_is_rendered_and_old_preview_is_not_used(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);run=folder/'run';run.mkdir();config=folder/'config.json';config.write_text(json.dumps(dict(snapshot='snapshot',assets='assets')))
            (run/'analysis.json').write_text(json.dumps(dict(materialRoles={'0':dict(role='cloth')})))
            t=np.array([[0,1,2]]);p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
            source=dict(sourcePosition=p[t],sourceMaterial=np.array([0]));ref=dict(triangles=t,position=p,sourceFace=np.array([0]))
            final=run/'deformation/mesh.npz';calls=[]
            def load(path):
                name=str(path).replace('\\','/')
                if name.endswith('source-reference.npz'):return source
                if name.endswith('normal-map-reference.npz'):return ref
                self.assertEqual(Path(path),final)
                return dict(position=p+10)
            def raster(tri,*args,**kwargs):
                calls.append(tri.copy());return Image.new('RGB',(500,340)),None,None
            with patch.object(renderer.np,'load',side_effect=load),patch.object(renderer,'GearNormalField'),patch.object(renderer,'raster',side_effect=raster),patch.object(Path,'exists',return_value=True):
                renderer.render_case(dict(folder=str(folder),config=str(config),name='Current fixture',finalMesh=str(final),skipContactRow=True))
            self.assertEqual(len(calls),9)
            for index in [2,5,8]:np.testing.assert_array_equal(calls[index],(p+10)[t])
            self.assertTrue((folder/'shape-comparison.png').is_file())

    def test_failed_current_stage_does_not_substitute_baseline_image(self):
        original=stages.safe_correction
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/'old/run';folder=root/'current';folder.mkdir();(base/'prepared').mkdir(parents=True);(base/'reconstruction').mkdir()
            for name in ['prepared/source-reference.npz','prepared/control.npz','analysis.json','reconstruction/normal-map-reference.npz']:(base/name).write_bytes(b'fixture')
            old=base.parent/'shape-comparison.png';old.write_bytes(b'old render')
            config=folder/'config.json';config.write_text('{}')
            case=dict(base=str(base),folder=str(folder),config=str(config),model='fixture',name='Fixture')
            with patch.object(review.stages,'read_analysis',side_effect=ValueError('fixture reconstruction failure')):
                result=review.run_case(case,{})
            self.assertEqual(result['status'],'failed-current-stage')
            self.assertFalse((folder/'shape-comparison.png').exists())
            self.assertEqual(old.read_bytes(),b'old render')
        self.assertIs(stages.safe_correction,original)

    def test_gallery_keeps_pending_cases_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'case';folder.mkdir();(root/'cases.json').write_text(json.dumps(dict(cases=[dict(folder=str(folder),name='Waiting',model='fixture')])))
            rows=review.gallery(root)
            self.assertEqual(rows[0]['status'],'pending')
            self.assertIn('no old render is substituted',(root/'index.html').read_text())


if __name__=='__main__':unittest.main()
