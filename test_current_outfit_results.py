"""The versioned nine-outfit review must prove its recorded fresh stages."""
import json,unittest,subprocess,hashlib
from pathlib import Path
import numpy as np
from garment_analysis import digest
from review_contact_lineage import summarize

ROOT=Path('outputs/nine-outfit-current-v1')
CORE=['garment_pipeline.py','garment_binding.py','garment_analysis.py','garment_topology.py','reconstruction_layers.py','garment_deformation.py','supported_panel_guide.py','review_garment_batch.py']


class ContactLineageTests(unittest.TestCase):
    def test_refinement_contact_changes_do_not_invent_new_native_regions(self):
        parent=np.array([0,0,1,1,2])
        report=summarize(parent,dict(original=np.array([[0,2]]),reconstruction=np.array([[1,3]]),currentRefit=np.array([[1,4]])))
        self.assertEqual(report['reconstruction']['newNativeContactPairs'],0)
        self.assertEqual(report['currentRefit']['nativeClothFacesOutsideOriginalContacts'],[2])


@unittest.skipUnless((ROOT/'batch-report.json').exists(),'Current local outfit review unavailable')
class CurrentOutfitResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.rows=json.loads((ROOT/'batch-report.json').read_text())

    def test_all_nine_attempted_with_recorded_geometry_modules(self):
        self.assertEqual(len(self.rows),9)
        self.assertEqual(sum(r['status']=='current-preview-complete' for r in self.rows),8)
        # This is an immutable review snapshot, not a demand that future engine
        # changes silently relabel old renders as current. Verify the recorded
        # implementation at its published review revision.
        version='9096d82';code={name:hashlib.sha256(subprocess.run(['git','show',version+':'+name],check=True,capture_output=True).stdout).hexdigest() for name in CORE}
        for row in self.rows:
            manifest=json.loads((Path(row['folder'])/'run/run.json').read_text())
            for name in CORE:self.assertEqual(code[name],manifest['codeHashes'][name],(row['model'],name))
            for path,sha in manifest['inputHashes'].items():self.assertEqual(digest(path),sha,path)

    def test_fresh_binding_refit_and_final_render_provenance(self):
        for row in self.rows:
            if row['status']!='current-preview-complete':continue
            root=Path(row['folder'])/'run';manifest=json.loads((root/'run.json').read_text())
            required=['current-layer-reconstruction','fresh-bindings','fresh-refit','fresh-postprocess','geometry-review','fresh-render']
            self.assertTrue(set(required).issubset(manifest['completedStages']))
            self.assertFalse(manifest['geometryAccepted'])
            for stage in ['bindings','refit','postprocess']:
                report=json.loads((root/stage/'report.json').read_text())
                self.assertIn(str(root/'reconstruction/normal-map-reference.npz'),report['inputHashes'])
                for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha,path)
            if row.get('construction'):
                self.assertIn('current-support-deformation',manifest['completedStages'])
                self.assertEqual(Path(row['finalMesh']),root/'deformation/mesh.npz')
            self.assertTrue((Path(row['folder'])/'shape-comparison.png').is_file())

    def test_native_controls_clearance_and_uv_attachments_are_preserved(self):
        for row in self.rows:
            if row['status']!='current-preview-complete':continue
            root=Path(row['folder'])/'run';g=np.load(root/'reconstruction/normal-map-reference.npz');report=json.loads((root/'reconstruction/layer-report.json').read_text())
            if (root/'reconstruction/coupling.npz').exists():
                d=np.load(root/'reconstruction/coupling.npz');fixed=d['fixedVertex'];np.testing.assert_array_equal(g['position'][fixed],d['before'][fixed])
                self.assertLessEqual(report['maximumClearanceDeficitMm'],2e-4)
            self.assertEqual(row['geometryReview']['uvAttachmentMaximumDriftMm'],0.)
            self.assertEqual(row['geometryReview']['currentRefit']['collapsedTriangles'],0)

    def test_stopped_coatee_has_diagnostics_instead_of_an_old_refit(self):
        row=next(r for r in self.rows if r['model']=='c0201e0038_top');root=Path(row['folder'])/'run'
        self.assertEqual(row['status'],'failed-current-stage')
        self.assertFalse((root/'refit/mesh.npz').exists())
        self.assertFalse((root.parent/'shape-comparison.png').exists())
        self.assertTrue((root.parent/'rejected-current-reconstruction.png').exists())
        orientation=json.loads((root/'orientation-reference-audit.json').read_text());crossings=json.loads((root/'flagged-triangle-intersection-audit.json').read_text())
        self.assertEqual(orientation['flaggedComparedWithIncoming'],52)
        self.assertEqual(orientation['flaggedNewOpposedToNative'],0)
        self.assertEqual(crossings['newVsIncoming'],[])
        self.assertEqual(crossings['newVsOriginal'],[])


if __name__=='__main__':unittest.main()
