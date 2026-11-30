"""Saved full Etoile replay checks, including downstream constraint survival."""
import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest
from garment_transfer_clearance import unpack
from reconstruction_layers import gaps

ROOT=Path('outputs/etoile-constrained-transfer-v2')


@unittest.skipUnless((ROOT/'result.json').exists(),'Requires saved Etoile replay')
class TransferClearanceResultTests(unittest.TestCase):
    def test_previous_resources_and_payload_are_unchanged(self):
        r=json.loads((ROOT/'result.json').read_text())
        for path,sha in r['inputHashes'].items():self.assertEqual(digest(path),sha)
        self.assertTrue(all(r['payloadUnchanged'].values()))
        self.assertEqual(r['maximumUvAttachmentChangeMm'],0.)

    def test_clearance_survives_every_downstream_phase(self):
        root=ROOT/'run';a=np.load(root/'refit/attachments.npz');w,_,_=unpack(a);t=np.load(root/'refit/mesh.npz')['triangles']
        phases=[a['constrainedBodyRotationPosition']]+[np.load(root/name/'mesh.npz')['position'] for name in ['refit','postprocess','deformation']]
        for p in phases:self.assertLessEqual(float((w['sourceGapMm']-gaps(p,t,w)).max()),2e-4)
        analysis=json.loads((root/'analysis.json').read_text());skin=np.unique(t[analysis['skinFace']])
        for p in phases[2:]:np.testing.assert_array_equal(p[skin],phases[1][skin])

    def test_new_skin_contacts_removed_without_new_reversals(self):
        r=json.loads((ROOT/'result.json').read_text());g=json.loads((ROOT/'geometry-audit.json').read_text())
        self.assertGreater(r['contacts']['previous']['maximumInteriorDepthMm'],2.)
        self.assertEqual(r['contacts']['constrained']['samplesBehindOver01Mm'],0)
        self.assertEqual(g['newNativePairCountOutsideOriginal'],0)
        previous=np.load('outputs/ten-neutral-mapped-v1/c0201e0694_top/run/deformation/mesh.npz');new=np.load(ROOT/'run/deformation/mesh.npz');t=new['triangles']
        cross=lambda p:np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        self.assertTrue(np.all(np.sum(cross(previous['position'])*cross(new['position']),axis=1)>0))

    def test_shape_smoothing_retained_and_render_uses_original_maps(self):
        g=json.loads((ROOT/'geometry-audit.json').read_text());energy=g['smoothingEnergyOfInitialCorrection']
        self.assertLess(energy['constrainedInitial'],energy['unsmoothed']*.1)
        r=json.loads((ROOT/'normal-map-render.json').read_text());self.assertTrue(r['allColumnsNormalMapped'])
        self.assertGreater(max(r['sourceNormalMapStrengths']),0)

    def test_snapshot_and_metadata_replay_match_saved_outputs(self):
        r=json.loads((ROOT/'result.json').read_text())
        for name,sha in r['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)
        replay=r['deformationMetadataReplay'];self.assertTrue(replay['meshArraysVerifiedIdentical'])
        old=np.load(ROOT/'run/deformation/mesh.npz');new=np.load(ROOT/'deformation-report-verification/mesh.npz')
        for key in old.files:np.testing.assert_array_equal(new[key],old[key])
        meta=np.load(ROOT/'deformation-report-verification/construction.npz');incoming=np.load(ROOT/'run/postprocess/mesh.npz')
        np.testing.assert_allclose(meta['movementMm'],np.linalg.norm(new['position']-incoming['position'],axis=1),atol=1e-12)


if __name__=='__main__':unittest.main()
