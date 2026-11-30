import json,unittest
from pathlib import Path
import numpy as np
from garment_analysis import digest

ROOT=Path('outputs/2b-correspondence-transition-v6')

@unittest.skipUnless((ROOT/'report.json').exists(),'Requires donor-aware correspondence trial')
class DonorCorrespondenceResultTests(unittest.TestCase):
    def test_original_resources_and_code_snapshots(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)

    def test_marked_point_replays_actual_saved_viera_donor(self):
        import build_hybrid_uv_map as hybrid
        from donor_surface_lookup import DonorLookup
        from build_hybrid_uv_map import locate
        donor=DonorLookup(np.load(hybrid.VF));q=np.array([[.775146484375,.51806640625]])
        _,raw=locate(donor.source['viera_legs_uv'],q,donor.source['viera_legs_p']);p,found,_=donor.sample('viera_legs',q)
        self.assertTrue(raw[0]);self.assertTrue(found[0]);source,face,_,_=donor.bind('viera_legs',p)
        self.assertFalse(donor.native[face].any())
        saved=np.load(ROOT/'donor-source-evidence.npz');self.assertTrue(saved['known'][1441]);self.assertEqual(saved['owner'][1441],'viera_legs')
        np.testing.assert_allclose(saved['sourcePoint'][1441],source[0],atol=1e-10)

    def test_native_bindings_and_direct_donor_source_samples_exact(self):
        before=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/bindings/bindings.npz');after=np.load(ROOT/'candidate-bindings.npz');evidence=np.load(ROOT/'donor-source-evidence.npz');s=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/reconstruction/normal-map-reference.npz');fixed=before['uvBackedVertex'].astype(bool)
        for key in ['sourceAnchor','targetAnchor','effectiveTargetAnchor','bodyRotation','bodyFace','bodyBary','sourceFace','sourceBary','uvBackedVertex']:np.testing.assert_array_equal(after[key][fixed],before[key][fixed])
        np.testing.assert_array_equal(after['uv'][fixed[s['triangles']]],before['uv'][fixed[s['triangles']]])
        used=after['donorSourceGuidedVertex'];self.assertGreater(used.sum(),1300)
        np.testing.assert_array_equal(after['sourceAnchor'][used],evidence['sourcePoint'][used])
        np.testing.assert_allclose(np.linalg.det(after['bodyRotation']),1.,atol=1e-8)
        offset=s['position']-after['sourceAnchor'];carried=np.einsum('nij,nj->ni',after['bodyRotation'],offset)
        np.testing.assert_allclose(np.linalg.norm(offset,axis=1),np.linalg.norm(carried,axis=1),atol=1e-8)

    def test_failed_shape_trial_is_not_reported_as_success(self):
        report=json.loads((ROOT/'report.json').read_text());self.assertFalse(report['adoptedAsDefault'])
        candidate=report['initial']['candidate'];control=report['initial']['old']
        self.assertGreater(candidate['newReversedAgainstComparison'],0)
        self.assertGreater(candidate['markedEdgeTurnDegrees'],control['markedEdgeTurnDegrees'])
        self.assertTrue(report['stages']['candidate']['stopped'])
        for name in ['control','candidate']:
            original=np.load('outputs/ten-neutral-mapped-v1/c0201e0649_dwn/run/deformation/mesh.npz');mesh=np.load(ROOT/name/'deformation/mesh.npz' if name=='control' else ROOT/'new-initial/mesh.npz')
            for key in ['triangles','weights','boneNames','group','sourceFace','sourceBarycentric']:np.testing.assert_array_equal(mesh[key],original[key])

if __name__=='__main__':unittest.main()
