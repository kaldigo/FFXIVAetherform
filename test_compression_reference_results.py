import unittest,json
from pathlib import Path
import numpy as np
from garment_analysis import digest
from reference_surface import unit

ROOT=Path('outputs/2b-compression-reference-v6')


@unittest.skipUnless((ROOT/'report.json').exists(),'Requires corrected 2B reference trial')
class CompressionReferenceResultTests(unittest.TestCase):
    def test_old_resources_payload_and_uv_addresses_are_intact(self):
        report=json.loads((ROOT/'report.json').read_text())
        for path,sha in report['inputHashes'].items():self.assertEqual(digest(path),sha)
        for name,sha in report['codeHashes'].items():self.assertEqual(digest(ROOT/'code'/name),sha)
        original=np.load('outputs/2b-body-field-v6/mls/bindings.npz')
        for mode in ['geometric','authored']:
            self.assertTrue(all(report['cases'][mode]['payloadUnchanged'].values()))
            b=np.load(ROOT/mode/'bindings.npz')
            for key in ['sourceAnchor','sourceFace','sourceBary','bodyFace','bodyBary','bodyRotation','uv','uvBackedVertex']:
                np.testing.assert_array_equal(b[key],original[key])

    def test_marked_false_crease_is_reduced_in_reference_and_mesh(self):
        oldroot=Path('outputs/2b-surface-reference-unlimited-v1/authored');f=np.array([1713,1927]);t=np.load(ROOT/'authored/mesh.npz')['triangles']
        def angle(n):return float(np.degrees(np.arccos(np.clip(n[f[0]]@n[f[1]],-1,1))))
        def geometric(p):return unit(np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]))
        old=np.load(oldroot/'mesh.npz')['position'];new=np.load(ROOT/'authored/mesh.npz')['position']
        self.assertLess(angle(geometric(new)),angle(geometric(old))*.3)
        oldref=np.load(oldroot/'reference.npz');newref=np.load(ROOT/'authored/reference.npz')
        self.assertLess(angle(newref['faceGoalNormal']),angle(oldref['faceGoalNormal'])*.25)

    def test_full_fit_keeps_interfaces_and_has_no_new_contact_or_reversal(self):
        before=np.load('outputs/2b-body-field-v6/mls/deformation/mesh.npz')['position']
        for mode in ['geometric','authored']:
            report=json.loads((ROOT/mode/'report.json').read_text());data=np.load(ROOT/mode/'fit.npz');after=np.load(ROOT/mode/'mesh.npz')['position']
            self.assertIsNone(report['movementCapMm']);self.assertEqual(report['acceptedFraction'],1.)
            self.assertEqual(report['skinClothContactPairs'],0);self.assertEqual(report['newReversedTriangles'],0)
            np.testing.assert_array_equal(after[data['protectedVertex']],before[data['protectedVertex']])
            self.assertEqual(report['maximumClothingChangeMm'],0.)
            self.assertLess(report['normalReferenceErrorAfter']['rmsDegrees'],report['normalReferenceErrorBefore']['rmsDegrees'])
            self.assertLess(report['bodyRelativeHeightRmsAfterMm'],report['bodyRelativeHeightRmsBeforeMm'])


if __name__=='__main__':unittest.main()
