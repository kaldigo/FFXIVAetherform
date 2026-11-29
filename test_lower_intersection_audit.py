"""Distinguish seam contact from real crossing without changing the candidate."""
import json,unittest
import numpy as np
import inspect_lower_intersections as a

class IntersectionExtentTests(unittest.TestCase):
    def setUp(self):self.triangle=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])

    def test_coincident_endpoint_is_contact(self):
        other=np.array([[0.,0.,0.],[-1.,0.,1.],[0.,-1.,1.]])
        self.assertEqual(a.intersection(self.triangle,other)['kind'],'point_contact')

    def test_common_geometric_edge_is_contact_even_with_distinct_ids(self):
        other=np.array([[0.,0.,0.],[2.,0.,0.],[0.,-2.,1.]])
        result=a.intersection(self.triangle,other)
        self.assertEqual(result['kind'],'edge_contact');self.assertAlmostEqual(result['lengthMm'],2.)
        self.assertAlmostEqual(result['maximumInteriorDepthMm'],0.)

    def test_interior_crossing_has_measurable_depth(self):
        other=np.array([[.5,.5,-1.],[.5,.5,1.],[1.,.5,0.]])
        result=a.intersection(self.triangle,other)
        self.assertEqual(result['kind'],'interior_crossing');self.assertGreater(result['maximumInteriorDepthMm'],.1)

    def test_coplanar_area_overlap_is_not_edge_contact(self):
        other=self.triangle+[.2,.2,0.];result=a.intersection(self.triangle,other)
        self.assertEqual(result['kind'],'coplanar_area_overlap');self.assertGreater(result['areaMm2'],1.)

@unittest.skipUnless((a.OUT/'report.json').exists(),'Local lower intersection audit absent')
class LowerAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.report=json.loads((a.OUT/'report.json').read_text())

    def test_all_flags_are_join_neighbours_with_submicron_source_separation(self):
        r=self.report;self.assertEqual(r['pairs'],341);self.assertEqual(r['pairsWithDonorVertices'],0)
        self.assertEqual(r['regions'],dict(left_knee_join=158,right_knee_join=167,waist_join=16))
        self.assertLess(r['closestSourceDistanceMm']['maximum'],.000121)

    def test_positive_extent_overlaps_are_tiny_knee_seam_aliases(self):
        r=self.report;self.assertEqual(r['classifications']['point_contact']+r['classifications']['edge_contact'],323)
        self.assertEqual(r['positiveExtentSeamOverlaps'],18);self.assertLess(r['maximumInteriorDepthMm'],.0002)
        for row in r['rows']:
            if row['intersection']['kind']in ['interior_crossing','edge_into_face']:
                self.assertIn('knee_join',row['region']);self.assertEqual(row['nativeVertexCount'],6)
                self.assertLess(row['closestAlignedUvDistance'],3e-7)

    def test_mapping_and_accepted_inputs_are_unchanged(self):
        for path,value in self.report['inputHashes'].items():self.assertEqual(a.h.sha(path),value,path)

if __name__=='__main__':unittest.main()
