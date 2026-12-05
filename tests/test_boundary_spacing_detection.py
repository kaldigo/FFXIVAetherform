import unittest
from unittest.mock import patch
import numpy as np
from garment_boundary_spacing import detect
import compare_af_bases


class BoundarySpacingDetectionTests(unittest.TestCase):
    def test_shared_host_queries_are_reused_without_welding_independent_sheets(self):
        triangle=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        p=np.concatenate([triangle+[0,0,z] for z in [0.,.2,.4]]);t=np.arange(9).reshape(3,3)
        with patch.object(compare_af_bases,'closest_surface',wraps=compare_af_bases.closest_surface) as lookup:
            result=detect(p,t,np.ones(3,bool),face_sheets=np.arange(3))
        self.assertEqual(lookup.call_count,3)
        self.assertGreater(len(result['vertices']),0)
        offset=np.einsum('ni,nij->nj',result['weights'],p[result['vertices']])
        np.testing.assert_array_equal(offset,result['offset'])
        np.testing.assert_allclose(np.linalg.norm(offset,axis=1),np.abs(offset[:,2]),atol=1e-15)
        np.testing.assert_array_equal(t,np.arange(9).reshape(3,3))

    def test_exact_gap_limits_and_a_distant_domain_are_respected(self):
        triangle=np.array([[0.,0,0],[2,0,0],[0,2,0]])
        p=np.concatenate([triangle+[0,0,z] for z in [0.,.5,20.]]);t=np.arange(9).reshape(3,3)
        result=detect(p,t,np.ones(3,bool),face_sheets=np.arange(3))
        self.assertGreater(len(result['vertices']),0);self.assertFalse(np.isin(result['vertices'],[6,7,8]).any())
        np.testing.assert_allclose(np.linalg.norm(result['offset'],axis=1),.5,atol=1e-15)

    def test_a_closed_single_sheet_has_no_independent_spacing_rows(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        t=np.array([[0,1,2],[1,0,3],[2,1,3],[0,2,3]])
        result=detect(p,t,np.ones(4,bool));self.assertEqual(result['vertices'].shape,(0,4))
