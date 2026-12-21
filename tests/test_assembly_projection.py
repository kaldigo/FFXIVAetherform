"""Regression coverage for skin-anchored layer corrections."""
from types import SimpleNamespace
import unittest
import numpy as np
from v4_local_contact import assembly_projection


class AssemblyProjectionTests(unittest.TestCase):
    def test_seam_alias_skin_anchor_and_waist(self):
        owner = np.arange(6)
        alias = np.r_[owner, 1]
        source = dict(triangles=np.array([[0, 4, 5]]), assemblySpacing=(
            np.array([[0, 6, 2, 3], [0, 1, 2, 3]]),
            np.array([[.5, .5, -.5, -.5]] * 2)))
        P = assembly_projection(source, (owner, alias, None), np.array([True]),
                                dict(waist=SimpleNamespace(ids=[3])))
        step = np.zeros((6, 3))
        step[1, 0] = 2.
        corrected = P @ step
        np.testing.assert_allclose(corrected[:, 0], [0, 1, 1, 0, 0, 0])
        np.testing.assert_allclose(P @ corrected, corrected)
        ids,w = source['assemblySpacing']
        np.testing.assert_allclose(np.einsum('ij,ijk->ik',w,corrected[alias[ids]]),0,atol=1.e-12)

    def test_no_assembly_leaves_other_repairs_alone(self):
        self.assertIsNone(assembly_projection({}, None, None, None))

    def test_large_connected_region_preserves_offsets(self):
        ids = np.arange(132)
        pairs = np.column_stack((ids[:129], ids[1:130]))
        source = dict(triangles=np.array([[129,130,131]]),
                      assemblySpacing=(pairs,np.tile([1.,-1.],(129,1))))
        P = assembly_projection(source,(ids,ids,None),np.array([False]),{})
        shifted = P @ np.arange(132.)
        np.testing.assert_array_equal(shifted[:130],0.)
        np.testing.assert_array_equal(shifted[130:],ids[130:])
