"""Shared neutral field tests with separate, differently sampled cloth faces."""
import unittest
import numpy as np
from shared_reconstruction import source_links
from garment_boundary_spacing import project


class SharedReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.array([[0.,0,0],[4,0,0],[0,4,0],
                              [.3,.3,.15],[3.5,.3,.15],[.3,3.5,.15]])
        self.tri = np.arange(6).reshape(2,3)

    def build(self, sheets=(0,1), cloth=(True,True)):
        return source_links(self.flat,self.tri,np.array(cloth),np.array(sheets),
                            np.arange(2),self.flat[self.tri])

    def test_shared_height_retains_original_signed_offset(self):
        shared = self.build()
        direction = np.tile([0.,0.,1.],(6,1))
        direction[3:] *= -1
        moved = self.flat.copy()
        moved[3:,2] -= .4
        matrix, rhs = shared.height(moved,direction)
        np.testing.assert_allclose(matrix @ np.full(6,-.2),rhs,atol=1.e-9)
        # Common world translation should cost nothing.
        np.testing.assert_allclose(matrix @ direction[:,2],0.,atol=1.e-9)

    def test_spacing_with_immutable_controls(self):
        shared = self.build()
        moved = self.flat.copy()
        moved[3:,2] -= .4
        empty = dict(vertices=np.empty((0,4),int),weights=np.empty((0,4)),offset=np.empty((0,3)))
        fixed = np.arange(6)<3
        result,_ = project(self.flat,self.tri,moved,empty,fixed,shared=shared)
        np.testing.assert_array_equal(result[:3],self.flat[:3])
        self.assertLess(np.linalg.norm(shared.links @ result-shared.offset), .05)

    def test_skip_same_sheet_and_skin(self):
        self.assertIsNone(self.build(sheets=(1,1)))
        self.assertIsNone(self.build(cloth=(True,False)))

    def test_no_distant_or_vanilla_crossing_links(self):
        self.flat[3:,2] += 10.
        self.assertIsNone(self.build())
        self.flat[3:,2] = [.15,.15,-.15]
        self.assertIsNone(self.build())
