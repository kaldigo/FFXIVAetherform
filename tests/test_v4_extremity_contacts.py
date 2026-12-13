import unittest
import numpy as np
from v4_deformation import contact_surface, signed_samples
from uv_clearance import CoverageSurface


class ExtremityContactTests(unittest.TestCase):
    def setUp(self):
        self.wrist = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]])
        self.finger = self.wrist + [170., 0., -11.]
        self.atlas = dict(targetPosition=self.wrist, bodyTriangles=np.array([[0, 1, 2]]))

    def test_hand_prevents_false_wrist_penetration_without_changing_ring_indices(self):
        p = np.array([[171., 1., -10.]])
        self.assertAlmostEqual(signed_samples(p, contact_surface(self.atlas.copy()))[0], -10.)
        self.atlas["contactExtras"] = np.array([self.finger])
        surface = contact_surface(self.atlas)
        self.assertAlmostEqual(signed_samples(p, surface)[0], 1.)
        self.assertIs(contact_surface(self.atlas), surface)
        self.assertEqual(self.atlas["bodyTriangles"].shape, (1, 3))
        self.assertEqual(self.atlas["targetPosition"].shape, (3, 3))

    def test_internal_cuff_keeps_vanilla_penetration_but_clear_faces_still_test(self):
        body = CoverageSurface(np.array([self.wrist, self.finger]), np.zeros((1, 3, 2)), [], [])
        gap, offset = body.classify(np.array([[171., 1., -13.], [171., 1., -10.], [1., 1., -2.]]))
        np.testing.assert_allclose(gap, [-2., 1., 0.])
        np.testing.assert_allclose(offset[:2], 0.)
