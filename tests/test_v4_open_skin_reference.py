import unittest
import numpy as np
from uv_clearance import CoverageSurface


class TestOpenSkinReference(unittest.TestCase):
    def setUp(self):
        # The first patch ends at x=0. Vanilla's other draw spans the cut.
        self.skin = np.array([[[-50., -50., 0.], [0., -50., 0.], [0., 50., 0.]]])
        close = np.array([[[0., -50., 0.], [100., -50., 0.], [0., 50., 0.]]])
        self.full = np.concatenate((self.skin, close))
        self.uv = np.zeros((1, 3, 2))

    def test_known_interior_at_cut_stays_internal(self):
        p = np.array([[30., 0., -15.]])
        old = CoverageSurface(self.skin, self.uv, [], [])
        self.assertGreater(old.gap(p)[0], 0.)
        src = CoverageSurface(self.skin, self.uv, [], [], full_reference=self.full, enclosure=self.full)
        gap, allowance = src.classify(p)
        self.assertAlmostEqual(gap[0], -15.)
        self.assertEqual(allowance[0], 0.)

    def test_open_or_exterior_or_shallow_hits_remain_eligible(self):
        src = CoverageSurface(self.skin, self.uv, [], [], full_reference=self.full, enclosure=self.full)
        p = np.array([[30., 0., 15.], [30., 0., -3.], [190., 0., -12.]])
        self.assertTrue(np.all(src.gap(p) >= -.1))

    def test_limb_and_direct_skin_hits_are_unchanged(self):
        limb = self.skin + [0., 200., 0.]
        surface = np.concatenate((self.skin, limb))
        p = np.array([[30., 200., -15.], [-5., 0., -2.], [-5., 0., 1.]])
        before = CoverageSurface(surface, self.uv, [], [])
        after = CoverageSurface(surface, self.uv, [], [], full_reference=self.full, enclosure=self.full)
        np.testing.assert_allclose(before.classify(p), after.classify(p))

    def test_reversed_lining_cannot_exclude_exterior_points(self):
        p = np.array([[30., 0., -15.]])
        outside = self.full - [0., 0., 30.]
        for full, enclosure in [(self.full, outside), (outside, self.full)]:
            src = CoverageSurface(self.skin, self.uv, [], [], full_reference=full, enclosure=enclosure)
            self.assertGreater(src.gap(p)[0], 0.)
