import unittest
from unittest.mock import patch
import numpy as np
import gap_trial as gap
from garment_topology import share_reverse_corners


class VanillaContactTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(gap.registry.clear)
        gap.registry.clear()
        self.t = np.arange(6).reshape(2, 3)
        self.flat = np.vstack([np.eye(3), np.eye(3) + 5.])
        self.g = dict(position=self.flat + 1, triangles=self.t, sourcePosition=self.flat[self.t],
                      sourceFace=np.arange(2), boundarySpacingVertex=np.empty((0, 2), int),
                      boundarySpacingWeight=np.empty((0, 2)), boundarySpacingOffset=np.empty((0, 3)))
        self.one = np.array([[0, 1]])
        self.none = np.empty((0, 2), int)

    def trial(self, pairs):
        report = {}
        with patch.object(gap, "detect", side_effect=[self.none] + pairs):
            x = gap.preserve(self.g, self.flat, np.zeros(2, bool), np.arange(2), report)
        return x, report["reason"]

    def test_rejected_gap_does_not_exempt_neutral_crossing(self):
        x, reason = self.trial([self.one, self.one])
        self.assertEqual(reason, "stalled")
        self.assertIs(x, self.g["position"])
        self.assertFalse(gap.exempt(self.t, self.one, np.ones(1, bool))[0])

    def test_partial_retains_progress_only_on_native_controls(self):
        x, reason = self.trial([np.repeat(self.one, 101, axis=0), self.one])
        self.assertEqual(reason, "partial")
        np.testing.assert_array_equal(x, self.flat)
        self.assertFalse(gap.exempt(self.t, self.one, np.ones(1, bool))[0])

    def test_partial_rejects_flip(self):
        self.g['position'][[0, 1]] = self.g['position'][[1, 0]]
        # The rollback re-audits the restored neighborhood. The original
        # pair still intersects, so there is no safe improvement to keep.
        x, reason = self.trial([np.repeat(self.one, 101, axis=0), self.one, self.one])
        self.assertEqual(reason, "orientation")
        self.assertIs(x, self.g['position'])

    def test_overlay_uses_native_parent_pairs(self):
        gap.register(self.t, np.zeros(2, bool), np.arange(2), {(0, 1)})
        features = dict(materialRoles={"0": {"role": "cloth"}})
        for tri in (self.t + 10, self.t):
            gap.rebind(dict(triangles=tri, sourceMaterial=np.zeros(2, int),
                            sourceFace=np.arange(2)), features)
            self.assertTrue(gap.exempt(tri, self.one, np.zeros(1, bool))[0])

    def test_near_reverse_is_limited_to_distinct_cloth_draws(self):
        v = np.eye(3)
        src = dict(sourcePosition=np.stack([v, v[::-1] + .00014]), sourceMesh=np.arange(2),
                   sourceMaterial=np.arange(2), sharedReverseFaces=True,
                   clothReverseEligible=np.ones(2, bool), reverseSheets=np.arange(2))
        t = self.t
        joined = share_reverse_corners(src, t, t)
        np.testing.assert_array_equal(joined[0], joined[1, ::-1])
        for change in (dict(strictReverse=True), dict(sourceMesh=np.zeros(2, int)),
                       dict(clothReverseEligible=np.array([True, False])),
                       dict(sourcePosition=np.stack([v, v[::-1] + .00032]))):
            np.testing.assert_array_equal(share_reverse_corners(dict(src, **change), t, t), t)
