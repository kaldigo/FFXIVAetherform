import unittest

import numpy as np

import gap_trial as gap


class NativeSkinGapTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(gap.registry.clear)
        self.tri = np.arange(9).reshape(3, 3)
        face = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        self.flat = np.vstack([face + [.1,.1,1], face + [0,0,2], face])
        self.x = self.flat.copy()
        self.x[:3, 2] = [1.6, 2.2, 1.6]
        self.x[6:, 2] = [.7, 1.3, .7]

    def solve(self):
        g = dict(position=self.x.copy(), triangles=self.tri, sourceFace=np.arange(3),
                 sourcePosition=self.flat[self.tri],
                 boundarySpacingVertex=np.empty((0,4), int),
                 boundarySpacingWeight=np.empty((0,4)),
                 boundarySpacingOffset=np.empty((0,3)))
        report = {}
        result = gap.preserve(g, self.flat, np.array([False,False,True]), np.arange(3), report)
        return result, report

    def test_restoring_cloth_does_not_cut_through_curved_native_skin(self):
        self.assertEqual(len(gap.detect(self.x[self.tri])), 1)
        result, report = self.solve()
        self.assertEqual(report['skinConflicts'], 1)
        self.assertEqual(len(gap.detect(result[self.tri])), 0)

    def test_keep_curved_skin_if_already_clear(self):
        self.x[6:, 2] -= .6
        result, report = self.solve()
        np.testing.assert_array_equal(result[6:], self.x[6:])
        self.assertNotIn('skinConflicts', report)
        self.assertEqual(len(gap.detect(result[self.tri])), 0)

