"""Regression checks for the optional V4 source gap pass, using a small synthetic join."""
import unittest
from unittest.mock import patch

import numpy as np
import gap_trial as gap

EMPTY = np.empty((0, 2), dtype=int)
PAIR = np.array([[0, 1]])


class GapTests(unittest.TestCase):
    def setUp(self):
        self.flat = np.array([[0.,0,0], [2,0,0], [0,2,0],
                              [0,0,1], [2,0,1], [0,2,1],
                              [0,0,2], [2,0,2], [0,2,2]])
        self.tri = np.arange(9).reshape(-1, 3)
        self.start = self.flat + [0,0,.2]
        self.g = dict(position=self.start.copy(), triangles=self.tri,
                      sourcePosition=self.flat[self.tri], sourceFace=np.arange(3),
                      boundarySpacingVertex=np.array([[0,3,3,3], [3,6,6,6]]),
                      boundarySpacingWeight=np.array([[1.,-1,0,0], [1.,-1,0,0]]),
                      boundarySpacingOffset=np.array([[0.,0,-1], [0.,0,-1]]))
        self.report = {}
        self.addCleanup(gap.registry.clear)

    def attempt(self, steps):
        with patch.object(gap, 'detect', side_effect=steps):
            result = gap.preserve(self.g, self.flat, np.array([False, False, True]),
                                  np.arange(3), self.report)
        np.testing.assert_array_equal(self.g['position'], self.start)
        return result

    def test_skin_lock_propagates_transitively(self):
        result = self.attempt([EMPTY, PAIR, EMPTY])
        np.testing.assert_array_equal(result[[0,3,6,7,8]], self.start[[0,3,6,7,8]])
        np.testing.assert_array_equal(result[[1,2,4,5]], self.flat[[1,2,4,5]])
        self.assertEqual(self.report['reason'], 'repaired')

    def test_stall_discards_partial_changes_and_stale_registry(self):
        gap.registry[None] = {(9,10)}
        result = self.attempt([EMPTY,PAIR,PAIR])
        self.assertEqual(self.report['reason'], 'stalled')
        np.testing.assert_array_equal(result,self.start)
        self.assertFalse(gap.registry)

    def test_offset_conflict_discards_only_proposal(self):
        self.g['boundarySpacingVertex'] = np.array([[1,4,4,4]])
        self.g['boundarySpacingWeight'] = np.array([[1.,-1,0,0]])
        self.g['boundarySpacingOffset'] = np.array([[0.,0,-1]])
        self.flat[1,2] += .003
        np.testing.assert_array_equal(self.attempt([EMPTY,PAIR]), self.start)
        self.assertEqual(self.report['reason'], 'spacing')

    def test_reversal_rolls_back(self):
        self.flat[[1,2]] = self.flat[[2,1]]
        np.testing.assert_array_equal(self.attempt([EMPTY,PAIR,EMPTY]), self.start)
        self.assertEqual(self.report['reason'], 'orientation')

    def test_native_contact_is_retained(self):
        np.testing.assert_array_equal(self.attempt([PAIR,PAIR]), self.start)
        self.assertEqual(self.report['reason'], 'clear')
        self.assertEqual(gap.registry[None], {(0,1)})

    def test_invalid_numeric_input_is_not_accepted_as_repair(self):
        self.flat[6,2] = np.nan
        with self.assertRaises(ValueError):
            self.attempt([EMPTY,PAIR])


if __name__=='__main__':
    unittest.main()
