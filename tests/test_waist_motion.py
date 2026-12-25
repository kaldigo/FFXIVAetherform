import unittest

import numpy as np

from v4_movement_export import waist_motion


class WaistMovementTests(unittest.TestCase):
    def setUp(self):
        self.body = np.tile([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], (2, 1))
        self.x = np.array([[0., h, 0.] for h in (0., 25., 40., 0., 0., 0.)])
        self.keep = np.array([False, False, False, True, False, False])
        self.distance = np.array([1., 1., 1., 1., 1., 13.])
        self.original = np.tile([1., 0., 0.], (6, 1))
        self.original[4] = [.8, 0., .2]
        self.mapped = np.tile([0., 1., 0.], (6, 1))

    def apply(self):
        return waist_motion(self.x, self.keep, self.body, 3, self.distance,
                            self.mapped, self.original, np.array([True, True, False]))

    def test_waist_fades_and_preserves_pins_accessories_and_distant_rows(self):
        before = self.original.copy()
        result = self.apply()
        np.testing.assert_allclose(result[0], self.mapped[0])
        np.testing.assert_allclose(result[1], [.5, .5, 0.])
        np.testing.assert_allclose(result[2:], before[2:])
        np.testing.assert_allclose(result.sum(1), 1.)
        np.testing.assert_array_equal(before, self.original)

    def test_disjoint_body_parts_leave_motion_untouched(self):
        self.body[3:, 1] += 10.
        self.assertIs(self.original, self.apply())

    def test_turned_rim_has_no_step_at_five_mm(self):
        self.distance[0] = 5.
        self.distance[5] = 7.5
        result = self.apply()
        np.testing.assert_allclose(result[0], [2/9, 7/9, 0.])
        np.testing.assert_allclose(result[5], [.5, .5, 0.])
