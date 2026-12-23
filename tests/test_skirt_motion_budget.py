"""Regression tests for the bounded skirt solve on sparse movement fields."""
import unittest
from unittest.mock import patch

import numpy as np

import skirt_motion as motion


class SkirtMotionBudgetTests(unittest.TestCase):
    def test_limits_unchanged(self):
        self.assertFalse(motion._exceeds_budget(240000, 13000000, 1))
        self.assertTrue(motion._exceeds_budget(240001, 1, 1))
        self.assertTrue(motion._exceeds_budget(2, 3250001, 2))

    def sample(self, recovery):
        # The hem vertex has a stored zero after multiplying by the taper.
        x = np.array([[0., 850., 0.], [5., 870., 0.], [-5., 870., 0.]])
        weights = np.tile([1., 0.], (3, 1))
        poses = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
        poses[1, 1, 2, 3] = 20.
        contacts = np.array([[1., 1., -1., 2., 0., 0., 1.]])
        return motion.solve(x, np.array([[0, 1, 2]]), lambda m: x, weights,
                            [0, 1], ["j_kosi", "j_sk_test"], poses, contacts,
                            recovery=recovery)

    def test_zero_rows_do_not_change_solution(self):
        report = {}
        reference = self.sample(report)
        self.assertFalse(report)
        with patch.object(motion, "_exceeds_budget", lambda n, e, k: n > 2):
            compact = self.sample(report)
        self.assertTrue(report["local"])
        np.testing.assert_array_equal(compact, reference)
        self.assertGreater(compact[1, 1], 0.)

    def test_nonzero_rows_still_obey_budget(self):
        with patch.object(motion, "_exceeds_budget", lambda n, e, k: n > 1):
            with self.assertRaisesRegex(ValueError, "budget exceeded"):
                self.sample({})

    def test_local_transfer_preserves_free_cloth_waist_and_sides(self):
        legs = np.array([[0., 915., 0.], [100., 915., 0.], [0., 1000., 0.]])
        x = np.vstack((legs, [0., 915., 100.], [0., 840., 0.]))
        base = np.tile([1., 0.], (5, 1))
        proposal = np.tile([0., 1.], (5, 1))
        actual = motion._local_transfer(x, legs, base, proposal)
        np.testing.assert_array_equal(actual[1:], base[1:])
        np.testing.assert_array_equal(actual[0], proposal[0])



    def test_guard_reverts_inversion_on_linked_seam(self):
        x = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.], [0., 10., 0.]])
        base = np.tile([1., 0.], (4, 1))
        proposed = base.copy()
        proposed[2:] = [0., 1.]
        poses = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
        poses[1, 1, 1, 3] = -20.
        args = (x, np.array([[0, 1, 2]]), base, proposed, [0, 1])
        np.testing.assert_array_equal(motion._protect_orientation(*args, poses[:1]), proposed)
        np.testing.assert_array_equal(motion._protect_orientation(*args, poses), base)


if __name__ == "__main__":
    unittest.main()
