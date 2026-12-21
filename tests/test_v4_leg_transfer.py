import unittest
import numpy as np
from v4_movement import movement_weights, preserve_leg_side


class LegTransferTests(unittest.TestCase):
    def test_reversed_thigh_fades_locally_in_source_space(self):
        names = ["j_asi_a_l", "j_asi_a_r", "j_kosi"]
        for sign in (1, -1):
            native = np.tile([1., 0., 0.], (5, 1))
            mixed = np.tile([.6, 0., .4], (5, 1))
            mixed[0] = [0., .9, .1]
            if sign < 0:
                native = native[:, [1, 0, 2]]
                mixed = mixed[:, [1, 0, 2]]
            positions = np.zeros((5, 3))
            positions[:, 0] = [0., 3., 9.5, 16., 30.]
            result = preserve_leg_side(native, mixed, names, positions)
            np.testing.assert_allclose(result[:2], native[:2])
            np.testing.assert_allclose(result[2], (native[2] + mixed[2]) / 2)
            np.testing.assert_array_equal(result[3:], mixed[3:])

    def test_balanced_rows_and_arm_reversals_do_not_trigger(self):
        native = np.array([[.5, .5, 0., 0.], [0., 0., 1., 0.]])
        mixed = np.array([[1., 0., 0., 0.], [0., 0., 0., 1.]])
        names = ["j_asi_a_l", "j_asi_a_r", "j_ude_a_l", "j_ude_a_r"]
        result = preserve_leg_side(native, mixed, names, np.zeros((2, 3)))
        np.testing.assert_array_equal(result, mixed)

    def test_restored_weights_still_fit_eight_influence_budget(self):
        native = np.eye(10)[:3]
        mixed = np.roll(native, 1, axis=1)
        names = ["j_asi_a_l", "j_asi_a_r"] + ["other"] * 8
        packed = movement_weights(native, mixed, np.zeros(3), np.arange(3)[None],
            [0], [], names=names, source_mm=np.eye(3))
        self.assertEqual(packed[0, 0], 1.)
        np.testing.assert_allclose(packed.sum(axis=1), 1.)
        self.assertTrue((np.count_nonzero(packed, axis=1) <= 8).all())
