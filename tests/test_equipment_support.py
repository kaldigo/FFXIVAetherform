"""Tests for export support at hems, hinge plates and close leg openings."""
import unittest
import numpy as np

import skirt_motion as skirt
import v4_movement_export as movement


class EquipmentSupportTests(unittest.TestCase):
    def test_hinge_preserves_shared_pins_and_plain_sleeves(self):
        names = ["j_ude_a_l", "n_hhiji_l", "n_hijisoubi_r"]
        native = np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., 1.]])
        base = np.tile([1., 0., 0.], (3, 1))
        result = movement.preserve_elbow_support(native, base, names, [False, False, True])
        np.testing.assert_allclose(result, [[.4, .6, 0.], [.4, 0., .6], [1., 0., 0.]])
        self.assertIs(movement.preserve_elbow_support(native[:1], base, names, []), base)

    def test_flat_hem_and_disconnected_panels(self):
        x = np.array([[i, y, 120.] for i in range(-80, 81, 10) for y in (800., 860.)])
        t = np.array([[i, i+1, i+2] for i in range(32)])
        w = np.tile([1., 0.], (len(x), 1))
        def regions(p, tri):
            return skirt._hem_regions(p, tri, w, np.ones(len(w), bool),
                                      ["j_sk_f_a_l", "j_asi_a_l"])
        self.assertEqual(len(regions(x, t)), 1)
        self.assertFalse(regions(x, np.delete(t, [16, 17], axis=0)))
        slanted = x.copy()
        slanted[:, 1] += .6*x[:, 0]
        self.assertFalse(regions(slanted, t))
        self.assertFalse(regions(x * [1., 1., -1.], t))

    def test_no_skin_no_opening_change(self):
        x = np.zeros((3, 3))
        w = np.tile([1., 0., 0.], (3, 1))
        actual, weights = movement.opening_transfer(
            x, np.array([[0, 1, 2]]), w, w, ["j_kosi", "j_asi_a_l", "j_asi_a_r"],
            np.zeros(3, bool), np.empty((0, 3, 3)))
        self.assertIs(actual, x)
        self.assertIs(weights, w)

    def test_opening_variation_ignores_uv_duplicates(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 0., 0.]])
        residual = np.array([[0., 0.], [1., 0.], [0., 0.], [1., 0.]])
        t = np.array([[0, 1, 2], [0, 2, 3]])
        self.assertEqual(movement.opening_variation(x,t,np.ones(4,bool),residual),2.)
        self.assertEqual(movement.opening_variation(x,t,np.array([True,False,True,False]),residual),0.)

    def test_partial_needs_more_than_weight_changes(self):
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        t = np.tile([0, 1, 2], (120, 1))
        w = np.tile([1., 0.], (3, 1))
        pose = np.tile(np.eye(4)[:3], (2, 2, 1, 1))
        self.assertFalse(skirt._prefer_partial(x,t,w,w[:,::-1],[0,1],pose))
        pose[1,1,1,3] = -2.
        bad = w.copy()
        bad[2] = [0., 1.]
        self.assertTrue(skirt._prefer_partial(x,t,bad,w,[0,1],pose))

    def test_opening_preserves_local_thigh_motion_while_adding_clearance(self):
        # Same thigh, different transfer across adjacent trim vertices.
        x = np.array([[5., 0., 1.], [9., 0., 1.], [5., 4., 1.], [9., 4., 1.]])
        t = np.array([[0, 1, 2], [2, 1, 3]])
        skin = np.array([[[-50., -50., 0.], [100., -50., 0.], [-50., 100., 0.]]])
        source = np.tile([.75, .25, 0.], (4, 1))
        w = source.copy()
        w[1] = [.25, .75, 0.]
        fixed = np.array([False, False, False, True])
        pos, weights = movement.opening_transfer(
            x, t, source, w, ['j_kosi', 'j_asi_a_l', 'j_asi_a_r'], fixed, skin)
        self.assertGreater(pos[1, 2], x[1, 2])
        self.assertGreater(weights[1, 1], .72)
        self.assertLess(weights[1, 1], .75)
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        np.testing.assert_array_equal(weights[:, 2], 0.)
        np.testing.assert_array_equal(pos[fixed], x[fixed])
        np.testing.assert_array_equal(weights[fixed], w[fixed])
