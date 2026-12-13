"""Carrier graph and synthetic pose regressions. Put the V4 engine on sys.path."""
import unittest

import numpy as np

from body_motion import CASES, Rig
from v4_shared_drape import redirect_carriers


class DriverTests(unittest.TestCase):
    def test_mirrored_layer_support(self):
        zones = [dict(id=i) for i in range(4)]
        zones[1]['carrier'] = dict(zone=2, kind='supported-detail')
        zones[3]['carrier'] = dict(zone=0)
        redirect_carriers(zones, {2: [1, 0], 3: [1, 0]}, None)
        self.assertEqual(zones[1]['carrier'], dict(zone=0, kind='supported-detail'))
        self.assertEqual(zones[3]['carrier']['zone'], 0)

    def test_indirect_cycle_and_later_redirect(self):
        zones = [dict(id=i) for i in range(6)]
        zones[1]['carrier'] = dict(zone=4)
        zones[2]['carrier'] = dict(zone=1)
        zones[3]['carrier'] = dict(zone=5)
        redirect_carriers(zones, {4: [2, 3], 5: [2, 0]}, None)
        self.assertEqual(zones[1]['carrier']['zone'], 3)
        self.assertEqual(zones[3]['carrier']['zone'], 0)

    def test_no_valid_host(self):
        zones = [dict(id=0, carrier=dict(zone=1)), dict(id=1)]
        with self.assertRaisesRegex(ValueError, 'No independent'):
            redirect_carriers(zones, {1: [0]}, None)

    def test_closest_safe_host(self):
        zones = [dict(id=i, sourceFaces=[i]) for i in range(4)]
        zones[1].update(carrier=dict(zone=3), support=dict(points=[[0., 0., 2.]]))
        native = np.array([[[0.,0.,i],[1.,0.,i],[0.,1.,i]] for i in range(4)])
        redirect_carriers(zones, {3: [1,0,2]}, native)
        self.assertEqual(zones[1]['carrier']['zone'], 2)


class SkirtTests(unittest.TestCase):
    def setUp(self):
        self.cases = {c['id']:c for c in CASES}
        names = ['j_kosi','j_asi_a_l','j_asi_a_r','j_sk_f_a_l','j_sk_f_a_r',
                 'j_sk_b_a_l','j_sk_b_a_r','j_sk_s_a_l','j_sk_f_b_l']
        pose = np.tile([0.,0.,0.,1.,0.,0.,0.,1.,1.,1.,1.,0.], (len(names),1))
        self.rig = Rig(dict(Names=names, Parents=[-1,0,0,0,0,0,0,0,3], Pose=pose.ravel()))

    def test_alternating_walk_preserves_legs_and_bind(self):
        c = self.cases['walk_cycle']
        left = self.rig.world(c,.25)
        right = self.rig.world(c,.75)
        locked = self.rig.world(dict(c, skirtMotion='locked'),.25)
        np.testing.assert_allclose(self.rig.world(c,0), self.rig.rest, atol=1e-12)
        np.testing.assert_allclose(left[:3],locked[:3])
        np.testing.assert_allclose(left[3],right[4])
        self.assertGreater(left[3,1,2],left[4,1,2])
        self.assertLess(left[6,1,2],left[5,1,2])

    def test_sitting_crouching_and_side_step(self):
        for key in ('sit','crouch','lunge'):
            world = self.rig.world(self.cases[key],.5)
            self.assertGreater(world[3,1,2],0)
            self.assertFalse(np.allclose(world[8],world[3]))
        self.assertFalse(np.allclose(self.rig.world(self.cases['wide_step'],.5)[7],np.eye(4)))

    def test_explicit_skirt_track_wins(self):
        c = dict(self.cases['walk_cycle'], rotations={'j_sk_f_a_l':[0,0,0]})
        np.testing.assert_allclose(self.rig.world(c,.25)[3],np.eye(4))


if __name__ == '__main__':
    unittest.main()
