import unittest
from chest_motion import share_trim_motion


class TrimMotionTests(unittest.TestCase):
    def setUp(self):
        self.points = {1: [0., 0., 0.], 2: [.18, 0., 0.]}
        self.weights = {1: {'j_sebo_b': 230, 'iv_c_mune_l': 25},
                        2: {'j_sebo_b': 253, 'j_mune_l': 2}}
        self.bones = {'j_sebo_b', 'iv_c_mune_l', 'j_mune_l'}

    def test_shared_binding_is_stable_and_packed(self):
        reverse = self.weights.copy()
        share_trim_motion(self.points, self.weights, self.bones)
        share_trim_motion(dict(reversed(self.points.items())), reverse, self.bones)
        self.assertEqual(reverse, self.weights)
        self.assertEqual(self.weights[1], self.weights[2])
        self.assertIsNot(self.weights[1], self.weights[2])
        self.assertEqual(sum(self.weights[1].values()), 255)

    def test_ambiguous_neighbor_keeps_original_motion(self):
        self.points[3] = [.4, 0., 0.]
        self.weights[3] = self.weights[1].copy()
        before = self.weights.copy()
        share_trim_motion(self.points, self.weights, self.bones)
        self.assertEqual(before, self.weights)

    def test_attachment_and_small_changes_keep_original_motion(self):
        for other in ({'skirt': 255}, {'j_sebo_b': 235, 'iv_c_mune_l': 20}):
            self.weights[2] = other
            before = self.weights.copy()
            share_trim_motion(self.points, self.weights, self.bones)
            self.assertEqual(before, self.weights)
