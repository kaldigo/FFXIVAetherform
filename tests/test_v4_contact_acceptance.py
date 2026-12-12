import unittest
import numpy as np
from v4_local_contact import crossing_change_safe


def geometry(lengths):
    faces = []
    for i, length in enumerate(lengths):
        origin = np.array([0., i * 10., 0.])
        faces.extend([origin + [[0., -1., 0.], [2 * length, -1., 0.], [0., 1., 0.]],
                      origin + [[-1., 0., -1.], [20., 0., -1.], [-1., 0., 1.]]])
    return np.array(faces).reshape(-1, 3)


class CrossingChangeTests(unittest.TestCase):
    def check_gate(self, lengths=(1., 1., 1.), visible=(2,), pairs=(2,), initial=(2., 2., 1.)):
        triangles = np.arange(18).reshape(-1, 3)
        all_pairs = np.arange(6).reshape(-1, 2)
        old = dict(crossings=all_pairs, exterior=np.array([0, 1]))
        new = dict(crossings=all_pairs[list(pairs)], exterior=np.array(
            [pairs.index(i) for i in visible], dtype=int))
        self.stats = {}
        return crossing_change_safe(triangles, geometry(initial), geometry(lengths), old, new, self.stats)

    def test_stationary_exposed(self):
        self.assertTrue(self.check_gate())
        self.assertEqual(self.stats["newly_exposed"], 1)
        self.assertAlmostEqual(self.stats["exterior_length_before_mm"], 4.)
        self.assertAlmostEqual(self.stats["exterior_length_after_mm"], 1.)

    def test_exposed_growth(self):
        self.assertFalse(self.check_gate(lengths=(1., 1., 1.01)))

    def test_exposure_without_total_length_improvement(self):
        self.assertFalse(self.check_gate(initial=(1., 1., 3.), lengths=(1., 1., 2.)))

    def test_count_must_drop(self):
        self.assertFalse(self.check_gate(visible=(0, 2), pairs=(0, 2)))

    def test_new_hidden_pair(self):
        old = dict(crossings=np.array([[0, 1], [2, 3]]), exterior=np.array([0, 1]))
        new = dict(crossings=np.array([[0, 1], [0, 3]]), exterior=np.array([0]))
        self.assertFalse(crossing_change_safe(None, None, None, old, new, {}))

    def test_existing_subset_and_empty(self):
        self.assertTrue(self.check_gate(visible=(0,), pairs=(0,)))
        self.assertTrue(self.check_gate(visible=(), pairs=()))


if __name__ == "__main__":
    unittest.main()

