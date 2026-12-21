"""Movement graph invariants for final skirt weight transfer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from skirt_links import MovementLinks
from skirt_hybrid import field, propagate


class SkirtSupportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tri = np.arange(15).reshape(-1, 3)
        points = np.array([[0, 0, 0], [0, 90, 0], [50, 0, 0]], float)
        self.x = np.vstack([points+[0, 0, i] for i in range(len(tri))])
        self.links = MovementLinks(Path(folder.name)/'driver.npz', tri, np.arange(5),
                                   self.x, np.zeros(len(self.x), bool),
                                   SimpleNamespace(active=[], candidates=[]))

    def add(self, child, parent, distance, paired=False):
        ids = self.links.triangles[child]
        self.links.add([child], [parent], paired, ids, self.links.triangles[[parent]],
                       np.broadcast_to(distance, 3), np.zeros(3, int), np.eye(3), self.x)

    def save(self):
        self.links.save()
        with np.load(self.links.path) as f:
            return dict(f)

    def test_lining_and_attachment_follow_original_driver_in_dependency_order(self):
        self.add(2, 1, [0, 10, 20])
        self.add(1, 0, 3, paired=True)
        data = self.save()
        np.testing.assert_array_equal(data['child'], np.arange(3, 9))
        weights = np.tile([0., 1.], (15, 1))
        weights[:3] = [1., 0.]
        live = np.ones(15, bool)
        propagate(data, live, live, weights)
        np.testing.assert_allclose(weights[:8, 0], 1.)
        np.testing.assert_allclose(weights[8], [.5, .5])
        np.testing.assert_allclose(weights.sum(1), 1.)

    def test_waist_and_independent_details_keep_preexisting_motion(self):
        self.add(1, 0, 45)
        self.add(2, 1, [0, 10, 20])
        data = self.save()
        self.assertEqual([r['kind'] for r in self.links.roles], ['support', 'attachment'])
        self.assertEqual(data['child'].size, 0)

    def test_rejected_drape_does_not_return_as_lining(self):
        self.links.rejected.add(frozenset((1, 0)))
        self.add(1, 0, 1)
        self.assertEqual(self.save()['child'].size, 0)

    def test_no_transfer_to_pins_or_from_inactive_or_foreign_hosts(self):
        self.links.fixed[3] = True
        self.add(1, 0, 2, paired=True)
        data = self.save()
        np.testing.assert_array_equal(data['child'], [4, 5])
        weights = np.tile([0., 1.], (15, 1))
        weights[:3] = [1., 0.]
        live = np.ones(15, bool)
        live[1] = False
        valid = np.ones(15, bool)
        valid[2] = False
        propagate(data, live, valid, weights)
        np.testing.assert_allclose(weights[3:6, 1], 1.)

    def test_aliases_share_influence_without_parent_transfer(self):
        self.links.pairs = [(1, 2)]
        data = self.save()
        np.testing.assert_array_equal(data['pairs'], [[1, 2]])
        strength = field(self.x[:3], np.array([[0, 1, 2]]), [(1, 2)],
                         np.array([.1, .4, .9]), np.ones(3))
        self.assertAlmostEqual(strength[1], strength[2])
        self.assertTrue(np.all((strength >= 0) & (strength <= 1)))
