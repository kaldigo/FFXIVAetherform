import unittest
import numpy as np
from runtime_v4 import retain_assembly_spacing


class OverlaySpacingTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(position=np.zeros((4, 3)), triangles=np.array([[0,1,2],[2,1,3]]),
                           boundarySpacingVertex=np.array([[0,1],[2,3]]),
                           boundarySpacingWeight=np.array([[1.,-1.],[.5,-.5]]))
        self.overlay = dict(position=np.zeros((5, 3)), triangles=np.array([[2,1,3],[0,1,4],[4,1,2]]),
                            overlayParent=np.array([0,0,0,1,0]),
                            overlayBary=np.vstack((np.eye(3),[0,0,1],[.5,0,.5])))

    def test_appended_vertex_and_reordered_faces(self):
        self.assertEqual(retain_assembly_spacing(self.source, self.overlay, [0,3]), 2)
        v,w = self.overlay['assemblySpacing']
        np.testing.assert_array_equal(v, self.source['boundarySpacingVertex'])
        np.testing.assert_array_equal(w, self.source['boundarySpacingWeight'])

    def test_same_position_different_address(self):
        self.overlay['overlayBary'][0] = [0,1,0]
        self.assertEqual(retain_assembly_spacing(self.source, self.overlay, [0,3]), 1)
        np.testing.assert_array_equal(self.overlay['assemblySpacing'][0], [[2,3]])

    def test_interpolated_or_removed_vertex(self):
        self.overlay['overlayBary'][0] = [.999,.001,0]
        self.overlay['triangles'] = self.overlay['triangles'][1:]
        self.assertEqual(retain_assembly_spacing(self.source, self.overlay, [0,3]), 0)
        self.assertNotIn('assemblySpacing', self.overlay)

    def test_no_lineage_and_unmodified_input(self):
        del self.overlay['overlayParent']
        self.assertEqual(retain_assembly_spacing(self.source, self.overlay, [0,3]), 0)
        self.assertEqual(retain_assembly_spacing(self.source, self.source, [1]), 1)
        np.testing.assert_array_equal(self.source['assemblySpacing'][0], [[0,1]])

    def test_shortening_respects_anchors_and_rejection(self):
        from types import SimpleNamespace
        from scipy import sparse
        from v4_local_contact import shorten_contacts
        from v4_quality import segments
        x = np.array([[0., 0., 0.], [5., 0., 0.], [0., 5., 0.],
                      [1., 1., -1.], [2., 1., 1.], [1., 2., 1.]])
        c = SimpleNamespace(tri=np.arange(6).reshape(2,3))
        targets = np.array([[0,1]])
        locked = np.arange(3)
        op = sparse.eye(6, format='csr')
        avg = sparse.csr_matrix((6,6))
        calls = []
        def validate(trial, previous, pairs):
            calls.append(trial)
            return None, []
        local = SimpleNamespace(audit_checks=0, validate=validate)
        out, pending = shorten_contacts(c, x, targets, op, locked, local, avg, 1)
        np.testing.assert_array_equal(out, x)
        np.testing.assert_array_equal(pending, targets)
        self.assertTrue(calls)
        for trial in calls:
            np.testing.assert_array_equal(trial[locked], x[locked])
        local.validate = lambda *args: (targets[:0], [])
        out, pending = shorten_contacts(c, x, targets, op, locked, local, avg, 1)
        self.assertEqual(len(pending), 0)
        def length(y):
            return segments(y[None,:3], y[None,3:])[1][0]
        self.assertLess(length(out), length(x))
