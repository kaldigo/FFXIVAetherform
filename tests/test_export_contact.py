import unittest
import numpy as np
from v4_export_contact import solve


class ExportContactTests(unittest.TestCase):
    def setUp(self):
        self.skin = np.array([[[-4., -4., 0.], [4., -4., 0.], [0., 4., 0.]]])
        self.cloth = np.array([[[-1., -1., -.15], [1., -1., .15], [0., 1., .15]]])
        self.pins = np.zeros((1, 3), bool)
        self.raw = np.vstack([self.cloth + [0., 0., 1.], self.skin])

    def run_guard(self):
        return solve(self.cloth, self.skin, np.array([0]), self.pins,
                     np.array([False, True]), self.raw)

    def test_new_contact(self):
        moved, report = self.run_guard()
        self.assertEqual(report['before'], 1)
        self.assertEqual(report['after'], 0)
        self.assertGreater(moved[:, :, 2].min(), 0.)

    def test_existing_contact(self):
        self.raw[0] = self.cloth[0]
        moved, report = self.run_guard()
        self.assertIs(moved, self.cloth)
        self.assertEqual(report['before'], 0)

    def test_fixed_interface(self):
        self.pins[:] = True
        moved, report = self.run_guard()
        np.testing.assert_array_equal(moved, self.cloth)
        self.assertEqual(report['after'], 1)

    def test_waist_contact_must_not_transfer_to_other_slot(self):
        from unittest.mock import patch
        with patch('v4_export_contact._waist_recess', return_value=self.cloth.copy()), \
             patch('v4_export_contact._opposite_surface', return_value=self.skin + [0., 0., .2]):
            moved, report = solve(self.cloth, self.skin, np.array([0]), self.pins,
                                  np.array([False, True]), self.raw, {'_dwn': {}}, '_top')
        self.assertIs(moved, self.cloth)
        self.assertEqual(report['rejected'], 'opposite side of waist')

    def test_trim_retry_verifies_both_layers_and_clearance(self):
        from unittest.mock import patch
        clash = [(0, 1)]
        for second, accepted in (([], True), (clash, False)):
            with patch('v4_export_contact.self_crossings', side_effect=[clash, [], second, []]), \
                 patch('v4_export_contact._opposite_surface', return_value=self.skin - [0., 0., 5.]):
                moved, report = solve(self.cloth, self.skin, np.array([0]), self.pins,
                                      np.array([False, True]), self.raw, {'_dwn': {}}, '_top')
            self.assertEqual(bool(report.get('sharedNormal')), accepted)
            if accepted:
                self.assertEqual(report['after'], 0)
                self.assertGreater(moved[:, :, 2].min(), 0.)
            else:
                self.assertIs(moved, self.cloth)
