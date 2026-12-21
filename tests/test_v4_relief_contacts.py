"""Keep fractional relief only when the source cloth order survives."""
import unittest
from unittest.mock import patch
import numpy as np
import reconstruction_layers as layers
import gap_trial


class ReliefContactTests(unittest.TestCase):
    def trial(self, *outcomes):
        responses = iter(outcomes)
        self.flat = np.eye(3)
        self.local = self.flat.copy()
        self.local[1, 1] += .1
        reference = dict(triangles=np.array([[0, 1, 2]]))

        def check(mesh, flat, skin, sheets, report, *, register_result):
            self.assertFalse(register_result)
            report["reason"] = next(responses)

        with patch.object(gap_trial, "preserve", side_effect=check):
            return layers.validated_relief(
                reference, self.flat, np.array([False]), np.array([0]),
                self.flat, self.local, None, np.array([0]), None, .0001)

    def test_clear_fraction_preserves_the_candidate(self):
        result, method = self.trial("clear")
        self.assertIs(result, self.local)
        self.assertEqual(method, "bounded native relief")

    def test_stall_requires_a_verified_whole_stencil(self):
        result, method = self.trial("stalled", "repaired")
        np.testing.assert_array_equal(result, self.flat)
        self.assertEqual(method, "native contact stencils")
        self.assertEqual(self.trial("stalled", "stalled"), (None, None))

    def test_reject_invalid_restoration(self):
        for invalid in (np.zeros((3, 3)), np.full((3, 3), np.nan)):
            with patch.object(layers, "retain_source_contacts", return_value=(invalid, 3)):
                self.assertEqual(self.trial("stalled"), (None, None))
