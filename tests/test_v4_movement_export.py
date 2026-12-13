"""Movement transfer and quantization checks for the final V4 export."""
import unittest
import numpy as np
from v4_movement import af_fraction, movement_weights


class MovementExportTests(unittest.TestCase):
    def test_deadzone_and_distance_falloff(self):
        np.testing.assert_allclose(af_fraction([0, 5, 10, 15, 20], False), [1, 1, .5, 0, 0])
        np.testing.assert_allclose(af_fraction([0, 3, 7.5, 12], True), [1, 1, .5, 0])

    def test_native_and_body_columns_share_eight_slots(self):
        native = np.zeros((3, 12))
        native[:, :4] = .25
        body = np.zeros_like(native)
        body[:, 4:] = .125
        result = movement_weights(native, body, [0, 10, 20], np.array([[0, 1, 2]]),
                                  np.array([0]), [dict(sheet=0, model="body-relative")])
        np.testing.assert_array_equal(np.count_nonzero(result, axis=1), [8, 8, 4])
        np.testing.assert_allclose((result * 255).round().sum(axis=1), [255]*3)
        self.assertFalse(result[0, :4].any())
        self.assertFalse(result[2, 4:].any())
