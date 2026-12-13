"""Synthetic overlap tests for the V4 attachment stage."""
import unittest
import numpy as np

from v4_supported_overlap import transport_overlaps


class SupportedOverlapTests(unittest.TestCase):
    def setUp(self):
        driver = np.array([[0., 0., 0.], [100., 0., 0.], [0., 100., 0.]])
        parent = np.array([[0., 100., 1.], [10., 80., 1.], [10., 60., 1.]])
        child = np.array([[10., 60., 1.], [10., 20., 1.], [30., 20., 1.]])
        rest = np.vstack((driver, parent, child, child[::-1]))
        tri = np.arange(12).reshape(4, 3)
        self.mesh = dict(position=rest, triangles=tri, sourcePosition=rest[tri],
                         sourceFace=np.arange(4))
        self.analysis = dict(zones=[dict(id=i, sourceFaces=[i], model="supported-sheet")
                                    for i in range(4)])
        for z in self.analysis["zones"][2:]:
            z["carrier"] = dict(zone=1)
        self.fit = rest + [0., 0., 10.]
        self.fit[:3, 2] = 3.
        self.report = dict(driver=dict(
            draped_groups=[dict(host_zones=[0])],
            automatic_handoff=dict(assembly_zones=[0], preserve_above_source_y_mm=100.,
                                   full_drape_below_source_y_mm=60.)))

    def run_case(self):
        return transport_overlaps(self.mesh, self.fit, self.analysis, self.report)

    def test_offset_seam_and_waist(self):
        out, report = self.run_case()
        self.assertEqual(report[0]["zones"], [1, 2, 3])
        np.testing.assert_array_equal(out[:4], self.fit[:4])
        np.testing.assert_allclose(out[5:, 2], 4.)
        np.testing.assert_allclose(out[5], out[6])
        np.testing.assert_allclose(out[6:9], out[9:][::-1])
        self.assertAlmostEqual(out[4, 2], 7.5)

    def test_distant_panel_is_unchanged(self):
        self.mesh["position"][6:, 2] += 100.
        out, report = self.run_case()
        self.assertFalse(report)
        np.testing.assert_array_equal(out, self.fit)

    def test_ambiguous_driver_is_unchanged(self):
        self.report["driver"]["draped_groups"] *= 2
        out, report = self.run_case()
        self.assertFalse(report)
        np.testing.assert_array_equal(out, self.fit)
