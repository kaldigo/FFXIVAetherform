"""Regression checks for partial repairs and cross-chart skin coverage."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/refit"))
from residual_patch import improves, panel_shape_safe, split_opposed_panels
from uv_fitting_skin import cut_fitting_skin, _contact_fit, _remove_flecks, make_mask


class PartialRepair(unittest.TestCase):
    def setUp(self):
        self.report = dict(exterior_cloth=2, exterior_skin=0, open_seams=0,
                           orientation_flags=1, deepest_body_probe_mm=.2)
        self.before = dict(crossings=np.array([[0, 1], [2, 3], [4, 5]]),
                           exterior=np.array([0, 1]), body_centres=1,
                           orientation=np.array([True, False]))
        self.after = dict(self.report, exterior_cloth=1)
        self.proposal = dict(self.before, crossings=np.array([[2, 3], [4, 5]]),
                             exterior=np.array([0]))

    def test_only_existing_visible_pairs_can_remain(self):
        self.assertTrue(improves(self.report, self.before, self.after, self.proposal))
        for change in (dict(exterior=np.array([1])),
                       dict(crossings=np.array([[2, 3], [6, 7]])),
                       dict(orientation=np.array([False, True])),
                       dict(body_centres=2)):
            self.assertFalse(improves(self.report, self.before, self.after,
                                      dict(self.proposal, **change)))

    def test_seam_and_depth_guards_still_apply(self):
        for change in (dict(open_seams=1), dict(deepest_body_probe_mm=.21)):
            self.assertFalse(improves(self.report, self.before, dict(self.after, **change),
                                      self.proposal))


class MirroredPanels(unittest.TestCase):
    def setUp(self):
        # The two triangles overlap across the centre plane. The second
        # triangle slopes through the first, so this is a true intersection.
        self.xyz = np.array([[-1., 0., 0.], [2., 0., 0.], [1., 3., 0.],
                             [1., 0., -1.], [-2., 0., -1.], [-1., 3., 2.]])
        self.t = np.arange(6).reshape(2, 3)

    def split(self, locked=()):
        return split_opposed_panels(
            self.xyz, self.xyz, self.t, np.array([5, 8]), np.array([[0, 1]]),
            np.arange(6), np.arange(6), np.array(locked, dtype=int))

    def test_mirrored_move_keeps_the_panel_shape(self):
        out = self.split()
        self.assertTrue((out[:3, 0] > 0.).all())
        self.assertTrue((out[3:, 0] < 0.).all())
        np.testing.assert_allclose(np.diff(out[self.t], axis=1),
                                   np.diff(self.xyz[self.t], axis=1))

    def test_pinned_or_asymmetric_panels_do_not_move(self):
        self.assertIs(self.split([0]), self.xyz)
        self.xyz[3:, 0] += .5
        self.assertIs(self.split(), self.xyz)

    def test_wide_move_requires_clearance_and_bounded_strain(self):
        from unittest.mock import patch
        body = dict(targetPosition=self.xyz, bodyTriangles=self.t)
        out = self.split()
        with patch('v4_deformation.signed_samples', return_value=np.ones(6)) as signed:
            self.assertTrue(panel_shape_safe(self.xyz, out, self.t, body))
            signed.return_value[2] = -.01
            self.assertFalse(panel_shape_safe(self.xyz, out, self.t, body))
            signed.return_value[:] = 1.
            out[0, 1] += 4.
            self.assertFalse(panel_shape_safe(self.xyz, out, self.t, body))


class SkinContact(unittest.TestCase):
    def setUp(self):
        # A 4x4 grid with free interior vertices and a pinned perimeter.
        points = np.array([(x, y, 0.) for y in range(0, 16, 5) for x in range(0, 16, 5)])
        ids = [[i, i + 1, i + 5, i + 4] for i in range(11) if i % 4 != 3]
        faces = np.array(ids)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
        self.pos = points[faces]
        self.cloth = self.pos[8:10] - [0., 0., .35]

    def test_only_new_occlusion_moves_supported_skin(self):
        prior = self.pos - [0., 0., .8]
        out, deep = _contact_fit(self.pos, prior, self.cloth, self.pos)
        self.assertEqual(len(deep), 0)
        self.assertTrue((out[8:10, :, 2] <= -.34).all())
        edge = np.isin(self.pos[:, :, :2], [0., 15.]).any(2)
        np.testing.assert_array_equal(out[edge], self.pos[edge])
        unchanged, _ = _contact_fit(self.pos, self.pos, self.cloth, self.pos)
        np.testing.assert_array_equal(unchanged, self.pos)

    def test_expansion_does_not_emit_detached_flecks(self):
        tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        pos = np.concatenate((tri, tri * .1 + 2., tri * .1 + 4.))
        uv = pos[:, :, :2]
        parent, bc = _remove_flecks(pos, np.arange(3), np.tile(np.eye(3), (3, 1, 1)),
                                    uv, make_mask(uv[[0, 2]]))
        np.testing.assert_array_equal(parent, [0, 2])
        self.assertEqual(len(bc), 2)


class SkinCoverage(unittest.TestCase):
    def test_uv_split_needs_physical_evidence_and_respects_contact(self):
        uv = np.array([[[0., 0.], [.02, 0.], [0., .02]]])
        chart = np.concatenate([uv, uv + [.06, 0], uv + [0, .06]])
        p = np.array([[[0., 0., 0.], [8., 0., 0.], [0., 8., 0.]]])
        body = np.concatenate([p, p + [8, 0, 0], p + [0, 0, 50]])
        cloth = np.array([[[11., -10., -10.], [11., 20., -10.], [11., 0., 10.]]])
        def cut(prior):
            return cut_fitting_skin(uv, chart, body, body, chart, cloth, prior=prior)
        self.assertEqual(set(cut(None)['parent']), {0})
        result = cut(body[:2])
        self.assertEqual(set(result['parent']), {0, 1})
        x = result['position'][result['parent'] == 1, :, 0]
        self.assertTrue(np.all((x.max(1) < 11.) | (x.min(1) > 11.)))
        self.assertTrue(np.all(np.linalg.det(result['bary']) > 0))


    def test_long_af_cell_needs_more_than_its_centroid(self):
        # The centre of the second face is 4.5 mm past the last skin edge.
        # Its leading edge is supported. A remote third face must stay out.
        chart = np.array([[[0., 0.], [.02, 0.], [0., .02]]])
        charts = np.concatenate([chart, chart + [.2, 0], chart + [0., .2]])
        part = np.array([[[0., 0., 0.], [0., 6., 0.], [-12., 0., 0.]]])
        near = np.array([[[.5, 0., 0.], [12.5, 0., 0.], [.5, 6., 0.]]])
        body = np.concatenate([part, near, near + [0., 0., 50.]])
        result = cut_fitting_skin(chart, charts, body, body, charts, part + 100., prior=part)
        self.assertEqual(set(result['parent']), {0, 1})


if __name__ == '__main__':
    unittest.main()
