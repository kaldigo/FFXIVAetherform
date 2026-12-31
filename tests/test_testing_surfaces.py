"""V5 checks for physical seams, material shading and closed shoes."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parents[1] / "runtime" / "v5"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import footwear
    import surface_normals


class Shading(unittest.TestCase):
    def setUp(self):
        # Adjacent UV charts. Make one triangle very thin so that an area
        # average would let one side of the seam dictate both normals.
        self.x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [0., 0., 0.], [0., 1., 0.], [-0.01, 0., 0.01]])
        self.t = np.arange(6).reshape(2, 3)
        self.source = self.x[self.t].copy()
        self.authored = np.broadcast_to([0., 0., 1.], (2, 3, 3)).copy()

    def evaluate(self):
        return surface_normals.normals(self.x, self.t, self.source, self.authored)

    def test_continuous_shading_across_material_coordinates(self):
        x = self.x.copy()
        normals = self.evaluate()
        np.testing.assert_array_equal(normals[[0, 2]], normals[[3, 4]])
        np.testing.assert_allclose(normals[0], [np.sin(np.pi/8), 0., np.cos(np.pi/8)])
        np.testing.assert_array_equal(self.x, x)

    def test_hard_split_retained(self):
        self.authored[1] = [1., 0., 0.]
        np.testing.assert_allclose(self.evaluate()[0], [0., 0., 1.])

    def test_distinct_layers_touching_after_fit(self):
        self.source[1] += [0., 0., 0.75]
        np.testing.assert_allclose(self.evaluate()[0], [0., 0., 1.])

    def test_folded_back_faces_cannot_cancel_front(self):
        self.x[5] = [1., 0., 0.]
        np.testing.assert_allclose(self.evaluate()[[0, 3]], [[0., 0., 1.], [0., 0., -1.]])

    def test_close_cuts_on_smooth_cloth_respect_source_creases(self):
        # The same fan at large scale supplies its unfiltered normal.
        xy = np.mgrid[-2:3, -2:3].reshape(2, -1).T.astype(float)
        x = np.c_[xy, np.zeros(len(xy))]
        x[12, 2] = 0.62
        cells = np.array([i for i in range(20) if i % 5 != 4])
        t = (cells[:, None] + [0, 5, 6, 0, 6, 1]).reshape(-1, 3)
        src = np.c_[xy, np.zeros(len(xy))][t]
        authored = np.broadcast_to([0., 0., 1.], src.shape).copy()
        long = surface_normals.normals(20. * x, t, src * 20., authored)
        short = surface_normals.normals(x, t, src, authored)
        self.assertGreater(short[13, 2], long[13, 2])
        self.assertGreater(np.sum(short * long, axis=1).min(), np.cos(np.deg2rad(8.)))
        authored[t == 12] = [0.8, 0., 0.6]
        hard = surface_normals.normals(x, t, src, authored)
        np.testing.assert_allclose(hard[13], long[13])


def shell_mesh(pitch):
    """A synthetic foot, open at the ankle and rounded at the toe."""
    steps = 28
    angle = np.arange(24) * (2 * np.pi / 24)
    axis = np.linspace(-100., 80., steps)
    extend = np.clip((axis + 45.) / 100., 0., 1.)
    radius = np.sqrt(1. - np.clip((axis - 50.) / 31., 0., 1.) ** 2)
    rings = np.stack([
        80. + 30. * radius[:, None] * np.cos(angle),
        (85. + (45. + pitch) * extend)[:, None] + 26. * radius[:, None] * np.sin(angle),
        np.broadcast_to(axis[:, None], (steps, len(angle))),
    ], axis=2)
    tip = np.array([80., 130. + pitch, 81.])
    x = np.vstack((rings.reshape(-1, 3), tip)) @ footwear.FRAME.T
    t = []
    for j in range(steps):
        for i in range(len(angle)):
            a = j * len(angle) + i
            b = j * len(angle) + (i + 1) % len(angle)
            if j == steps - 1:
                t.append([a, b, len(x) - 1])
            else:
                t.extend([[a, b, b + len(angle)], [a, b + len(angle), a + len(angle)]])
    return x, np.asarray(t)


class ShoeLast(unittest.TestCase):
    def setUp(self):
        self.x, self.t = shell_mesh(0.)
        self.shoe = shell_mesh(-13.)[0][self.t]
        self.skin = (self.shoe.mean(1) @ footwear.FRAME)[:, 2] < 17.

    def test_closed_toe_with_shared_ankle(self):
        # One material's shared vertices have been rounded independently.
        self.shoe[self.skin, :, 2] += 0.002
        y, cuff = footwear.pose(self.x, self.t, self.shoe, self.skin)
        locked = self.x[:, 1] >= cuff
        np.testing.assert_array_equal(y[locked], self.x[locked])
        # A separate ankle band below the connector stays on its support.
        shank = ~locked & (self.x[:, 1] >= cuff - 0.2 * (cuff - self.shoe[:, :, 1].min()))
        self.assertTrue(shank.any())
        np.testing.assert_array_equal(y[shank], self.x[shank])
        np.testing.assert_array_equal(y[:24], self.x[:24])
        self.assertGreater(self.x[-1, 2], self.shoe[:, :, 2].max())
        self.assertLess(y[-1, 2], self.shoe[:, :, 2].max())
        n = np.broadcast_to([0., 1., 0.], self.x.shape).copy()
        moved = footwear.transport_normals(self.x, y, self.t, n, locked)
        np.testing.assert_array_equal(moved[locked], n[locked])
        np.testing.assert_allclose(np.linalg.norm(moved, axis=1), 1.)

    def test_exposed_toes_and_open_shell_are_skipped(self):
        self.assertIsNone(footwear.pose(self.x, self.t, self.shoe, ~self.skin))
        self.assertIsNone(footwear.pose(self.x, self.t, self.shoe[:-2], self.skin[:-2]))
        self.assertIsNone(footwear.pose(self.x, self.t, self.shoe, self.skin & False))

    def test_long_toe_box_does_not_stretch_the_foot_to_fill_it(self):
        shoe = self.shoe @ footwear.FRAME
        shoe[:, :, 2] += 70. * footwear.ramp((shoe[:, :, 2] + 10.) / 90.)
        y, cuff = footwear.pose(self.x, self.t, shoe @ footwear.FRAME.T, self.skin)
        original = (self.x @ footwear.FRAME)[:, 2]
        fitted = (y @ footwear.FRAME)[:, 2]
        self.assertLessEqual(fitted.max() - original.max(), 0.1 * np.ptp(original))
        self.assertGreater(fitted.max(), original.max())
        locked = self.x[:, 1] >= cuff
        np.testing.assert_array_equal(y[locked], self.x[locked])

    def test_heel_reserve_preserves_the_sole_and_already_tight_sections(self):
        # The exposed instep crosses the angular boundary at ray zero.
        cover = np.ones((24, 128))
        cover[:, :24] = 0.
        radius = np.full_like(cover, 20.)
        cavity = radius + 6.
        cavity[:, 24:26] = [20., 19.]
        reserve = footwear.heel_reserve(cavity, radius, cover)
        np.testing.assert_array_equal(reserve[:, 24:26], 0.)
        # Leave the rear panel alone an eighth of a turn from the lip.
        self.assertLess(reserve[:, 40].max(), 0.05)
        np.testing.assert_allclose(reserve[:, 76], 0., atol=1.e-10)
        np.testing.assert_allclose(reserve[:, [26, -1]], 8.)
        self.assertTrue(np.all((reserve >= 0.) & (reserve <= 8.)))

    def test_hidden_variant_cannot_close_a_toe(self):
        # Only the last two triangles belong to the optional toe cap.
        # The index offset starts in a shared buffer, not at zero.
        start = 21
        tables = dict(Attributes=["atr_sv_a", "atr_sv_b"],
                      SubMeshes=[{}, {}, dict(IndexOffset=start + self.t.size - 6, IndexCount=6)])
        desc = dict(subMeshStart=1, subMeshCount=2, startIndex=start)
        meta = dict(sha256="abc", tables=tables, levels=[dict(meshes=[desc])])
        evidence = dict(verified=True, sourceHash="abc", submeshMasks=[0, 1, 2])
        item = dict(path="snapshot.json", mask=1, nativeEvidence=evidence)
        mesh = dict(mesh=0, triangles=self.t)
        with patch.object(sys, "path", [str(HERE.parent / "refit"), *sys.path]), \
                patch.object(Path, "read_bytes", return_value=json.dumps(meta).encode()):
            footwear.active_triangles(item, [mesh])
        t = mesh["triangles"]
        np.testing.assert_array_equal(t, self.t[:-2])
        self.assertIsNone(footwear.pose(self.x, self.t, self.shoe[:len(t)], self.skin[:len(t)]))

    def test_partial_section_does_not_depend_on_triangle_order(self):
        # Only the side walls intersect this section. One is shoe, one skin.
        def wall(x):
            a, b, c, d = [[x, y, z] for y, z in ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))]
            return [[a, b, c], [c, d, a]]

        tri = np.array(wall(-5.) + wall(5.)) @ footwear.FRAME.T
        skin = np.array([False, False, True, True])
        _, radius, cover = footwear.sections(tri, [0.], skin)
        _, flipped_radius, flipped_cover = footwear.sections(tri[::-1], [0.], skin[::-1])
        np.testing.assert_allclose(radius, flipped_radius)
        np.testing.assert_allclose(cover, flipped_cover)
        np.testing.assert_allclose(cover[0, ::32], [0., 0.5, 1., 0.5])

    def test_inverted_foot_cannot_be_accepted(self):
        y = self.x.copy()
        y[[25, 26]] = y[[26, 25]]
        n = np.broadcast_to([0., 1., 0.], self.x.shape)
        self.assertIsNone(footwear.transport_normals(self.x, y, self.t, n, self.x[:, 1] > 110.))


class FittedMovement(unittest.TestCase):
    def setUp(self):
        # Exercise the real surface operator without a body manifest or
        # motion library. The panel has just two possible influences.
        def pack(w):
            first = np.rint(255. * w[:, 0] / w.sum(1))
            return np.c_[first, 255. - first].astype(np.uint8)

        dependencies = dict(
            scoring=SimpleNamespace(),
            fit=SimpleNamespace(pack=pack),
            panel_response=SimpleNamespace(coordinates=None, basis=None),
            plate_support=SimpleNamespace(pairs=lambda _: np.empty((0, 2), int)),
            skirt_span=SimpleNamespace(measure=None),
        )
        with patch.object(sys, "path", [str(HERE), *sys.path]), patch.dict(sys.modules, dependencies):
            for name in ("sheet_curvature", "free_response", "material_stencil", "unbend", "orientation"):
                sys.modules.pop(name, None)
            import sheet_curvature
        self.solver = sheet_curvature

    def panel(self, distance, *, free=(0,), chain=1., rigid=0., extra=0.):
        idx = np.arange(4)
        w = np.tile([1., 0.], (4, 1))
        q = dict(
            x=np.array([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.], [4., 4., 0.]]),
            t=np.array([[0, 1, 2], [1, 3, 2]]), head=idx, alias=idx,
            w=w, goal=1. - w, dist=np.full(4, distance), chain=np.full(4, chain),
            region=np.array(["lower", "legl"]), hanging=np.zeros(4),
            free=np.isin(idx, free), rigid=np.full(4, rigid), extra=np.full(4, extra),
            body=dict(rigNames=[], bind=np.empty((0, 4, 4))),
        )
        z = dict(w=(w * 255).astype(np.uint8), names=["pelvis", "thigh"])
        out = self.solver.resolve(z, q, "_dwn", {})
        np.testing.assert_array_equal(out["w"][~q["free"]], z["w"][~q["free"]])
        np.testing.assert_array_equal(out["w"].sum(1), 255)
        return out["w"][:, 1]

    def test_contact_and_release(self):
        self.assertEqual(self.panel(3.)[0], 255)
        self.assertEqual(self.panel(7.)[0], 0)
        self.assertEqual(self.panel(2., chain=0.7)[0], 0)
        self.assertEqual(self.panel(2., rigid=1.)[0], 0)
        self.assertEqual(self.panel(2., extra=1.)[0], 0)

    def test_release_sharp_gradient_at_fixed_edge_only(self):
        flat = self.panel(5., free=np.arange(4))
        self.assertTrue(np.all(np.abs(flat.astype(float) - 127.5) <= 0.5))
        edged = self.panel(5.)
        self.assertGreater(edged[0], 0)
        self.assertLess(edged[0], flat[0])


class SurfaceClearance(unittest.TestCase):
    def setUp(self):
        # A ridge peaking two mm from the sewn origin.
        # Its midpoint and both ends are clear on a 24 mm chord.
        self.plateau = 2.

        def sample(points, body, normals):
            ridge = np.clip(np.minimum(points[:, 0], self.plateau + 2. - points[:, 0]) / 2., 0., 1.)
            gap = points[:, 2] - ridge
            axis = np.broadcast_to([0., 0., 1.], points.shape)
            return abs(gap), np.zeros(len(gap), int), np.roll(axis, 1, 1), points, axis, gap

        # Use the actual seam solver and tessellator without loading game
        # resources. The synthetic body has one bone and no orientation loss.
        field = SimpleNamespace(surface=sample, normals=lambda _: None)
        single = SimpleNamespace(pack=lambda w: np.full((len(w), 1), 255, np.uint8))
        dependencies = dict(scoring=SimpleNamespace(), v4_deformation=field, free_response=single, fit=single)
        with patch.object(sys, "path", [str(HERE), *sys.path]), patch.dict(sys.modules, dependencies):
            for name in ("chordal_clearance", "shell_fit", "material_barrier", "unbend", "orientation"):
                sys.modules.pop(name, None)
            import chordal_clearance
        self.fit = chordal_clearance
        self.fit.matrices = lambda out, *_: [None] * 6 + [np.zeros(len(out["t"]), bool)]
        self.fit.contacts = lambda _: (np.empty(0, int), np.empty(0, int), None)

    def trial(self, length, count=1, locked=False, refine_seams=True):
        t = np.arange(3 * count).reshape(-1, 3)
        x = np.array([[0., 0., 0.], [length, 0., length / 5.], [length, 2., length / 5.]])
        x = np.vstack([x + [0., 10. * i, 0.] for i in range(count)])
        h = dict(uv=x[:, :2], t=t)
        b = dict(x=x, t=t, w=np.ones((len(x), 1)), names=["test"])
        g = dict(x=x, t=t, active=np.ones(count, bool), sample=t[:, :1], sw=np.ones((count, 1)),
                 parent=np.arange(count), source=np.arange(count), typ=np.zeros(count, int),
                 uv=h["uv"], names=b["names"], w=np.full((len(x), 1), 255, np.uint8))
        if locked:
            g["slotVertex"] = t.ravel()
        report = {}
        result = self.fit.contour(g, {}, np.arange(count), h, b, [], report, refine_seams=refine_seams)
        np.testing.assert_array_equal(result["x"][t[:, 0]], x[t[:, 0]])
        np.testing.assert_array_equal(result["w"][t[:, 0]], g["w"][t[:, 0]])
        return result

    def test_lip_between_clear_endpoint_and_midpoint(self):
        out = self.trial(24.)
        self.assertGreater(len(out["x"]), 3)
        cuts = out["x"][3:]
        self.assertTrue(np.all(cuts[:, 2] * 2. / cuts[:, 0] > 1.))
        self.assertTrue(np.all(cuts[:, 0] <= 2.))

    def test_broad_curve_keeps_midpoint_support(self):
        self.plateau = 6.
        cuts = self.trial(24.)["x"][3:]
        self.assertTrue(len(cuts))
        np.testing.assert_allclose(cuts[:, 0], 12.)

    def test_short_spans_and_shared_socket(self):
        self.assertGreater(len(self.trial(4.)["x"]), 3)
        self.assertEqual(len(self.trial(4., locked=True)["x"]), 3)

    def test_generic_foot_does_not_impose_an_instep_on_a_boot(self):
        self.assertEqual(len(self.trial(4., refine_seams=False)["x"]), 3)
        # A broad, under-clear midpoint still needs the original support.
        self.plateau = 9.
        self.assertGreater(len(self.trial(16., refine_seams=False)["x"]), 3)

    def test_off_center_cut_crosses_a_reversed_uv_chart(self):
        # Same geometric edge, two numbered directions and two UV islands.
        x = np.array([[0., 0., 0.], [10., 0., 0.], [0., 2., 0.],
                      [10., 0., 0.], [0., 0., 0.], [0., -2., 0.]])
        t = np.arange(6).reshape(2, 3)
        uv = x[:, :2].copy()
        uv[3:] += [20., 10.]
        g = dict(x=x, t=t, w=np.full((6, 1), 255, np.uint8), uv=uv,
                 typ=np.zeros(2, int), active=np.ones(2, bool), source=np.arange(2))
        edges = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        out = self.fit.split_selected(
            g, edges, np.array([0, 1, 2, 0, 3, 4]), np.arange(5) == 0,
            fraction=np.full(5, 0.2), weld=np.array([0, 1, 2, 1, 0, 3]),
            start=np.array([0, 1, 2, 4, 5]),
        )
        np.testing.assert_allclose(out["x"][6:], [[2., 0., 0.], [2., 0., 0.]])
        np.testing.assert_allclose(out["uv"][6:], [[2., 0.], [22., 10.]])
        np.testing.assert_array_equal(np.bincount(out["source"]), [2, 2])

    def test_three_local_withdrawals_keep_unaffected_curve(self):
        # Each removal exposes a different conflict. A three-iteration
        # limit used to discard the good fourth region without checking it.
        seen = []

        def contacts(faces):
            y = faces[:, :, 1].mean(1)
            index = len(seen)
            seen.append(index)
            blocked = np.flatnonzero((y // 10) == index) if index < 3 else np.empty(0, int)
            return blocked, blocked, None

        self.fit.contacts = contacts
        out = self.trial(24., count=4)
        self.assertEqual(len(seen), 4)
        cuts = out["x"][12:]
        height = cuts[:, 2] - cuts[:, 0] / 5.
        self.assertTrue(np.allclose(height[cuts[:, 1] < 30.], 0.))
        self.assertTrue(np.all(height[cuts[:, 1] >= 30.] > 0.))


if __name__ == "__main__":
    unittest.main()
