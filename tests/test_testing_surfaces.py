"""V5 checks for physical seams, material shading and closed shoes."""

import ctypes as ct
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parents[1] / "runtime" / "v5"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    import footwear
    import surface_normals


class PanelRays(unittest.TestCase):
    def test_escape_receives_full_addresses_and_fractional_limit(self):
        # Exercise ctypes even when the packaged native library is unavailable.
        # Use a second function pointer without a prototype, as CDLL does.
        P, I = ct.c_void_p, ct.c_int
        signature = ct.CFUNCTYPE(I, P, I, P, P, I, ct.c_double, P, P)
        calls = []

        @signature
        def escape(body, faces, points, directions, count, limit, dist, index):
            calls.append((body, faces, points, directions, count, limit))
            ct.cast(dist, ct.POINTER(ct.c_double))[0] = 3.5
            ct.cast(index, ct.POINTER(I))[0] = 0
            return 0

        raw = ct.CFUNCTYPE(I)(ct.cast(escape, P).value)
        unbend = SimpleNamespace(unit=None, normal=None, length=None)
        with patch.dict(sys.modules, unbend=unbend), patch.object(ct, "CDLL", return_value=SimpleNamespace(escape=raw)):
            hits = runpy.run_path(str(HERE / "panel_exit.py"))["hits"]
        triangles = np.zeros((1, 3, 3))
        points = np.ones((1, 3))
        directions = np.array([[0., 0., 1.]])
        distance, face = hits(triangles, points, directions, 4.25)
        self.assertEqual(calls, [(triangles.ctypes.data, 1, points.ctypes.data, directions.ctypes.data, 1, 4.25)])
        np.testing.assert_array_equal(distance, [3.5])
        np.testing.assert_array_equal(face, [0])


class ClearanceStep(unittest.TestCase):
    def test_bounded_orientation_step_shares_work_before_rejecting(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]), patch.dict(
            sys.modules, scoring=SimpleNamespace(), race=SimpleNamespace(pbd={})
        ):
            correct = runpy.run_path(str(HERE / "unbend.py"))["correct"]
            x = np.array([[-16., 0., 0.], [16., 0., 0.], [0., 3., 0.]])
            ref = dict(x=x.copy(), t=np.arange(3).reshape(1, 3), active=np.ones(1, bool), names=["test"])
            z = dict(ref, x=x, parent=np.array([0]), source=np.array([0]),
                     sample=np.repeat(np.arange(3)[:, None], 3, 1), sw=np.tile([1., 0., 0.], (3, 1)))
            # The unconstrained step would displace the tip by over 5 mm.
            # The base can share the motion without crossing the same bound.
            x[2, 1] = -8.
            moved, meta = correct(z, ref, np.empty(0, int), expand=True)
            self.assertEqual((meta["start"], meta["end"]), (1, 0))
            self.assertLessEqual(meta["maxCorrection"], 5.)
            self.assertTrue(np.all(moved["x"][:2, 1] < -2.))
            # If even a shared step cannot fit the bound, retain the guard.
            x[2, 1] = -12.
            unchanged, meta = correct(z, ref, np.empty(0, int), expand=True)
            np.testing.assert_array_equal(unchanged["x"], x)
            self.assertEqual(meta["end"], 1)

    def test_cut_fan_can_recover_without_moving_original_samples(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]), patch.dict(
            sys.modules, scoring=SimpleNamespace(), race=SimpleNamespace(pbd={})
        ):
            correct = runpy.run_path(str(HERE / "unbend.py"))["correct"]
            source = np.array([[0., 0., 0.], [12., 0., 0.], [0., 12., 0.]])
            ref = dict(x=source, t=np.array([[0, 1, 2]]), active=np.ones(1, bool), names=["test"])
            z = dict(x=np.vstack((source, [4., -0.3, 0.])), t=np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]),
                     parent=np.array([0]), source=np.zeros(3, int), active=np.ones(3, bool),
                     sample=np.repeat(np.arange(3)[:, None], 3, 1), sw=np.tile([1., 0., 0.], (3, 1)))
            moved, meta = correct(z, ref, np.arange(3), expand=True, wide=True)
            np.testing.assert_array_equal(moved["x"][:3], source)
            self.assertGreater(moved["x"][3, 1], 0.)
            self.assertEqual((meta["start"], meta["end"], meta["remain"]), (1, 0, 0))

    def test_protected_pressure_preserves_the_crossed_triangulation(self):
        src = dict(x=np.eye(3), t=np.array([[0, 1, 2]]), active=np.array([True]),
                   sample=np.arange(3)[:, None], sw=np.ones((3, 1)), outerLength=24.)
        cuts = []

        def split(g, *args, **kw):
            cuts.append(g)
            return g

        def hits(faces):
            return np.array([0]), np.array([0]), np.array([1.])

        def unique(x):
            return np.arange(len(x)), np.arange(len(x))

        shell = SimpleNamespace(split=split, unique=unique, vd=SimpleNamespace(normals=lambda x: None))
        with patch.dict(sys.modules, shell_fit=shell, material_barrier=SimpleNamespace(contacts=hits),
                        continuous=SimpleNamespace(corners=None), fit=SimpleNamespace(pack=None),
                        unbend=SimpleNamespace(dot=None, length=None)):
            inflate = runpy.run_path(str(HERE / "warp_field.py"))["inflate"]
            # With a crossed cell the entire patch must be immobile, even
            # when no authored sample is pinned. No new edges may be cut.
            self.assertIs(inflate(src, np.array([], int), src, preserve_contacts=True), src)
            self.assertEqual(len(cuts), 0)
            self.assertIs(inflate(src, np.arange(3), src), src)
            self.assertEqual(len(cuts), 1)

    def test_outer_pressure_uses_a_guard_only_after_a_cloth_rejection(self):
        src = dict(x=np.eye(3), t=np.array([[0, 1, 2]]), active=np.array([True]),
                   parent=np.array([0]), source=np.array([0]), metrics=[30., 40., 6., 0., 0.])
        calls = []

        def push(g, *args, preserve_contacts=False, **kw):
            calls.append(preserve_contacts)
            return dict(g, metrics=retry if preserve_contacts else trial)

        def unchanged(g, *args, **kw):
            return g, {}

        policy = SimpleNamespace(
            conditions=lambda g, *_: (np.asarray(g["metrics"]), None, np.zeros(1, bool)),
            feasible=lambda a, b: (b[0] <= a[0]).all(),
        )
        with patch.dict(sys.modules, material_policy=policy, unbend=SimpleNamespace(correct=unchanged),
                        source_surface=SimpleNamespace(exposed_zone=lambda *_: np.ones(3)),
                        warp_field=SimpleNamespace(inflate=push)):
            attempt = runpy.run_path(str(HERE / "retained_panel.py"))["attempt"]
        sheet = SimpleNamespace(c=SimpleNamespace(stock=None), correct=unchanged)
        for trial, retry, modes, accepted in [
            ([0., 0., 5., 0., 0.], None, [False], True),
            ([0., 0., 7., 0., 0.], [0., 0., 6., 0., 0.], [False, True], True),
            ([0., 0., 7., 0., 0.], [0., 0., 6., 1., 0.], [False, True], False),
            ([0., 0., 7., 1., 0.], None, [False], False),
        ]:
            calls.clear()
            out, _, result = attempt(sheet, src, src, src, src, {"b": {}}, None, np.array([], int),
                                     False, False, 42., 24., 10., 56., {}, finished=True)
            self.assertEqual(calls, modes)
            self.assertEqual(result["applied"], accepted)
            self.assertEqual(out is not src, accepted)
            self.assertNotIn("outerSupport", out)

    def test_reversed_patch_cannot_stop_a_distant_sheet(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            import orientation
        with patch.dict(sys.modules, unbend=orientation, race=SimpleNamespace(pbd={}),
                        fit=SimpleNamespace(racepos=None)):
            barrier = runpy.run_path(str(HERE / "winding_barrier.py"))["barrier"]
            x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                          [4., 0., 0.], [5., 0., 0.], [4., 1., 0.]])
            t = np.arange(6).reshape(2, 3)
            ref = dict(x=x.copy(), t=t, active=np.ones(2, bool), names=["test"])
            q = dict(ref, parent=np.arange(2), source=np.arange(2),
                     sample=np.repeat(np.arange(6)[:, None], 3, 1),
                     sw=np.tile([1., 0., 0.], (6, 1)))
            x[2, 1] = -0.1
            restrict = barrier(q, ref, np.arange(6), x)
            step = np.zeros_like(x)
            step[2, 1] = -1.
            step[3:, 2] = 3.
            moved = restrict(x, np.arange(6), step)
            np.testing.assert_allclose(moved[:3], 0., atol=1.e-9)
            np.testing.assert_array_equal(moved[3:], step[3:])
            # Motion in the safe direction remains possible on the same cell.
            np.testing.assert_array_equal(restrict(x, np.arange(6), -step), -step)


class SkinSubdivision(unittest.TestCase):
    def test_folded_sewn_cell_moves_together_at_uv_copies(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            from skin_address import reseat

        def plane(points, *args):
            n = len(points)
            coords = (points[:, :2] + 10.) / 50.
            return (None, np.full(n, 7), np.c_[1. - coords.sum(1), coords], points, None, None)

        source = np.array([[0., 0., 0.], [8., 0., 0.], [4., 2., 0.]] * 2)
        triangles = np.arange(6).reshape(-1, 3)
        hit = source.copy()
        hit[[2, 5], 1] = -.1
        face = np.zeros(6, int)
        bc = np.zeros_like(hit)
        limb = SimpleNamespace(surface=plane, normals=lambda _: None)
        with patch.dict(sys.modules, v4_deformation=limb):
            self.assertEqual(reseat(source, triangles, np.arange(6), {}, face, bc, hit), 1)
            self.assertEqual(reseat(source, triangles, np.arange(6), {}, face, bc, hit), 0)
        np.testing.assert_array_equal(hit[:3], hit[3:])
        self.assertEqual(np.count_nonzero(face), 2)
        support = np.array([[-10., -10., 0.], [40., -10., 0.], [-10., 40., 0.]])
        np.testing.assert_allclose(bc[face == 7] @ support, hit[face == 7], atol=1.e-12)
        a, b, c = hit[:3]
        self.assertGreater(np.cross(b - a, c - a)[2], 0.)

    def test_two_nearly_coincident_pins_keep_a_closed_parent(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            from skin_nodes import insert
            from domain_boundary import closed

        face = np.array([[0., 0., 0.], [12., 0., 0.], [0., 12., 0.]])
        cut = dict(position=face[None], bary=np.eye(3)[None], parent=np.array([0]),
                   normal=np.tile([0., 0., 1.], (1, 3, 1)), uv=face[None, :, :2])
        a = np.array([.05, .28, .67])
        b = np.array([5.e-9, 1.5e-7, 1. - 1.55e-7]) @ np.vstack([np.eye(3)[:2], a])
        address = np.array([a, b])
        pins = {tuple(v): {"j": 255} for v in address @ face}
        nearest = SimpleNamespace(closest_surface=lambda *_: (np.zeros(2), np.zeros(2, int), address))
        with patch.dict(sys.modules, v4_skin_export=nearest):
            out, _, _ = insert(cut, pins)
        closed([0], out["parent"], out["bary"])
        self.assertEqual(len(out["position"]), 3)
        self.assertAlmostEqual(np.linalg.det(out["bary"]).sum(), 1.)


class CombinedSlots(unittest.TestCase):
    def test_hidden_slot_requires_native_skin_beyond_the_shared_boundary(self):
        def patch_at(y):
            return dict(skin=True, positions=np.array([[0., y, 0.], [1., y, 0.], [0., y, 1.]]),
                        triangles=np.arange(3).reshape(1, 3))

        def closest(centers, faces):
            return np.abs(centers[:, 1] - faces[0, 0, 1]), None, None

        meshes = []
        inputs = SimpleNamespace(selected=None, end=None, decode=lambda _: meshes)
        with patch.dict(sys.modules, body_inputs=inputs, footwear=footwear,
                        fixed_connections=SimpleNamespace(PARENT={}, bank=None),
                        compare_af_bases=SimpleNamespace(closest_surface=closest),
                        native_visibility=SimpleNamespace(variant_visible=None),
                        profile_geometry=SimpleNamespace(pack=None)):
            supplied = runpy.run_path(str(HERE / "terminal_input.py"))["supplied_skin"]
            native = dict(_top=patch_at(10.), _dwn=patch_at(4.), _glv=patch_at(18.), _sho=patch_at(0.))
            item = dict(slot="_top", mask=1023, nativeEvidence=dict(verified=True))
            extra = ["_dwn", "_glv", "_sho"]
            cfg = dict(snapshot="example")
            self.assertEqual(supplied(item, cfg, extra, native), [])
            # Equidistant samples at the waist belong to the host.
            meshes.extend([patch_at(10.), patch_at(7.)])
            self.assertEqual(supplied(item, cfg, extra, native), [])
            meshes.extend([patch_at(4.), patch_at(18.)])
            self.assertEqual(supplied(item, cfg, extra, native), ["_dwn", "_glv"])
            meshes.append(patch_at(0.))
            self.assertEqual(supplied(item, cfg, extra, native), extra)

    def test_detached_equipment_uses_only_native_supports_in_the_same_tree(self):
        with patch.dict(sys.modules, body_inputs=SimpleNamespace(selected=None)):
            hosts = runpy.run_path(str(HERE / "extra.py"))["shared_hosts"]
        joints = ["root", "spine", "left", "right", "leg"]
        roots = {"a": "cape", "b": "cape", "c": "plate", "d": "unknown"}
        names = np.array([*joints, *roots])
        w = np.zeros((5, len(names)))
        for i, cols in enumerate([[2, 5], [3, 6], [4, 7], [8], [0, 1]]):
            w[i, cols] = 1. / len(cols)
        self.assertEqual(hosts(roots, names, w, joints, [-1, 0, 1, 1, 0]),
                         {"a": "spine", "b": "spine", "c": "leg"})

    def test_add_only_regions_replaced_by_this_item(self):
        with patch.dict(sys.modules, body_inputs=SimpleNamespace(selected=None, end=None),
                        fixed_connections=SimpleNamespace(PARENT={}, bank=None),
                        profile_geometry=SimpleNamespace(pack=None)):
            embedded = runpy.run_path(str(HERE / "terminal_input.py"))["embedded"]

        self.assertEqual(embedded(dict(slot="_top")), [])
        self.assertEqual(embedded(dict(slot="_top", eq=0x301)), [])
        self.assertEqual(embedded(dict(slot="_top", eq=0x101)), ["_glv"])
        self.assertEqual(embedded(dict(slot="_top", eq=0x210201)), ["_dwn"])
        self.assertEqual(embedded(dict(slot="_top", eq=0x10001)), ["_dwn", "_glv", "_sho"])
        self.assertEqual(embedded(dict(slot="_top", eq=0x10301)), [])
        self.assertEqual(embedded(dict(slot="_dwn", eq=0x10001)), ["_sho"])
        self.assertEqual(embedded(dict(slot="_dwn", eq=0x210001)), [])
        for slot in ("_glv", "_sho"):
            self.assertEqual(embedded(dict(slot=slot, eq=0x10001)), [])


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

    def test_skinless_shoe_requires_a_closed_front_and_widespread_pressure(self):
        cuff = footwear.shell(self.x[self.t])[3]
        tip = np.full((24, 3), [80., 85., -100.]) @ footwear.FRAME.T
        band = self.shoe[::2][:24, 0]
        closed = np.concatenate([self.shoe, np.stack([np.roll(band, -1, 0), band, tip], 1)])
        gap = [0.]

        def pressure(points, *_):
            distance = np.full(len(points), gap[0])
            distance[0] = 8.
            return (distance,)

        with patch.dict(sys.modules, v4_deformation=SimpleNamespace(normals=lambda _: None, surface=pressure)):
            self.assertIsNone(footwear.enclosed(self.x, closed, cuff))
            gap[0] = 5.
            self.assertIsNone(footwear.enclosed(self.x, self.shoe, cuff))
            self.assertIsNone(footwear.enclosed(self.x, closed[1:], cuff))
            outer, live, _, locked = footwear.enclosed(self.x, closed, cuff)
        self.assertTrue(live.all())
        np.testing.assert_array_equal(outer, closed)
        np.testing.assert_array_equal(locked, cuff)

    def test_separate_shank_can_cover_a_high_rear_rim_but_an_open_toe_cannot(self):
        cuff = np.array([[[0., 100., 2.], [1., 100., 2.]]])
        x = np.array([[0., 0., 0.], [0., 0., 100.]])
        shell = np.array([[-5., 0., 0.], [5., 0., 0.], [5., 0., 90.], [-5., 0., 90.],
                          [-5., 80., 0.], [5., 80., 0.], [5., 80., 25.], [-5., 80., 25.]])
        t = [[0, 1, 2], [0, 2, 3]]
        for i in range(4):
            j = (i + 1) % 4
            t.extend([[i, j, j + 4], [i, j + 4, i + 4]])
        shank = np.array([[[-6., 79., 3.], [6., 79., 3.], [6., 130., 3.]]])
        boot = np.vstack([shell[t], shank])
        vd = SimpleNamespace(normals=lambda _: None, surface=lambda p, *_: (np.full(len(p), 6.),))
        with patch.dict(sys.modules, v4_deformation=vd):
            self.assertIsNotNone(footwear.enclosed(x, boot, cuff))
            self.assertIsNone(footwear.enclosed(x, boot[:-1], cuff))
            self.assertIsNone(footwear.enclosed(x, boot[1:], cuff))
            boot[(boot[:, :, 1] == 80.) & (boot[:, :, 2] == 25.), 2] = 80.
            self.assertIsNone(footwear.enclosed(x, boot, cuff))

    def test_steep_last_leaves_socket_fixed(self):
        stations = np.linspace(-90., 80., 24)
        axis = np.column_stack((np.full(24, 80.), np.full(24, 110.)))
        fixed = np.percentile(self.x[:, 1], 75)
        y = footwear.follow_pitch(self.x, stations, stations * .8, axis, axis + [0., 3.], fixed)
        locked = self.x[:, 1] >= fixed
        np.testing.assert_array_equal(y[locked], self.x[locked])
        self.assertGreater(np.max(abs(y[~locked] - self.x[~locked])), 1.)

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

    def test_heel_lift_backs_off_with_the_rest_of_a_difficult_foot(self):
        for gain in (1., .8, .7, .6, .5, .4):
            lift = footwear.heel_share(gain)
            self.assertGreaterEqual(lift, 0.)
            self.assertLessEqual(lift, .5 * (1. - gain))
        self.assertLess(footwear.heel_share(.6), footwear.heel_share(.7))
        self.assertEqual(footwear.heel_share(.5), 0.)
        self.assertEqual(footwear.heel_share(.4), 0.)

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

    def test_open_knuckles_follow_the_hand_without_changing_capped_fingers(self):
        # The non-hand branch also has two joints. Names below the wrist
        # deliberately do not identify any particular finger.
        rig = np.array(["j_te_l", "open", "end", "covered", "tip", "other", "aux"])
        x = np.array([[0., 0., 0.], [21., 0., 0.], [0., 21., 0.]])
        goal = np.eye(len(rig))[np.repeat([1, 3, 4, 6], 3)]
        q = dict(body=dict(rigNames=rig, parents=np.array([-1, 0, 1, 0, 3, -1, 5]), names=rig),
                 x=np.tile(x, (4, 1)), t=np.arange(12).reshape(-1, 3), goal=goal,
                 free=np.ones(12, bool), dist=np.zeros(12))
        q["dist"][2] = 10.
        np.testing.assert_array_equal(self.solver.knuckle_contact(rig, q), [1., 1.] + [0.] * 10)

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
            import shell_fit
        self.shell = shell_fit
        self.fit = chordal_clearance
        self.fit.matrices = lambda out, *_: [None] * 6 + [np.zeros(len(out["t"]), bool)]
        self.fit.contacts = lambda _: (np.empty(0, int), np.empty(0, int), None)

    def trial(self, length, count=1, locked=False, refine_seams=True, preserve_contacts=False):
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
        result = self.fit.contour(
            g, {}, np.arange(count), h, b, [], report, refine_seams=refine_seams,
            preserve_contacts=preserve_contacts,
        )
        np.testing.assert_array_equal(result["x"][t[:, 0]], x[t[:, 0]])
        np.testing.assert_array_equal(result["w"][t[:, 0]], g["w"][t[:, 0]])
        return result

    def test_folded_edge_selection_matches_emitted_uv_copies(self):
        x = np.array([[0., 0., 0.], [12., 0., 0.], [0., 14., 0.]] * 2)
        z = dict(x=x, t=np.arange(6).reshape(2, 3), uv=x[:, :2], slotVertex=np.array([0, 1]),
                 w=np.full((6, 1), 255, np.uint8), active=np.ones(2, bool),
                 typ=np.zeros(2, int), source=np.arange(2))
        chosen = []

        def paired(x, a, c, seed, active):
            chosen.extend((x[a[seed]] + x[c[seed]]) * 0.5)
            self.assertEqual(int(active.sum()), 2)
            return seed

        out = self.shell.split(z, None, None, 7., 1., sewn=np.arange(6), select=paired)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(len(out["x"]) - len(x), 2 * len(chosen))
        for point in chosen:
            self.assertEqual(int((out["x"] == point).all(1).sum()), 2)
        self.assertFalse((out["x"] == [6., 0., 0.]).all(1).any())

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

    def test_only_a_contact_rejection_can_retry_and_clearance_remains_required(self):
        g = np.array([1., 1., 4., 0., 0.])
        policy = SimpleNamespace(conditions=lambda z, *_: (z, None, None),
                                 feasible=lambda old, new: bool((new[0] <= old[0]).all()))
        for cloth, skin, attempts, accepted in [
            (4., 0., 1, True), (5., 0., 2, True), (5., 2., 2, False), (3., 2., 1, False),
        ]:
            modes = []

            def trial(z, _ref, _pin, _h, _b, _routes, metrics, **opts):
                keep = opts.get("preserve_contacts", False)
                modes.append(keep)
                metrics.update(shifted=0, retained=0, subdivided=2 if keep else 3)
                return np.array([skin, 1., 4. if keep else cloth, 0., 0.])

            with patch.dict(sys.modules, material_policy=policy), patch.object(self.fit, "contour", trial):
                out = self.fit.apply(g, None, None, None, None, None, {})
            self.assertEqual(modes, [False, True][:attempts])
            self.assertEqual(out is not g, accepted)

    def test_existing_contact_retains_its_cells_and_allows_a_distant_cut(self):
        def contacts(_):
            return np.array([0]), np.array([1]), None
        self.fit.contacts = contacts
        out = self.trial(24., count=3, preserve_contacts=True)
        split = np.bincount(out["source"])
        np.testing.assert_array_equal(split[:2], [1, 1])
        self.assertGreater(split[2], 1)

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
