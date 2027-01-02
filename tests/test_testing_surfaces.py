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


class WaistClearance(unittest.TestCase):
    def setUp(self):
        self.x = np.array([
            [-100., 0., -60.], [100., 0., -60.], [100., 0., 60.], [-100., 0., 60.],
            [105., 40., 0.], [125., 5., 0.], [105., 5., 20.],
        ])
        self.r = dict(
            x=self.x, t=np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]]),
            names=["j_kosi", "j_ude_a_l"], active=np.ones(3, bool),
            w=np.array([[1., 0.]] * 4 + [[0., 1.]] * 3),
        )
        self.h = dict(island=np.array([0] * 4 + [1] * 3))
        self.gap = np.array([-15., 0.7])

        def normals(faces):
            v = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        def surface(centres, body, directions):
            n = np.tile([1., 0., 0.], (len(centres), 1))
            return None, None, None, None, n, self.gap[:len(centres)]

        vd = SimpleNamespace(normals=normals, surface=surface)
        with patch.dict(sys.modules, v4_deformation=vd):
            self.unit = runpy.run_path(str(HERE / "source_clearance.py"))

    def closure(self):
        return self.unit["waist_closure"](self.r, self.h, self.x[self.r["t"]])

    def test_native_return_extends_to_its_rim_and_excludes_the_sleeve(self):
        np.testing.assert_array_equal(self.closure(), [0, 1])
        self.gap[0] = -2.
        self.assertIsNone(self.closure())
        self.gap[0] = -12.
        self.r["t"] = self.r["t"][:, ::-1]
        self.assertIsNone(self.closure())

    def test_one_sided_and_independent_waist_layers_do_not_qualify(self):
        self.x[:, 0] += 150.
        self.assertIsNone(self.closure())
        self.x[:, 0] -= 150.
        self.r["w"][4:] = [1., 0.]
        self.assertIsNone(self.closure())
        self.r["active"][2] = False
        np.testing.assert_array_equal(self.closure(), [0, 1])
        self.h["island"][0] = 1
        self.assertIsNone(self.closure())

    def test_trim_on_one_flank_is_not_a_lining(self):
        self.r["w"][4:] = [1., 0.]
        self.r["t"] = np.vstack([self.r["t"], [6, 5, 4]])
        self.r["active"] = np.ones(4, bool)
        np.testing.assert_array_equal(self.closure(), [0, 1])
        # A second copy facing the same way is not a two-sided card.
        self.r["t"][3] = [4, 5, 6]
        self.assertIsNone(self.closure())
        self.r["t"][3] = [6, 5, 4]
        # Check the whole island, even if only its tip is in the band.
        self.x[4, 1] = 145.
        self.assertIsNone(self.closure())
        self.x[4, 1] = 40.
        self.x[4, 0] = -15.
        self.gap = np.array([-15., 0.7, 0.7])
        self.assertIsNone(self.closure())

    def test_closed_front_must_cover_the_thighs_below_the_hip(self):
        closed = self.unit["continuous_front"]
        bind = np.tile(np.eye(4), (2, 1, 1))
        bind[:, 0, 3] = [-50., 50.]
        skin = np.array([[x, y, 0.] for x in (-100., 100.) for y in (0., -25., -50.)])
        body = dict(bind=bind, rigNames=np.array(["j_asi_a_l", "j_asi_a_r"]), x=skin)
        points = np.array([[x, y, 60.] for y in (10., -30., -60.) for x in (-90., 90.)])
        faces = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]])
        h = dict(t=faces, island=np.zeros(6, int), kind=np.ones(4, int))
        q = dict(x=points, t=faces, active=np.ones(4, bool), source=np.arange(4), parent=np.arange(4))
        self.assertTrue(closed(q, h, body, [0]))
        q["active"][-1] = False
        self.assertFalse(closed(q, h, body, [0]))
        q["active"][-1] = True
        h["island"][4] = 2
        self.assertFalse(closed(q, h, body, [0]))
        h["island"][4] = 0
        # A slit on either side can leave the hips and both pivots covered.
        points[-2:, 0] = [-60., 60.]
        self.assertFalse(closed(q, h, body, [0]))
        self.assertFalse(closed(q, h, {}, [0]))

    def test_blend_keeps_fixed_borders_and_disconnected_parts_exact(self):
        blend = runpy.run_path(str(HERE / "waist_panel.py"))["blend_load"]
        t = np.array([[0, 1, 2], [3, 4, 5]])
        x = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]] * 2)
        delta = np.zeros_like(x)
        delta[:2, 2] = [10., 2.]
        out = blend(t, x, delta)
        self.assertTrue(0. < out[0, 2] < 10.)
        self.assertLess(abs(out[0, 2] - out[1, 2]), 8.)
        np.testing.assert_array_equal(out[2:], delta[2:])

    def test_split_closure_respects_active_shared_edges_and_vertices(self):
        from scipy.sparse import csr_matrix

        t = np.array([[0, 1, 4], [4, 1, 2], [0, 4, 3], [4, 2, 3], [1, 2, 5]])
        # Both halves of a cut face inherit its native address. A hidden
        # variant does not own any sample on the visible model.
        q = dict(parent=np.array([3, 9, 8]), source=np.array([0, 0, 2, 1, 1, 2]),
                 active=np.array([True, True, False, True, True, True]))
        M = csr_matrix(np.vstack([np.eye(6), [0., .5, .5, 0., 0., 0.],
                                   [0., .5, 0., 0., .5, 0.], [0., .2, .2, 0., .6, 0.]]))
        got = self.unit["interior_samples"](q, t, M, np.array([3, 9]))
        np.testing.assert_array_equal(got, [True, False, False, True, True, False, False, True, True])

    def test_gain_uses_the_outer_edges_from_this_rig(self):
        gain = runpy.run_path(str(HERE / "waist_panel.py"))["side_gain"]
        body = dict(rigNames=["j_kosi", "j_asi_a_l", "j_asi_a_r"], bind=np.tile(np.eye(4), (3, 1, 1)))
        body["bind"][:, :2, 3] = [[20., 950.], [70., 850.], [-30., 850.]]
        # An internal panel changes dramatically without changing the profile.
        side = np.array([[[100., 880., 0.], [100., 1020., 0.], [70., 950., 0.]]])
        a = np.vstack((side, -side * [1., -1., -1.], side * [.7, 1., 1.]))
        a[:, :, 0] += 20.
        b = a.copy()
        b[2, :, 0] -= 25.
        self.assertEqual(gain(a, b, a, body), 0.)
        b[:2, :, 0] += np.array([2., -2.])[:, None]
        self.assertAlmostEqual(gain(a, b, a, body), 2.)
        self.assertEqual(gain(a, b, a, {}), 0.)

    def test_pressure_stops_at_fixed_boundary_and_separate_material(self):
        shift = runpy.run_path(str(HERE / "waist_panel.py"))["connected_shift"]
        t = np.array([[0, 1, 2], [2, 3, 4], [3, 4, 5], [6, 7, 8]])
        d = np.ones((9, 3))
        d[[3, 4]] = 0.
        limited = shift(t, d, np.array([True, False, False, False]))
        np.testing.assert_array_equal(limited[:3], d[:3])
        np.testing.assert_array_equal(limited[3:], 0.)

    def test_bend_margin_uses_the_same_hinge_even_across_a_uv_seam(self):
        panel = runpy.run_path(str(HERE / "waist_panel.py"))
        shape = SimpleNamespace(**runpy.run_path(str(HERE / "orientation.py")))
        base = np.array([[0., 0., 0.], [2., 0., 0.], [1., 1., 0.], [1., -1., 0.]])
        t = np.array([[0, 1, 2], [1, 0, 3]])
        with patch.dict(sys.modules, unbend=shape):
            check = panel["crease_guard"](base, t, np.array([True, False]))
            rotated = base.copy()
            rotated[:, 2] = rotated[:, 1]
            self.assertFalse(len(check(rotated)))
            rotated[3, 2] *= -1.
            self.assertEqual(set(check(rotated)), {0, 1, 2, 3})

    def test_flex_limit_only_restricts_the_articulated_cells(self):
        limit = runpy.run_path(str(HERE / "waist_panel.py"))["limit_motion"]
        p = np.array([[0., 0., 0.], [80., 0., 0.], [0., 5., 0.]] * 2)
        t = np.arange(6).reshape(-1, 3)
        w = np.tile(np.array([255, 0], np.uint8), (6, 1))
        w[2] = [30, 225]
        old = w.copy()
        d = np.ones_like(p)
        limit(p, w, t, np.arange(6), d)
        np.testing.assert_array_equal(w, old)
        np.testing.assert_array_equal(d[:3], 0.)
        np.testing.assert_array_equal(d[3:], 1.)

    def test_articulated_return_stays_together_across_a_fixed_centre(self):
        limit = runpy.run_path(str(HERE / "waist_panel.py"))["limit_motion"]
        # The first two underside faces share a fixed corner. A third
        # return lies just above them but belongs to a different sheet.
        p = np.array([[0., 0., 0.], [100., 0., 0.], [0., 0., 10.],
                      [-100., 0., 0.], [0., 0., -10.],
                      [0., .1, 0.], [100., .1, 0.], [0., .1, 10.]])
        faces = np.array([[0, 1, 2], [0, 3, 4], [5, 6, 7]])
        w = np.tile(np.array([255, 0], np.uint8), (8, 1))
        w[2] = [120, 135]
        d = np.ones_like(p)
        d[0] = 0.
        limit(p, w, faces, np.arange(8), d)
        np.testing.assert_array_equal(d[:5], 0.)
        np.testing.assert_array_equal(d[5:], 1.)

    def test_contact_reduces_only_its_load_and_preserves_the_other_side(self):
        from scipy.sparse import eye, vstack

        unit = runpy.run_path(str(HERE / "waist_panel.py"))
        shape = SimpleNamespace(**runpy.run_path(str(HERE / "orientation.py")))
        first = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]])
        x = np.vstack([first, first + [40., 0., 0.], first + [0., 0., .75]])
        t = np.arange(9).reshape(3, 3)
        # Two mobile panels and one fixed obstacle, plus a duplicate
        # on the first UV seam. Lock one corner of the second panel.
        alias = np.r_[np.arange(9), 0]
        d = np.zeros((10, 3))
        d[:6, 2] = 1.
        d[-1] = d[0]
        z = dict(x=x[alias], t=t, active=np.ones(3, bool), waistDelta=d)
        empty = np.empty(0, int)

        def matrices(z, ref, pins):
            faces = np.vstack([t, t + 9])
            fixed = np.zeros(9, bool)
            fixed[pins] = True
            return (vstack([eye(9), eye(9)], format="csr"), x, faces,
                    np.tile([0., 0., 1.], (6, 1)), np.full(6, 100.), None, None, fixed, alias)

        def contacts(points, faces, body, affected):
            np.testing.assert_array_equal(affected, [True, True, False])
            return ({(0, 2): 1.} if points[0, 2] > .75 else {}), {}

        shape.matrices = matrices
        pairs = SimpleNamespace(material_pairs=lambda ref: (empty, empty))
        policy = SimpleNamespace(reversals=lambda *args: np.zeros(0, bool))
        body = dict(x=x, t=t)
        solve = unit["constrain"]
        with patch.dict(sys.modules, unbend=shape, independent_repairs=pairs, material_policy=policy), \
                patch.dict(solve.__globals__, contacts=contacts):
            result, retries = solve(z, z, np.array([3]), body)
        self.assertEqual(retries, 1)
        np.testing.assert_array_equal(result[:, 2], [.5, .5, .5, 0., 1., 1., 0., 0., 0., .5])
        np.testing.assert_array_equal(d[:6, 2], 1.)

    def test_exterior_contact_and_nearby_layer_use_the_full_field(self):
        def ramp(x):
            u = x.clip(0., 1.)
            return u * u * (3. - 2. * u)

        probes = np.array([[-100., 0., 0.], [100., 0., 0.], [0., 0., -70.]])
        inside = np.array([True, True, False])
        link = np.array([[80., 0., 10.]])
        x = np.vstack((probes[0], probes[-1], link, [-50., 180., 0.], [320., 0., 0.],
                       [-100., -75., 0.], [-100., 0., 60.], [-100., -38., 0.], [20., 0., -10.]))
        body = dict(rigNames=["j_asi_a_l", "j_asi_a_r"], bind=np.array([np.eye(4), np.eye(4)]))
        body["bind"][:, 1, 3] = -75.
        body["bind"][:, 0, 3] = [55., -55.]
        args = (x, probes, inside, link, np.ones(3), np.ones(3), 2.2, 56., 18.)
        with patch.dict(sys.modules, free_response=SimpleNamespace(ramp=ramp)):
            weight = self.unit["relief"](*args, body)
            self.assertIsNone(self.unit["relief"](*args, {}))
            body["bind"][:, 1, 3] = 10.
            self.assertIsNone(self.unit["relief"](*args, body))
        np.testing.assert_allclose(weight[:7, 0], [.90, 0., 0., 0., 0., 0., 0.])
        self.assertEqual(weight[8, 0], 0.)
        self.assertTrue(0. < weight[7, 0] < 1.)

    def test_closure_load_does_not_inflate_a_clear_panel_and_rejection_is_exact(self):
        # A buried triangle and a clear panel share a rim. Ordinary pressure
        # diffuses across it even though the exterior needs no displacement.
        x = np.array([[0., 0., -.3], [1., 0., -.3], [1., 1., 3.],
                      [2., 1., 3.], [2., 2., 3.]])
        mesh = dict(x=x, t=np.array([[0, 1, 2], [2, 3, 4]]), active=np.ones(2, bool),
                    sample=np.arange(len(x))[:, None], sw=np.ones((len(x), 1)),
                    parent=np.arange(2), source=np.arange(2))
        empty = np.array([], int)

        def unique(a):
            _, first, inv = np.unique(a, return_index=True, return_inverse=True, axis=0)
            return first, inv.ravel()

        def surface(points, *args):
            gap = points[:, 2]
            return abs(gap), None, None, None, np.tile([0., 0., 1.], (len(points), 1)), gap

        vd = self.unit["retains_clearance"].__globals__["vd"]
        vd.surface = surface
        shell = SimpleNamespace(split=lambda g, *a, **kw: g, unique=unique, vd=vd)
        policy = SimpleNamespace(interior_samples=self.unit["interior_samples"],
                                 relief=lambda mobile, *a: np.ones((len(mobile), 1)),
                                 retains_clearance=self.unit["retains_clearance"])
        barrier = SimpleNamespace(barrier=lambda *a: lambda x, i, delta: delta)
        vectors = SimpleNamespace(dot=None, length=lambda x: np.linalg.norm(x, axis=-1))
        panel = SimpleNamespace(**runpy.run_path(str(HERE / "waist_panel.py")))
        panel.side_gain = lambda *a: .5
        with patch.dict(sys.modules, shell_fit=shell, source_clearance=policy, winding_barrier=barrier,
                        waist_panel=panel,
                        continuous=SimpleNamespace(corners=None), fit=SimpleNamespace(pack=None), unbend=vectors):
            inflate = runpy.run_path(str(HERE / "warp_field.py"))["inflate"]
            stock = inflate(mesh, empty, mesh, reference=mesh)
            args = dict(reference=mesh, closure=(np.array([0]), empty))
            actual = inflate(mesh, empty, mesh, **args)
            self.assertGreater(stock["x"][4, 2], x[4, 2] + .1)
            np.testing.assert_array_equal(actual["x"], stock["x"])
            np.testing.assert_allclose(actual["x"] + actual["waistDelta"], x, atol=1.e-12)
            panel.side_gain = lambda *a: .499
            suppressed = inflate(mesh, empty, mesh, **args)
            self.assertNotIn("waistDelta", suppressed)
            np.testing.assert_array_equal(suppressed["x"], stock["x"])
            panel.side_gain = lambda *a: 5.
            policy.retains_clearance = lambda *a: False
            fallback = inflate(mesh, empty, mesh, **args)
            self.assertNotIn("waistDelta", fallback)
            np.testing.assert_array_equal(fallback["x"], stock["x"])

    def test_candidate_cannot_spend_real_clearance_or_deepen_a_contact(self):
        from scipy.sparse import eye

        def surface(x, *_):
            return (x[:, 2],)

        fn = self.unit["retains_clearance"]
        fn.__globals__["vd"].surface = surface
        base = np.array([[0., 0., -5.], [1., 0., 8.], [2., 0., -0.4]])
        trial = base.copy()
        trial[:, 2] = [-15., 2.3, -0.4]
        args = (eye(3, format="csr"), np.array([True, False, False]), None, None,
                np.full(3, 2.2), base, trial)
        self.assertTrue(fn(*args))
        trial[1, 2] = 1.8
        self.assertFalse(fn(*args))
        trial[1, 2] = 2.3
        trial[2, 2] = -0.5
        self.assertFalse(fn(*args))


class LegSupport(unittest.TestCase):
    def test_calf_ownership_is_a_final_constraint_on_separate_trouser_legs(self):
        support = SimpleNamespace(pack=None, ramp=lambda x: np.clip(x, 0.0, 1.0))
        with patch.dict(sys.modules, panel_support=support):
            claim = runpy.run_path(str(HERE / "side_support.py"))["calf_ownership"]
        # The same cuff lies on two UV charts. A third chart drapes,
        # and one vertex of the last two panels belongs to both legs.
        t = np.arange(15).reshape(-1, 3)
        t[4, 0] = t[3, 0]
        xyz = np.zeros((15, 3))
        xyz[:, 1] = 200.0
        xyz[1, 1] = 900.0
        xyz[2, 1] = 500.0
        bones = ["j_asi_a_l", "j_asi_a_r", "j_asi_b_l", "j_asi_b_r"]
        bind = np.tile(np.eye(4), (4, 1, 1))
        bind[:, 1, 3] = [900., 900., 500., 500.]
        free = np.ones(15, bool)
        free[3] = False
        move = free.copy()
        move[4] = False
        query = dict(x=xyz, t=t, body=dict(rigNames=bones, bind=bind),
                     free=free, hanging=np.zeros(15))
        query["hanging"][10] = .4
        mesh = dict(names=["j_asi_c_l", "j_asi_c_r", "j_kosi"], parent=np.arange(5),
                    source=np.arange(5), active=np.ones(5, bool))
        source = dict(legSide=np.array([1, 1, 1, 1, -1]), kind=np.array([0, 3, 1, 0, 0]))
        initial = np.tile([.55, .35, .10], (15, 1))
        result = claim(mesh, query, source, initial.copy(), move)
        np.testing.assert_allclose(result.sum(1), 1.)
        np.testing.assert_allclose(result[[0, 5, 11]], [[.90, 0., .10]] * 3)
        np.testing.assert_allclose(result[[13, 14]], [[0., .90, .10]] * 2)
        fixed = [1, 3, 4, 6, 7, 8, 9, 10, 12]
        np.testing.assert_array_equal(result[fixed], initial[fixed])
        self.assertGreater(result[2, 1], 0.)
        self.assertLess(result[2, 1], .35)
        source["legSide"][:] = 0
        np.testing.assert_array_equal(claim(mesh, query, source, initial.copy(), move), initial)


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
    def test_projected_inlay_cannot_flip_an_adjacent_fill_triangle(self):
        def normal(t):
            return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

        helpers = SimpleNamespace(
            dot=lambda a, b: (a * b).sum(1), afmesh=None, boundary=None,
            cross=None, project=None, addr=None, tri2=None,
        )
        with patch.dict(sys.modules, buildaf=helpers, fit=SimpleNamespace(pack=None),
                        fit_edges=SimpleNamespace(patch=None), layout=SimpleNamespace(charts=None),
                        shapely=SimpleNamespace(), v4_deformation=SimpleNamespace(),
                        shape_audit521=SimpleNamespace(norm=None), build=SimpleNamespace(normal=normal, unit=None)):
            project = runpy.run_path(str(HERE / "make.py"))["inlay"]
        base = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        valid = base.copy()
        valid[2, 2] = 0.4
        np.testing.assert_array_equal(project(base, valid, faces), valid)
        bad = valid.copy()
        bad[2, 0] = -1.5
        corrected = project(base, bad, faces)
        self.assertTrue(np.all(normal(corrected[faces])[:, 2] >= .25))
        self.assertLess(corrected[2, 0], base[2, 0])
        np.testing.assert_array_equal(corrected[[0, 1, 3]], base[[0, 1, 3]])

        # The other corner is projected outwards and helps preserve area.
        # Reverting all three corners together would lose this projection.
        bad[3] = [-0.2, 1., 0.6]
        corrected = project(base, bad, faces)
        np.testing.assert_array_equal(corrected[3], bad[3])
        np.testing.assert_allclose(normal(corrected[faces])[:, 2], [1., .28], atol=1e-10)
        np.testing.assert_array_equal(project(base, bad, faces[::-1]), corrected)
        self.assertGreater(corrected[2, 2], 0.)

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


class SourceExposure(unittest.TestCase):
    def test_query_keeps_whole_occluding_mesh_and_parent_indices(self):
        # Only faces 1 and 3 are of interest. Another active face and
        # the authored skin still have to occlude the queried points.
        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        faces = np.array([x + i for i in range(4)])
        ref = dict(x=faces.reshape(-1, 3), t=np.arange(12).reshape(4, 3),
                   active=np.array([True, True, False, True]), skin_x=x, skin_t=np.arange(3)[None])
        normal = lambda a: np.tile([0., 0., 1.], (len(a), 1))
        vd = SimpleNamespace(normals=normal, surface=lambda p, *_: (normal(p), None))
        with patch.dict(sys.modules, unbend=SimpleNamespace(unit=lambda v: v, normal=normal),
                        v4_deformation=vd):
            visible = runpy.run_path(str(HERE / "source_surface.py"))["visible"]

        def occlusion(a, b, points, normals, directions):
            np.testing.assert_array_equal(a, faces[ref["active"]])
            np.testing.assert_array_equal(b, x[None])
            # Face 3 is occluded and the other sampled faces are visible.
            return np.broadcast_to(np.isclose(points[:, 2], 3.)[:, None], (len(points), len(directions)))

        wanted = np.array([3, 1])
        with patch.dict(visible.__globals__, trace=occlusion):
            complete = visible(ref, faces)
            partial = visible(ref, faces, wanted)
        np.testing.assert_array_equal(partial[wanted], complete[wanted])
        np.testing.assert_array_equal(partial.sum(1), [0, 4, 0, 0])

    def test_only_verified_native_surfaces_relax_the_body_reference(self):
        import contextlib

        # Both materials would be hidden by a full reference body.
        # The first is a drawn layer, the second a hidden closure.
        z = dict(x=np.zeros((3, 3)), active=np.array([True, False, True]),
                 parent=np.array([0, 1, 2]), source=np.array([2, 1, 0]))
        body = dict(x=np.zeros((3, 3)), t=np.array([[0, 1, 2]]))
        pixels = np.zeros((2, 12))
        pixels[:, 4] = [0., 1.]
        shown = np.array([[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]], bool)
        evidence = dict(known=1.)
        stubs = dict(unbend=SimpleNamespace(matrices=None, unit=None, normal=None, length=None),
                     independent_repairs=SimpleNamespace(material_pairs=None),
                     shell_fit=SimpleNamespace(vd=None), scoring=SimpleNamespace(audit=None),
                     fit_queries=SimpleNamespace(session=lambda **_: contextlib.nullcontext()),
                     material_policy=SimpleNamespace(conditions=lambda *a: ([1.],), feasible=lambda *a: False),
                     source_surface=SimpleNamespace(visible=lambda *args: shown),
                     material_origin=SimpleNamespace(risk=lambda *_: (np.zeros(2, bool), evidence)),
                     sheet_pressure=SimpleNamespace(field=None))
        with patch.dict(sys.modules, stubs):
            decide = runpy.run_path(str(HERE / "contour_clearance.py"))["decision"]
            with patch.dict(decide.__globals__, visible=lambda *_: pixels), \
                 patch.dict(decide.__globals__, project=lambda *args, **kw: (np.ones((3, 3)), {})):
                result, report = decide(z, {}, [], body, object(), assembly=False, source={})
                self.assertIs(result, z)  # The ordinary acceptance checks still apply.
                self.assertEqual(report["eligible"], 1. / 64.)
                evidence["known"] = 0.
                result, report = decide(z, {}, [], body, object(), assembly=False, source={})
                self.assertIs(result, z)
                self.assertEqual(report["eligible"], 0.)


class CombinedSlots(unittest.TestCase):
    def test_embedded_limb_keeps_existing_torso_and_hand_guides(self):
        # The integrated model includes a boot, a point in the transition
        # and two points already positioned by earlier body charts.
        foot = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        part = dict(skin=True, triangles=np.array([[0, 1, 2]]), positions=foot)
        profile = dict(stock={"_sho": "ref"}, shoeLast=True, embedded=("_glv", "_sho"))
        inputs = SimpleNamespace(selected=lambda _: profile, end=lambda *_: part, decode=lambda _: [part])

        def closest(points, faces):
            delta = np.linalg.norm(points[:, None] - faces[None, :, 0], axis=2)
            return delta.min(1), delta.argmin(1), np.tile([1., 0., 0.], (len(points), 1))

        cloth = np.array([[0., y, 0.] for y in (0., 50., 100., 200.)])
        prior = cloth + [[10., 0., 0.], [4., 0., 0.], [3., 5., 0.], [-6., 0., 9.]]
        stock = np.array([foot + [0., y, 0.] for y in (100., 200.)])
        with patch.dict(sys.modules, body_inputs=inputs,
                        fixed_connections=SimpleNamespace(PARENT={}, bank=None),
                        compare_af_bases=SimpleNamespace(closest_surface=closest),
                        profile_geometry=SimpleNamespace(pack=None)):
            guide = runpy.run_path(str(HERE / "terminal_input.py"))["extend_guide"]
            e = dict(profile="test", slot="_sho")
            joined, surfaces = guide(e, cloth, prior, stock)
            profile["embedded"] = ()
            separate, _ = guide(e, cloth, prior, stock)
        np.testing.assert_allclose(joined[0], cloth[0])
        np.testing.assert_allclose(joined[1], (cloth[1] + prior[1]) * 0.5)
        np.testing.assert_array_equal(joined[2:], prior[2:])
        np.testing.assert_array_equal(surfaces, np.vstack([stock, foot[None]]))
        np.testing.assert_array_equal(separate, cloth)

    def test_translated_hand_uses_same_finger_across_the_wrist_shift(self):
        tri = np.arange(6).reshape(2, 3)
        digit = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        step = np.array([10., 0., 0.])
        neutral = np.vstack([digit, digit + step])
        original = dict(skin=True, triangles=tri, positions=neutral)
        fitted = dict(original, positions=neutral + step)

        def closest(points, faces):
            dist = np.linalg.norm(points[:, None, :] - faces[None, :, 0], axis=2)
            return dist.min(1), dist.argmin(1), np.tile([1., 0., 0.], (len(points), 1))

        profile = dict(stock={"_glv": "ref"}, matrices=[step], ends={"_glv": "hand.json"})
        inputs = SimpleNamespace(
            selected=lambda _: profile,
            end=lambda *_: fitted,
            decode=lambda _: [original],
        )
        with patch.dict(sys.modules, body_inputs=inputs,
                        fixed_connections=SimpleNamespace(PARENT={}, bank=None),
                        compare_af_bases=SimpleNamespace(closest_surface=closest),
                        profile_geometry=SimpleNamespace(pack=None)):
            guide = runpy.run_path(str(HERE / "terminal_input.py"))["extend_guide"]
            cloth = neutral[tri[:, 0]] + [0., 0., 1.]
            out, _ = guide(dict(profile="test", slot="_glv"), cloth, cloth, digit[None] - 100.)
            with patch.object(np, "load") as load:
                load.return_value.__enter__.return_value = {"positions": neutral}
                profile["ends"]["_glv"] = "hand.npz"
                via_file, _ = guide(dict(profile="test", slot="_glv"), cloth, cloth, digit[None] - 100.)
                load.assert_called_once_with(Path("hand.npz"))
        np.testing.assert_allclose(out, cloth + step)
        np.testing.assert_array_equal(via_file, out)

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

    def test_supported_hem_requires_a_short_skin_attachment_and_respects_trim(self):
        attached = runpy.run_path(str(HERE / "panel_arcs.py"))["attached_panel"]
        h = dict(t=np.array([[0, 1, 2], [2, 1, 3], [0, 2, 4], [0, 1, 5]]),
                 support=np.zeros(4, int), kind=np.array([0, 0, 0, 1]),
                 uv=np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [-1., 1.], [1., -1.]]))
        g = dict(x=np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.], [3., 0., 0.]]),
                 active=np.ones(2, bool), t=np.array([[0, 3, 2], [3, 1, 2]]),
                 sample=np.array([[0, 1]]), sw=np.array([[1., 0.]]),
                 parent=np.array([0]), source=np.array([0, 0]))
        routes = [dict(kind="rigid-shell", faces=[2])]
        out = attached(g, [0], h, routes, 3)
        np.testing.assert_array_equal(out, [True, True, False, False])
        self.assertIsNone(attached(g, [], h, routes, 3))
        self.assertIsNone(attached(g, [0], h, routes, 4))
        g["x"][3, 0] = 9.
        self.assertIsNone(attached(g, [0], h, routes, 3))

    def test_panel_shading_stops_after_the_edited_fan(self):
        xy = np.mgrid[-5:6, -5:6].reshape(2, -1).T.astype(float) * 6.
        x = np.c_[xy, np.zeros(len(xy))]
        mesh = np.array([i for i in range(110) if i % 11 != 10])
        t = (mesh[:, None] + [0, 11, 12, 0, 12, 1]).reshape(-1, 3)
        p = x.copy()
        p[60, 2] = 3.
        args = (t, x[t], np.broadcast_to([0., 0., 1.], x[t].shape), np.ones(len(t), bool))
        before = surface_normals.normals(x, *args)
        full = surface_normals.normals(p, *args)
        local = surface_normals.normals(p, *args, carrier=x)
        near = t[(t == 60).any(1)]
        far = np.max(abs(xy), axis=1) > 12.
        self.assertFalse(np.array_equal(full[far], before[far]))
        self.assertFalse(np.array_equal(local[near], before[near]))
        np.testing.assert_array_equal(local[near], full[near])
        np.testing.assert_array_equal(local[far], before[far])

    def test_local_shading_keeps_the_uv_join(self):
        changed = self.x.copy()
        changed[1, 2] += 0.25
        out = surface_normals.normals(changed, self.t, self.source, self.authored, carrier=self.x)
        np.testing.assert_array_equal(out[[0, 2]], out[[3, 4]])
        self.assertFalse(np.array_equal(out[0], self.evaluate()[0]))

    def test_sub_float_displacement_does_not_seed_the_shading_fan(self):
        x = self.x + 1000.
        p = x.copy()
        p[1, 2] += 1.e-6
        baseline = surface_normals.normals(x, self.t, self.source, self.authored)
        self.assertFalse(np.array_equal(surface_normals.normals(p, self.t, self.source, self.authored), baseline))
        out = surface_normals.normals(p, self.t, self.source, self.authored, carrier=x)
        np.testing.assert_array_equal(out, baseline)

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
    def test_small_trim_holes_can_close_for_sampling_behind_the_toes(self):
        rim = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        arch = np.array([[0., 30., 0.], [5., 30., 0.], [5., 33., 0.], [0., 33., 0.]])
        def close(x):
            return footwear.relief_caps(x, rim, floor=0., fixed=60., tip=100., span=170.)
        caps = close(arch)
        self.assertEqual(caps.shape, (4, 3, 3))
        np.testing.assert_array_equal(caps[:, :2], arch[rim])
        self.assertIsNone(close(arch + [0., 0., 90.]))
        self.assertIsNone(close(arch * [9., 1., 1.] - [0., 29., 0.]))

    def setUp(self):
        self.x, self.t = shell_mesh(0.)
        self.shoe = shell_mesh(-13.)[0][self.t]
        self.skin = (self.shoe.mean(1) @ footwear.FRAME)[:, 2] < 17.

    def test_exposed_toe_reference_moves_the_forefoot_without_moving_the_cuff(self):
        toe = np.array([[x, y, z] for x in (40., 116.) for y in (18., 47.)
                        for z in (111., 128., 150.)])
        cuff = np.array([[[64., 143., 0.], [92., 143., 0.]]])
        x = np.vstack((toe, [[78., 14., -70.]], cuff[0]))
        offset = np.array([0., -8., -9.])
        shoe = np.vstack(((toe + offset).reshape(-1, 3, 3), x[None, -3:]))
        skin = np.array([True] * 4 + [False])
        result, fixed = footwear.exposed_foot(x, shoe, skin, cuff)
        self.assertEqual(fixed, 143.)
        np.testing.assert_allclose(result[:12], toe + offset)
        np.testing.assert_array_equal(result[12:], x[12:])
        self.assertIsNone(footwear.exposed_foot(x, shoe, ~skin, cuff))
        self.assertIsNone(footwear.exposed_foot(x, shoe, skin | True, cuff))
        shoe[:, :, 2] -= 50.
        self.assertIsNone(footwear.exposed_foot(x, shoe, skin, cuff))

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

    def test_exposed_toes_use_skin_while_incomplete_closed_shells_are_skipped(self):
        modes = []
        y, cuff = footwear.pose(self.x, self.t, self.shoe, ~self.skin, modes=modes)
        self.assertEqual(modes, ['exposed'])
        np.testing.assert_array_equal(y[self.x[:, 1] >= cuff], self.x[self.x[:, 1] >= cuff])
        self.assertAlmostEqual(y[:, 2].max(), self.shoe[~self.skin, :, 2].max())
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

    def test_raised_heel_with_open_toe_respects_forefoot_and_ankle(self):
        def sole(start, end, height, width=24.):
            a = np.array([[-width, height, start], [width, height, start],
                          [width, height, end], [-width, height, end]])
            return a[[[0, 1, 2], [0, 2, 3]]]

        points = np.array([[0., 26., -50.], [0., 83., -30.], [0., 142., -20.],
                           [0., 27., 106.], [0., 31., 150.]])
        heel = sole(-60., 16., 71.)
        toe = sole(17., 160., 3.)
        shoe = np.vstack([heel, toe])
        mask = np.zeros(len(shoe), bool)
        modes = []
        posed, fixed = footwear.heel_pose(points, shoe, mask, 142., None, modes)
        self.assertEqual(fixed, 142.)
        self.assertGreater(posed[0, 1], 71.)
        self.assertTrue(points[1, 1] < posed[1, 1] < fixed)
        np.testing.assert_array_equal(posed[2:], points[2:])
        self.assertTrue(modes)
        exposed = points.copy()
        exposed[-1] += [1., -4., -6.]
        posed, _ = footwear.heel_pose(points, shoe, mask, 142., (exposed, 142.), [])
        np.testing.assert_array_equal(posed[2:], exposed[2:])
        self.assertGreater(posed[0, 1], 71.)

        # A separate ankle band, a platform and a narrow decorative
        # post offer no reliable evidence that the heel is pitched up.
        for sole_only in (toe, heel, sole(-60., 160., 60.), shoe[:, ::-1],
                          np.vstack([sole(-60., 20., 70., width=5.), toe])):
            self.assertEqual(footwear.heel_lift(points, sole_only, 142.), 0.)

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

    def panel(self, distance, *, free=(0,), chain=1., rigid=0., extra=0., hanging=(0.,) * 4):
        idx = np.arange(4)
        w = np.tile([1., 0.], (4, 1))
        q = dict(
            x=np.array([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.], [4., 4., 0.]]),
            t=np.array([[0, 1, 2], [1, 3, 2]]), head=idx, alias=idx,
            w=w, goal=1. - w, dist=np.full(4, distance), chain=np.full(4, chain),
            region=np.array(["lower", "legl"]), hanging=np.asarray(hanging),
            free=np.isin(idx, free), rigid=np.full(4, rigid), extra=np.full(4, extra),
            body=dict(rigNames=[], bind=np.empty((0, 4, 4))),
        )
        z = dict(w=(w * 255).astype(np.uint8), names=["pelvis", "thigh"])
        out = self.solver.resolve(z, q, "_dwn", {})
        np.testing.assert_array_equal(out["w"][~q["free"]], z["w"][~q["free"]])
        np.testing.assert_array_equal(out["w"].sum(1), 255)
        return out["w"][:, 1]

    def test_close_backing_can_share_a_slot_with_a_free_skirt(self):
        # A panel in the same item must not release a fitted patch or
        # introduce skin movement into the hanging end.
        near = self.panel(2., free=(0, 3), hanging=(0., 0., 1., 1.))
        self.assertEqual(near[0], 255)
        self.assertLessEqual(near[3], 6)
        far = self.panel(20., free=(0, 3), hanging=(0., 0., 1., 1.))
        np.testing.assert_array_equal(far, 0)
        pinned = self.panel(2., free=(1,), hanging=(0., 0., 1., 1.), rigid=1.)
        np.testing.assert_array_equal(pinned, 0)

    def test_contact_shares_added_support_between_layers_except_at_sleeves(self):
        from scipy.sparse import eye, bmat

        # Two independent sheets with identical slope and a fitted
        # response added only to the first. Constrain their relative change.
        w = np.tile([1., 0.], (6, 1))
        z = dict(w=(w * 255).astype(np.uint8), names=["main", "alternate"])
        q = dict(x=np.array([[i, j, k] for k in (0., 2.) for i, j in ((0., 0.), (3., 0.), (0., 3.))]),
                 t=np.arange(6).reshape(2, 3), w=w, head=np.arange(6), alias=np.arange(6),
                 hanging=np.zeros(6), dist=np.full(6, 2.), rigid=np.zeros(6), extra=np.zeros(6),
                 free=np.ones(6, bool), region=np.array(["lower", "legl"]), goal=w)
        before = w.copy()
        before[:3] = [.94, .06]
        hit = eye(3)
        contacts = bmat([[hit, -hit], [-hit, hit]], format="csr")
        with patch.object(self.solver, "fitted_field", return_value=before), \
             patch.object(self.solver, "stencil", return_value=contacts):
            result = self.solver.resolve(z, q, "_top", {})["w"]
            q["region"][0] = "arml"
            sleeve = self.solver.resolve(z, q, "_top", {})["w"]
        self.assertTrue((result[3:, 1] > 0).all())
        self.assertTrue((result[:3, 1] < sleeve[:3, 1]).all())
        np.testing.assert_array_equal(sleeve[3:], z["w"][3:])
        np.testing.assert_array_equal(result.sum(1), 255)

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

    def test_joint_motion_is_relative_to_support_and_attachments(self):
        names = ["body", "parent", "child", "tip"]
        bind = np.tile(np.eye(4), (4, 1, 1))
        bind[1, 0, 3] = -100.  # Shared carrier, with a very long lever.
        bind[3, 0, 3] = 25.
        # Only the first point has an unprotected differential normal lever.
        # The second sits on the joint, the third has a radial normal, the
        # others are a seam, hanging cloth, distant and accessory respectively.
        x = np.zeros((7, 3))
        x[1, 0] = 25.
        normal = np.tile([0., 0., 1.], (7, 1))
        normal[2] = [1., 0., 0.]
        prior = np.tile([1., 0.], (7, 1))
        q = dict(x=x, normal=normal, gap=np.ones(7), dist=np.ones(7), chain=np.ones(7),
                 hanging=np.zeros(7), extra=np.zeros(7), goal=1. - prior,
                 body=dict(rigNames=names, parents=[-1, 0, 1, 2], bind=bind))
        q["hanging"][4] = 1.
        q["dist"][5] = 60.
        q["extra"][6] = 1.
        report = {}
        out = self.solver.fitted_field(
            dict(names=names[2:]), q, prior, np.arange(7) != 3, report
        )
        self.assertGreater(out[0, 1], 0.9)
        np.testing.assert_allclose(out[1:], prior[1:])
        np.testing.assert_allclose(out.sum(1), 1.)
        self.assertEqual(report["articulatedSupport"], 1)

    def test_back_of_arm_root_keeps_trunk_support_without_moving_anchors(self):
        points = np.tile([100., 1200., -75.], (8, 1))
        points[1, 2] = 75.
        points[2, 1] = 1400.
        q = dict(x=points, pivots=np.array([[110., 1300., 0.], [0., 1250., 0.], [30., 1280., 0.]]),
                 region=np.array(["arml", "upper", "upper"]), extra=np.zeros(8),
                 hanging=np.zeros(8), dist=np.full(8, 14.))
        w = np.tile([.3, .42, .28], (8, 1))
        w[7] = [0., .6, .4]
        q["hanging"][3] = 1.
        q["extra"][4] = .15
        q["dist"][5] = 1.
        move = np.ones(8, bool)
        move[6] = False
        out = self.solver.sleeve_root(q, w, move)
        self.assertTrue(0. < out[0, 0] < .3)
        self.assertAlmostEqual(out[0, 1] / out[0, 2], 1.5)
        np.testing.assert_allclose(out.sum(1), 1.)
        np.testing.assert_array_equal(out[1:], w[1:])
        mirror = dict(q, x=points * [-1., 1., 1.], pivots=q["pivots"] * [-1., 1., 1.],
                      region=np.array(["armr", "upper", "upper"]))
        np.testing.assert_allclose(self.solver.sleeve_root(mirror, w, move), out)

    def test_sleeve_host_is_shared_only_in_the_fitted_region(self):
        names = ["n_hkata_l", "j_ude_a_l", "j_ex_top_a_l", "j_ex_top_b_l", "j_sebo_a"]
        w = np.array([[.1, .7, .15, .05, 0.]] * 3)
        target = np.array([[.3, .7, 0., 0., 0.], [.3, .7, 0., 0., 0.], [0., 0., 0., 0., 1.]])
        q = dict(w=w, goal=target, chain=np.array([.8, .8, 0.]), dist=np.array([6., 60., 4.]),
                 extra=np.full(3, .2), region=np.array(["arml", "arml", "extra", "extra", "upper"]))
        z = dict(names=names)
        parents = dict.fromkeys(names[2:4], names[0])
        out = self.solver.sleeve_support(z, q, parents)
        np.testing.assert_allclose(out["goal"][0], w[0])
        np.testing.assert_allclose(out["goal"][1:], target[1:])
        np.testing.assert_allclose(out["goal"].sum(1), 1.)
        np.testing.assert_allclose(out["extra"], [0., .2, .2])
        np.testing.assert_allclose(out["chain"], [1., .8, 0.])
        np.testing.assert_allclose(target[0], [.3, .7, 0., 0., 0.])
        self.assertIs(self.solver.sleeve_support(z, q, {}), q)
        self.assertIs(self.solver.sleeve_support(z, q, dict.fromkeys(names[2:4], names[4])), q)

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

    def test_split_preserves_source_addresses_within_their_own_chart(self):
        # Coincident panels have distinct texture coordinates. Splitting a
        # physical edge must move each material sample with its own chart.
        x = np.array([[0., 0., 0.], [20., 0., 0.], [0., 10., 0.]] * 2)
        t = np.arange(6).reshape(2, 3)
        uv = x[:, :2].copy()
        uv[3:] += 100.
        sw = np.array([[.7, .3, 0.], [.1, .4, .5], [.3, .3, .4]] * 2)
        z = dict(x=x, t=t, uv=uv, w=np.full((6, 1), 255, np.uint8),
                 active=np.ones(2, bool), typ=np.arange(2), source=np.arange(2),
                 sw=sw, sample=t.repeat(3, axis=0), waistDelta=x * [0.07, -0.08, 0.02])
        edges = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        rev = np.arange(6) % 3

        def sample(mesh, field):
            return np.einsum("ij,ijk->ik", mesh["sw"], mesh[field][mesh["sample"]])

        for code in range(1, 8):
            with self.subTest(code=code):
                result = self.shell.split_selected(
                    z, edges, rev, (np.array([1, 2, 4]) & code) > 0,
                    fraction=np.array([.3, .55, .1]), weld=rev, start=np.arange(3), rebind=True,
                )
                for field in ("uv", "x", "waistDelta"):
                    np.testing.assert_allclose(sample(result, field), sample(z, field), atol=1.e-10)
                np.testing.assert_allclose(result["sw"].sum(1), 1.)
                self.assertTrue(np.all(result["sw"] >= 0.))
                self.assertTrue(set(map(tuple, result["sample"])) <= set(map(tuple, result["t"])))
                if code & 1:
                    # The first address is exactly at the off-centre cut.
                    result["x"][6:, 2] = 3.
                    np.testing.assert_allclose(sample(result, "x")[[0, 3], 2], 3.)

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

    def test_short_free_chord_clears_a_knuckle_without_moving_its_corners(self):
        # Both endpoints are clear. Their nearest normals point across
        # each other on the two flanks of the finger.
        x = np.array([[-5., 0., 0.], [5., 0., 0.], [0., 10., 0.]])
        t = np.array([[0, 1, 2]])
        def surface(points, body, normals):
            edge = (points[:, 0] == 0.) & (points[:, 1] == 0.)
            gap = np.where(edge, -0.3, 1.)
            side = np.sign(points[:, 0]) * np.sqrt(0.75)
            axis = np.c_[side, np.zeros(len(gap)), np.where(side == 0., 1., 0.5)]
            return abs(gap), np.zeros(len(gap), int), np.eye(3)[[0] * len(gap)], points, axis, gap

        h = dict(uv=x[:, :2], t=t)
        b = dict(x=x, t=t, w=np.ones((3, 1)), names=["test"])
        g = dict(x=x, t=t, uv=h["uv"], w=np.full((3, 1), 255, np.uint8), names=b["names"],
                 sample=t.T, sw=np.ones((3, 1)), active=np.ones(1, bool), typ=np.zeros(1, int),
                 parent=np.arange(1), source=np.arange(1))
        with patch.object(self.fit.vd, "surface", surface):
            out = self.fit.contour(g, {}, np.empty(0, int), h, b, [], {})
        np.testing.assert_array_equal(out["x"][:3], x)
        np.testing.assert_allclose(out["x"][3:], [[0., 0., 1.3]])

    def test_covered_leg_faces_clear_but_an_inward_cap_stays_buried(self):
        t = np.arange(9).reshape(-1, 3)
        x = np.array([[0., 0., -9.], [1., 0., -9.], [1., 1., -9.]])
        x = np.vstack([x, x[::-1] + [2., 0., 0.], x + [4., 0., 0.]])
        h = dict(uv=x[:, :2], t=t, support=np.array([3, 3, 4]))
        b = dict(x=x, t=t, w=np.ones((9, 1)), names=["test"])
        g = dict(x=x, t=t, uv=h["uv"], w=np.full((9, 1), 255, np.uint8), names=b["names"],
                 sample=np.arange(9)[:, None], sw=np.ones((9, 1)), active=np.ones(3, bool),
                 parent=np.arange(3), source=np.arange(3), typ=np.zeros(3, int))
        def surface(points, body, normals):
            axis = np.broadcast_to([0., 0., 1.], points.shape)
            return abs(points[:, 2]), None, None, points, axis, points[:, 2]

        with patch.object(self.fit.vd, "surface", surface):
            out = self.fit.contour(g, {}, np.array([0]), h, b, [], {})
        np.testing.assert_array_equal(out["x"][[0, 3, 4, 5, 6, 7, 8]], x[[0, 3, 4, 5, 6, 7, 8]])
        np.testing.assert_allclose(out["x"][1:3, 2], 1.)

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

    def test_raised_curve_uses_space_available_below_a_nearby_layer(self):
        def contacts(faces):
            lift = faces[:, :, 2] - faces[:, :, 0] / 5.
            blocked = np.flatnonzero((lift.max(1) > 0.32) & (faces[:, :, 1].mean(1) < 5.))
            return blocked, blocked, None

        self.fit.contacts = contacts
        cuts = self.trial(24., count=2)["x"][6:]
        height = cuts[:, 2] - cuts[:, 0] / 5.
        near = height[cuts[:, 1] < 5.]
        self.assertTrue(np.all((near > 0.) & (near <= 0.32)))
        self.assertTrue(np.all(height[cuts[:, 1] > 5.] > 0.32))

    def test_three_local_withdrawals_keep_unaffected_curve(self):
        # Each removal exposes a different conflict. A three-iteration
        # limit used to discard the good fourth region without checking it.
        seen = []

        def contacts(faces):
            y = faces[:, :, 1].mean(1)
            raised = np.any(faces[:, :, 2] > faces[:, :, 0] / 5. + 1.e-7, axis=1)
            # A genuine conflict persists through shortened steps until
            # this region returns to its initial plane.
            index = np.min((y[raised] // 10).astype(int), initial=3)
            seen.append(index)
            blocked = np.flatnonzero((y // 10) == index) if index < 3 else np.empty(0, int)
            return blocked, blocked, None

        self.fit.contacts = contacts
        out = self.trial(24., count=4)
        self.assertEqual(sorted(set(seen)), [0, 1, 2, 3])
        self.assertLessEqual(len(seen), 10)
        cuts = out["x"][12:]
        height = cuts[:, 2] - cuts[:, 0] / 5.
        self.assertTrue(np.allclose(height[cuts[:, 1] < 30.], 0.))
        self.assertTrue(np.all(height[cuts[:, 1] >= 30.] > 0.))


if __name__ == "__main__":
    unittest.main()
