"""A smooth close-fitting arc should survive AF inlay and native shading."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "runtime" / "v5"


class PanelArcs(unittest.TestCase):
    def setUp(self):
        # A curved panel around a cylinder. Give each triangle a separate
        # UV chart, including the two copies along the centre diagonal.
        u, v = np.mgrid[-2:3, -1:2].reshape(2, -1)
        x = np.c_[60. * np.sin(0.36 * u), 14. * v, 60. * np.cos(0.36 * u)]
        i = np.flatnonzero((u < 2) & (v < 1))
        cells = (i[:, None] + [0, 3, 4, 0, 4, 1]).reshape(-1, 3)
        n = len(cells)
        t = np.arange(3 * n).reshape(-1, 3)
        x = x[cells.ravel()]
        uv = np.tile([[0., 0.], [1., 0.], [1., 1.]], (n, 1))
        self.q = dict(x=x, t=t, uv=uv, sample=np.arange(len(x))[:, None],
                      sw=np.ones((len(x), 1)), w=np.full((len(x), 1), 255, np.uint8),
                      parent=np.arange(n), source=np.arange(n), active=np.ones(n, bool),
                      typ=np.zeros(n, int), sourceSurface=x.copy())
        self.h = dict(t=t, uv=uv, support=np.zeros(n, int), kind=np.zeros(n, int))
        self.body = dict(x=x, t=t)
        self.offset = 3.

    def fit(self, pin=(), routes=()):
        def surface(p, *_):
            axis = p.copy()
            axis[:, 1] = 0.
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            d = np.full(len(p), self.offset)
            return abs(d), None, None, None, axis, d

        stubs = dict(v4_deformation=SimpleNamespace(normals=lambda _: None, surface=surface),
                     fit=SimpleNamespace(pack=lambda w: (w / 2).astype(np.uint8)))
        with patch.object(sys, "path", [str(HERE), *sys.path]), patch.dict(sys.modules, stubs):
            import orientation
            sys.modules["unbend"] = orientation
            for module in ("shell_fit", "material_stencil"):
                sys.modules.pop(module, None)
            from panel_arcs import arcs
            return arcs(self.q, np.asarray(pin, int), self.h, self.body, routes)

    def test_split_in_all_charts_without_changing_source_addresses(self):
        out, panel = self.fit()
        old = len(self.q["x"])
        self.assertTrue(panel.all())
        self.assertGreater(len(out["x"]), old)
        for key in ("x", "w", "uv", "sourceSurface"):
            np.testing.assert_array_equal(out[key][:old], self.q[key])
        np.testing.assert_array_equal(out["sample"], self.q["sample"])
        lifted = out["x"][old:]
        chord = out["sourceSurface"][old:]
        self.assertTrue(np.all(np.linalg.norm(lifted[:, [0, 2]], axis=1) >
                               np.linalg.norm(chord[:, [0, 2]], axis=1)))
        self.assertTrue(np.all(np.linalg.norm(lifted - chord, axis=1) <= 2.350001))
        _, count = np.unique(lifted.round(6), axis=0, return_counts=True)
        np.testing.assert_array_equal(count, 2)
        np.testing.assert_array_equal(out["w"].sum(1), 255)

    def test_sewn_corners_rigid_attachments_and_loose_panels_stay_put(self):
        self.assertIs(self.fit(np.arange(len(self.q["x"])))[0], self.q)
        faces = list(range(len(self.h["t"])))
        for kind in ("rigid-shell", "seam-supported"):
            self.assertIs(self.fit(routes=[dict(kind=kind, faces=faces)])[0], self.q)
        self.offset = 21.
        self.assertIs(self.fit()[0], self.q)
        self.offset = 2.
        self.h["support"][:] = 4
        self.assertIs(self.fit()[0], self.q)

    def test_normal_filter_reduces_facet_jump_without_touching_other_charts(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            from surface_normals import normals

        i, j = np.mgrid[-4:5, -3:4].reshape(2, -1)
        x = np.c_[i * 6., j * 6., np.where(i == 0, 1.2, 0.)]
        rows = np.flatnonzero((i < 4) & (j < 3))
        t = (rows[:, None] + [0, 7, 8, 0, 8, 1]).reshape(-1, 3)
        t = np.vstack([t, t + len(x)])
        x = np.vstack([x, x + [0., 0., 0.1]])
        original = x[t].copy()
        authored = np.broadcast_to([0., 0., 1.], original.shape)
        baseline = normals(x, t, original, authored)
        fitted = normals(x, t, original, authored, t[:, 0] < len(i))
        self.assertLess(np.max(abs(fitted[:len(i), 0])), np.max(abs(baseline[:len(i), 0])))
        np.testing.assert_array_equal(fitted[len(i):], baseline[len(i):])
        np.testing.assert_allclose(np.linalg.norm(fitted, axis=1), 1.)
