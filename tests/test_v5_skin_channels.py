"""Check the V5 donor against the bare body, independently of MDL readback."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "movement"))
sys.path.insert(0, str(ROOT / "runtime" / "v5"))
import streams


class SkinChannels(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.geometry = self.base / "body"
        self.out = self.base / "donor"
        self.top = self.geometry / "_top"
        self.lower = self.geometry / "_dwn"
        self.top.mkdir(parents=True)
        self.lower.mkdir()
        (self.top / "layout.json").write_text(json.dumps({"Material": "/mt_c0201b0001_bibo.mtrl"}))
        # Use the authored blank and one nonconstant triangle. The body has
        # a UV2 seam along an edge that is continuous in the main skin UV.
        with np.load(ROOT / "runtime" / "movement" / "legacy.npz") as chart:
            triangles = chart["decal"][chart["triangles"]]
            island = np.ptp(triangles, axis=1).max(axis=1) > 1.e-6
            self.blank = triangles[~island][0, 0].astype("<f2")
            self.mark = triangles[island][0].astype("<f2")
            uv = chart["uv"][chart["triangles"][island][0]]
        self.uv = np.vstack([uv, [0.9, 0.9]])
        self.mesh = dict(
            positions=np.c_[self.uv * 100, np.zeros(4)],
            triangles=np.array([[0, 1, 2], [0, 2, 3], [0, 1, 3]]),
            normals=np.tile([0., 0., 1.], (4, 1)),
            weights=np.ones((4, 1)),
            bones=np.array(["root"]),
            uv=self.uv,
        )
        self.groups = np.array(["top", "top", "legs"])
        # Older shape caches can still have UV1 copied into UV2. The
        # exporter must obtain the mark from the authored Legacy atlas.
        stale = np.zeros((4, 12), "<f2")
        stale[:, 8:] = np.tile(self.uv, 2)
        for folder in (self.top, self.lower):
            stale.tofile(folder / "attributes.bin")

    def generate(self, **kwargs):
        with patch.object(streams, "selected", return_value={"geometry": str(self.geometry)}):
            streams.target_reference(self.out, "female", self.mesh, self.groups, **kwargs)

    def read(self, slot):
        folder = self.out / slot
        t = np.fromfile(folder / "indices.bin", "<u2").reshape(-1, 3)
        pos = np.fromfile(folder / "positions.bin", "u1").reshape(-1, 28)
        attr = np.fromfile(folder / "attributes.bin", "u1").reshape(-1, 24)
        return t, pos, attr[:, 16:].view("<f2"), attr[:, 8:12]

    def test_back_seam_is_render_only_and_legs_are_blank(self):
        self.generate()
        t, pos, uv, bitangent = self.read("_top")
        np.testing.assert_allclose(uv[t[0], 2:], self.mark, atol=0.0005)
        self.assertTrue((uv[t[1], 2:] == self.blank).all())
        np.testing.assert_array_equal(uv[t, :2], self.uv[self.mesh["triangles"][:2]].astype("<f2"))
        np.testing.assert_array_equal(pos[t[0, [0, 2]]], pos[t[1, [0, 1]]])
        np.testing.assert_allclose(pos[:, :12].view("<f4")[t] * 1000, self.mesh["positions"][self.mesh["triangles"][:2]], atol=1e-5)
        self.assertTrue((bitangent[:, 1] == 0).all())  # Bibo uses -dP/dV
        _, _, legs, _ = self.read("_dwn")
        self.assertTrue((legs[:, 2:] == self.blank).all())
        np.testing.assert_array_equal(legs[:, :2], self.uv[[0, 1, 3]].astype("<f2"))

    def test_hand_and_foot_donors_never_inherit_the_back(self):
        self.generate(limbs=True)
        for slot in ("_top", "_dwn"):
            _, _, uv, _ = self.read(slot)
            self.assertTrue((uv[:, 2:] == self.blank).all())

    def test_missing_back_is_not_silently_accepted(self):
        self.mesh["uv"] = self.uv + [0.4, 0.4]
        with self.assertRaisesRegex(ValueError, "Missing Legacy decal island"):
            self.generate()

    def test_body_and_fitting_face_order_are_independent_of_render_split(self):
        self.mesh["triangles"][[0, 1]] = self.mesh["triangles"][[1, 0]]
        self.generate()
        t, _, uv, _ = self.read("_top")
        self.assertTrue((uv[t[0], 2:] == self.blank).all())
        np.testing.assert_allclose(uv[t[1], 2:], self.mark, atol=0.0005)

    def test_non_bibo_layout_keeps_its_existing_channels(self):
        with patch.object(streams, "selected", return_value={"geometry": str(self.geometry)}):
            streams.target_reference(self.out, "standard", self.mesh, self.groups)
        for slot in ("_top", "_dwn"):
            _, _, uv, _ = self.read(slot)
            np.testing.assert_array_equal(uv[:, :2], uv[:, 2:])


if __name__ == "__main__":
    unittest.main()
