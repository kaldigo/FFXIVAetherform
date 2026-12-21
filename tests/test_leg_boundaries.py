"""Stock boot visibility must agree across body generation and refits."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime' / 'shapes'))
from leg_boundaries import arm_distances, bare, replacement


class LegBoundaries(unittest.TestCase):
    def test_sleeve_planes_are_mirrored_and_exclude_waist(self):
        points = np.array([[110., 1030., 0.], [350., 1200., 0.], [530., 1100., 0.]])
        for layout in ('female', 'standard'):
            d = arm_distances(points, layout)
            np.testing.assert_allclose(d, arm_distances(points * [-1,1,1], layout))
            np.testing.assert_array_equal(d < 0, [[False, False], [True, False], [True, True]])

    def test_bare_and_replaced(self):
        for layout in ('female', 'standard'):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as folder:
                self.check(Path(folder), layout)

    def check(self, folder, layout):
        # Include shared edges, an authored ankle and a translated replacement
        # so using post-Customize+ height would put the cuts in the wrong place.
        p = np.array([[x, y, 30.] for y in (800, 600, 300, 150) for x in (60, 110)])
        t = np.array([[i, i+1, i+2] for i in range(6)], dtype='<u2')
        np.savez(folder/'body.npz', positions=p, triangles=t)
        stream = np.zeros((len(p), 28), dtype='u1')
        stream[:, :12] = (p/1000).astype('<f4').view('u1')
        stream[:, 12] = 255
        stream[:, 20] = np.arange(len(p))
        stream.tofile(folder/'positions.bin')
        attrs = np.zeros((len(p), 24), dtype='u1')
        attrs[:, :8] = np.array([0, 0, 1, 0], dtype='<f2').view('u1')
        attrs.tofile(folder/'attributes.bin')
        t.tofile(folder/'indices.bin')
        bare(folder, layout)
        new = np.fromfile(folder/'visible-positions.bin', 'u1').reshape(-1, 28)
        np.testing.assert_array_equal(new[:len(stream)], stream)
        self.assertTrue((new[:, 12:20].sum(1) == 255).all())
        x = new[:, :12].view('<f4').astype(float)*1000
        sizes = np.fromfile(folder/'visible-counts.bin', '<i4')
        parts = np.split(np.fromfile(folder/'visible-indices.bin', '<u2'), sizes.cumsum()[:2])
        self.assertTrue(set((6, 7)).issubset(parts[2]))
        tables = dict(Attributes=['atr_sne', 'atr_hiz'], SubMeshes=[dict(AttributeMask=m) for m in (0, 2, 1)])
        faces = []
        for i, tri in enumerate(t):
            corners = [dict(afFace=i, afBary=b, group=int(v), positionMm=p[v]+[0, 95, 0],
                            uv=[0., 0.], normal=[0., 0., 1.]) for v, b in zip(tri, np.eye(3))]
            faces.append(dict(id=i, corners=corners, submesh=i//2))
        draw = dict(faces=faces)
        replacement(draw, dict(tables=tables), folder, np.arange(len(t)), layout)
        for part, indices in enumerate(parts):
            points = [c['positionMm'] for f in draw['faces'] if f['submesh'] == part for c in f['corners']]
            np.testing.assert_allclose(np.asarray(points)-[0, 95, 0], x[indices], atol=.0002)


if __name__ == '__main__':
    unittest.main()
