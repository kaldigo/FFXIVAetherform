"""V4 double-sided cloth shares positions while retaining render corners."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/refit"))
from garment_topology import (opposite_faces, physical_corner_normals,
                              physical_directions, weld_garment)
from normal_tessellation import split_cells


def sample():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    return dict(sourcePosition=np.array([vertices, vertices[::-1]]),
                sourceNormal=np.repeat([[[0., 0., 1.]], [[0., 0., -1.]]], 3, axis=1),
                sourceMesh=np.zeros(2, int), sourceMaterial=np.zeros(2, int),
                sourceFace=np.arange(2), sharedReverseFaces=True)


class SharedFaces(unittest.TestCase):
    def test_shared_motion_and_independent_shading(self):
        s = sample()
        s['sourcePosition'][1, 1, 2] += .000005
        v, t = weld_garment(s)
        np.testing.assert_array_equal(t[0], t[1, ::-1])
        direction, back = physical_directions(dict(s, triangles=t), v, s['sourceNormal'])
        np.testing.assert_allclose(direction[:, 2], 1.)
        normals = physical_corner_normals(v, t, back)
        np.testing.assert_allclose(normals, s['sourceNormal'], atol=.00001)

    def test_independent_layers(self):
        for key in ('sourceMaterial', 'sourceMesh', 'gap', 'legacy', 'same'):
            with self.subTest(key=key):
                s = sample()
                if key == 'legacy':
                    del s['sharedReverseFaces']
                elif key == 'gap':
                    s['sourcePosition'][1, :, 2] += .0002
                elif key == 'same':
                    s['sourcePosition'][1] = s['sourcePosition'][0]
                else:
                    s[key][1] = 1
                v, t = weld_garment(s)
                self.assertFalse(np.intersect1d(*t).size)

    def test_ambiguous_and_degenerate(self):
        t = np.array([[0,1,2], [2,1,0], [1,2,0], [2,2,3], [3,2,2]])
        self.assertEqual(len(opposite_faces(t, np.zeros(len(t), int))[0]), 0)

    def test_equal_diagonals(self):
        v = np.array([[0.,0,0], [1.,0,0], [1.,1,0], [.5,0,0], [1,.5,0]])
        t = np.array([[0,1,2], [2,1,0]])
        mid = np.array([[3,4,-1], [4,3,-1]])
        out, bary, parent = split_cells(v, t, np.stack([np.eye(3)]*2), np.arange(2),
                                         mid, mid >= 0, shared_faces=True)
        self.assertEqual(len(opposite_faces(out, np.zeros(len(out), int))[0]), 3)
        np.testing.assert_allclose(bary @ v[t[parent]], v[out])


if __name__ == '__main__':
    unittest.main()
