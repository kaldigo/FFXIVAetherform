"""Post-replacement simplification must never rewrite skin or open joins."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/refit"))
from v4_simplification import simplify_export


class NativeReduction(unittest.TestCase):
    def setUp(self):
        self.tri = np.array([[0,1,3], [1,2,3], [2,0,3]])
        bary = np.vstack([np.eye(3), np.full(3, 1/3)])
        self.low = dict(triangles=self.tri, position=np.array([
            [0.,0.,0.], [3.,0.,0.], [0.,3.,0.], [1.,1.,.2]]),
            cornerNativeFace=np.zeros((3,3), dtype=int),
            cornerNativeBarycentric=bary[self.tri], uv=bary[self.tri, :2],
            normal=np.zeros((3,3,3)), sourceHighVertex=np.arange(4),
            sourcePart=np.zeros(3, dtype=int))
        self.cloth = dict(mesh=0, faces=[
            dict(id=i, shaped=True, submesh=4, corners=[dict(group=v) for v in face])
            for i,face in enumerate(self.tri)])
        self.skin = dict(mesh=1, faces=[dict(id=0, corners=[
            dict(fittingSkin=True, positionMm=p) for p in
            [[0.,0.,2.], [3.,0.,2.], [0.,3.,2.]]])])
        self.payload = dict(meshes=[self.cloth, self.skin])

    def run_reduction(self, waist=(), indices=((0,1,2),)):
        with patch('v4_simplification._reduce', return_value=np.array(indices)):
            return simplify_export(self.payload, self.low, {1}, waist)

    def test_reuse_corners_and_leave_replacement_unchanged(self):
        original = deepcopy(self.skin)
        result = self.run_reduction()
        self.assertEqual(result['outputTriangles'], 2)
        self.assertEqual(self.skin, original)
        face, = self.cloth['faces']
        self.assertEqual([c['group'] for c in face['corners']], [0,1,2])
        self.assertTrue(face['shaped'])
        self.assertEqual(face['submesh'], 4)

    def test_waist_and_split_contact(self):
        original = deepcopy(self.cloth)
        self.run_reduction(waist={1})
        self.assertEqual(self.cloth, original)
        self.skin['faces'][0]['corners'][0]['positionMm'] = [.01,0.,0.]
        self.run_reduction()
        self.assertEqual(self.cloth, original)

    def test_skin_crossing_rolls_back_patch(self):
        for c, p in zip(self.skin['faces'][0]['corners'],
                        [[.9,.9,-.05], [1.1,.9,.05], [.9,1.1,.05]]):
            c['positionMm'] = p
        result = self.run_reduction()
        self.assertEqual(result['contactRollbacks'], 1)
        self.assertEqual(len(self.cloth['faces']), 3)

    def test_inversion_and_excessive_deviation(self):
        self.assertIn('skipped', self.run_reduction(indices=[[2,1,0]]))
        self.low['position'][3,2] = 1.
        self.run_reduction()
        self.assertEqual(len(self.cloth['faces']), 3)
