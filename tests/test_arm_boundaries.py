"""Shared arm boundaries for the shape resolver."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'runtime' / 'shapes'))
import arm_boundaries as arms


class ArmBoundaries(unittest.TestCase):
    def test_both_sleeve_masks_share_the_cut_edges(self):
        points = np.array([[190., 1200., 0.], [500., 1120., 0.], [510., 1100., 20.]])
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp)/'body.npz', positions=points, triangles=[[0, 1, 2]])
            for layout in ('female', 'standard'):
                for distal in (2, 3):
                    tables = dict(Attributes=['atr_ude', 'atr_hij'],
                                  SubMeshes=[dict(AttributeMask=i) for i in (0, 1, distal)])
                    corners = [dict(afFace=0, afBary=w, positionMm=p, group=i,
                                    uv=[0., 0.], normal=[0., 0., 1.])
                               for i, (p, w) in enumerate(zip(points, np.eye(3)))]
                    draw = dict(faces=[dict(submesh=i, corners=corners) for i in range(3)])
                    arms.split_arms(draw, dict(tables=tables), tmp, [0], layout)
                    regions = [{tuple(c['positionMm']) for f in draw['faces'] if f['submesh']==i
                                for c in f['corners']} for i in range(3)]
                    self.assertEqual(len(regions[0] & regions[1]), 2)
                    self.assertEqual(len(regions[1] & regions[2]), 2)
                    self.assertFalse(regions[0] & regions[2])

    def test_mutual_pin_keeps_nearby_distinct_leg_point(self):
        # A slightly displaced shared point and another nearby skin cut
        # must not both collapse onto the same canonical vertex.
        ref=np.array([[92.,700.,0.]])
        rows=[dict(positionMm=[92.,y,0.]) for y in (700.1,700.1,700.19)]
        draw=dict(faces=[dict(corners=rows)])
        with patch.object(arms, 'targets', return_value=[(0,ref,ref,[{'leg':255}])]):
            arms.canonical_positions(draw,{},'female',legs=True)
        for c in rows[:2]:
            self.assertEqual(c['positionMm'],ref[0].tolist())
            self.assertEqual(c['armWeights'],{'leg':255})
        self.assertEqual(rows[2]['positionMm'][1],700.19)
        self.assertNotIn('armWeights',rows[2])

    def test_pins_splits_collapses_and_shared_cuff(self):
        def loop(n):
            a = np.arange(n)*2*np.pi/n
            return np.column_stack([np.full(n, 450.), 20*np.sin(a), 20*np.cos(a)])

        for count in (6, 12):
            source = loop(8)
            target = loop(count)[::-1]+[1., 0., 0.]
            weights = [dict(hand=i+1, arm=254-i) for i in range(count)]
            def corner(i):
                p = source[i%8]+[6.*(i//8), 0., 0.]
                return dict(group=i, positionMm=p.tolist(), sourcePositionMm=p.tolist(),
                            sourceBodyAnchorMm=p.tolist(), normal=[0., 1., 0.],
                            bary=[1., 0., 0.], uv=[0., 0.])
            faces = []
            for i in range(8):
                j = (i+1)%8
                for row in ((i, j, i+8), (j, j+8, i+8)):
                    faces.append(dict(corners=list(map(corner, row))))
            draw = dict(mesh=1, faces=faces)
            other = dict(mesh=0, faces=[dict(corners=list(map(corner, [8, 9, 10])))])
            data = dict(meshes=[draw, other], movement={})
            with patch.object(arms, 'stock_loops', return_value=[(2, source)]), \
                 patch.object(arms, 'targets', return_value=[(2, source, target, weights)]):
                self.assertEqual(arms.gloves(data, {1}, {}, 'female')[0]['pinned'], count)
            points = {}
            for row in data['meshes']:
                for f in row['faces']:
                    for c in f['corners']:
                        g = c['group']
                        self.assertEqual(points.setdefault(g, c['positionMm']), c['positionMm'])
            for i in range(count):
                self.assertEqual(points[16+i], target[i].tolist())
                self.assertEqual(data['movement'][16+i], weights[i])
            self.assertGreater(arms.on_loop(source+[23., 0., 0.], source), 22.)


if __name__ == '__main__':
    unittest.main()
