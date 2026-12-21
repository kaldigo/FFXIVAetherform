import sys
import unittest
from pathlib import Path

import numpy as np

runtime = Path(__file__).resolve().parents[1] / "runtime"
sys.path[:0] = [str(runtime / "refit"), str(runtime / "shapes")]

from garment_topology import weld_garment
from uv_clearance import CoverageSurface
from hip_join import clear_isolated_contacts


class ReportedFits(unittest.TestCase):
    def test_reversed_lining_keeps_both_native_addresses(self):
        a = np.array([[0.,0.,0.], [0.,20.,0.], [20.,0.,0.]])
        b = a[[0,2,1]].copy()
        b[1,2] = .00152
        source = dict(sourcePosition=np.array([a,b]),
                      sourceNormal=np.array([[[0.,0.,-1.]]*3,[[0.,0.,1.]]*3]),
                      sharedReverseFaces=True, sourceMesh=np.zeros(2,int),
                      sourceMaterial=np.zeros(2,int))
        v,t = weld_garment(source)
        np.testing.assert_array_equal(t[0],t[1,[0,2,1]])
        np.testing.assert_allclose(v[t],source["sourcePosition"],atol=.001,rtol=0)
        b[:,2] += 1.
        source["sourcePosition"][1] = b
        v,t = weld_garment(source)
        self.assertFalse(np.intersect1d(t[0],t[1]).size)

    def test_only_close_enclosed_stock_exclusions(self):
        rim = np.array([[[-50.,-50.,0.],[0.,-50.,0.],[0.,50.,0.]]])
        face = np.array([[[0.,-50.,0.],[100.,-50.,0.],[0.,50.,0.]]])
        full = np.vstack([rim,face])
        ref = CoverageSurface(rim,np.zeros((1,3,2)),[],[],
                              full_reference=full,enclosure=full)
        p = np.array([[30.,0.,-15.],[25.,-4.,1.],[35.,-4.,1.],
                      [35.,4.,1.],[25.,4.,1.]])
        t = np.array([[0,1,2],[0,2,3],[0,3,4],[0,4,1]])
        ref.bridge_cutouts(p,t[:-1])
        self.assertAlmostEqual(ref.gap(p[:1])[0],-15.)
        ref.bridge_cutouts(p,t)
        self.assertEqual(ref.gap(p[:1])[0],0.)

    def test_fold_clearance_preserves_sewn_anchors(self):
        v = np.array([[-8.,-8.,2.],[8.,-8.,2.],[8.,8.,2.],[-8.,8.,2.],[0.,0.,-2.]])
        t = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        body = np.array([[[-50.,-50.,0.],[50.,-50.,0.],[50.,50.,0.]],
                         [[-50.,-50.,0.],[50.,50.,0.],[-50.,50.,0.]]])
        protected = np.zeros(len(v),bool)
        corrected = clear_isolated_contacts(v,t,body,protected)
        self.assertGreater(corrected[:,2].min(),0.)
        protected[4]=True
        np.testing.assert_array_equal(clear_isolated_contacts(v,t,body,protected),v)
