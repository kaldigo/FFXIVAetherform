"""Integration checks with the V4 engine on the Python path."""
import unittest
import numpy as np
from waist_interface import Waist


class WaistTest(unittest.TestCase):
    def setUp(self):
        # One AF insert at a quarter of the first source edge.
        self.x = np.array([[0.,0,0], [4.,0,0], [2.,3,0], [2.,1,0]])
        vs = [dict(vertex=i, normal=[0,0,1], position=(p/1000).tolist(), weights={'hip':255})
              for i,p in enumerate(np.vstack([self.x,[1.,0,0]]))]
        slot = dict(vertices=vs, indices=[0,4,3,4,1,3,1,2,3,2,0,3])
        self.waist = Waist(dict(_top=slot, _dwn=slot,
                                sourceInterfaces=self.x[[[0,1],[1,2],[2,0]]]))

    def test_reverse_and_reapply(self):
        split = self.waist.split(self.x, np.array([[1,0,3]]))
        np.testing.assert_array_equal(split.triangles, [[1,4,3],[4,0,3]])
        y = split.interpolate(self.x)
        np.testing.assert_allclose(y[4], [1,0,0])
        y += 10
        split.constrain(y,self.waist)
        np.testing.assert_allclose(y[[1,4,0]], [[4,0,0],[1,0,0],[0,0,0]])
        np.testing.assert_allclose(y[3], self.x[3]+10)

    def test_internal_edge_across_uv_cut(self):
        x = np.vstack([self.x,self.x[:2],[2,-1,0]])
        t = np.array([[0,1,3],[5,4,6]])
        self.assertIs(self.waist.split(x,t).triangles,t)

    def test_coincident_corners_keep_distinct_uvs(self):
        x = np.vstack([self.x,self.x[0]])
        z = self.waist.split(x,np.array([[0,1,3],[1,2,3],[2,4,3]]))
        self.assertEqual(z.pins[0],z.pins[4])
        uv = z.interpolate(np.arange(5,dtype=float))
        self.assertEqual(uv[4],4)
        self.assertEqual(uv[5],.25)
        self.assertEqual(len(z.protected),4)



    def test_adaptive_lineage_and_locked_edges(self):
        from normal_tessellation import refine
        from waist_interface import split_control
        t = np.array([[0,1,3],[1,2,3],[2,0,3]])
        split = self.waist.initialize(self.x,t)
        v,f,source,bary = split_control(split,self.x,t)
        for spacing in (.5,.25):
            v,f,parents,b = refine(v,f,spacing,locked_edges=self.waist.segments)
            source,bary = source[parents],b @ bary[parents]
            self.waist.check(f)
            np.testing.assert_allclose(v[f],bary @ self.x[t[source]],atol=1e-10)
        self.assertEqual(len(self.waist.export()),4)

    def test_arap_holds_waist_against_guide(self):
        from v4_deformation import arap, positional_pairs
        t = np.array([[0,1,3],[1,2,3],[2,0,3]])
        split = self.waist.initialize(self.x,t)
        v = split.interpolate(self.x)
        fitted = arap(v,split.triangles,v+1,positional_pairs(v,v),pins=self.waist.driver())[0]
        np.testing.assert_array_equal(fitted[self.waist.ids],self.waist.fixed)
        self.assertGreater(np.linalg.norm(fitted[3]-v[3]),0)
