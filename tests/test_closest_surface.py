import unittest
import numpy as np
from compare_af_bases import closest_surface


class CompleteSurfaceProjectionTests(unittest.TestCase):
    def test_a_large_triangle_outside_the_initial_centroid_neighbours_can_win(self):
        small=np.array([[-.2,-.2,1.],[.2,-.2,1.],[0,.2,1.]])
        triangles=np.stack([small+[i*.001,0,0] for i in range(20)]+[np.array([[-.1,-.1,.1],[100,-.1,.1],[-.1,100,.1]])])
        d,f,b=closest_surface(np.array([[0.,0,0]]),triangles)
        self.assertEqual(int(f[0]),20);np.testing.assert_allclose(d,[.1],atol=1e-15)
        np.testing.assert_allclose(b[0]@triangles[f[0]],[0,0,.1],atol=1e-12)

    def test_equal_minima_keep_consistent_addresses_across_query_chunks(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0]]);triangles=np.array([a,a,a+[0,0,2]])
        points=np.array([[.2,.2,.1],[.3,.1,-.1],[1.2,.2,0],[.1,.1,1.9]])
        batched=closest_surface(points,triangles,chunk=4);single=closest_surface(points,triangles,chunk=1)
        for x,y in zip(batched,single):np.testing.assert_array_equal(x,y)
        d,f,b=batched;projected=np.einsum('ni,nij->nj',b,triangles[f]);np.testing.assert_allclose(np.linalg.norm(projected-points,axis=1),d,atol=1e-12)
        np.testing.assert_allclose(b.sum(1),1.,atol=1e-15)
