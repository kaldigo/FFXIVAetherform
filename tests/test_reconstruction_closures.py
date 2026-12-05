import unittest
import numpy as np
from reconstruction_closures import detect,protect,lock_controls
from reference_surface import patches,evaluate


class NativeClosureTests(unittest.TestCase):
    def test_only_ill_conditioned_unshaped_faces_are_classified_as_closures(self):
        p=np.array([[[0.,0,0],[1,0,0],[1,1e-10,0]],[[0,0,0],[1,0,0],[1,1e-4,0]],[[0,0,0],[1,0,0],[1,1e-10,0]]])
        np.testing.assert_array_equal(detect(dict(sourcePosition=p,sourceShapeFace=np.array([-1,-1,2]))),[True,False,False])

    def test_topology_and_texture_arrays_are_retained_and_closure_samples_are_protected(self):
        control=dict(triangles=np.array([[0,1,2],[2,1,3]]),sourceFace=np.array([0,1]));a=dict(reconstructionProtectedVertices=[3],reconstructionHardVertices=[3]);before=control['triangles'].copy()
        result,report=protect(a,control,np.array([True,False]));np.testing.assert_array_equal(control['triangles'],before)
        self.assertEqual(result['reconstructionHardVertices'],[0,1,2,3]);self.assertEqual(a['reconstructionHardVertices'],[3]);self.assertTrue(report['renderChartsRetained'])

    def test_later_edge_reconstruction_cannot_inflate_the_native_closure(self):
        p=np.array([[0.,0,0],[1,0,0],[1,1e-10,0],[0,1,0]]);t=np.array([[0,1,2],[1,0,3]]);bad=np.array([True,False]);source=dict(sourcePosition=p[t]);n=np.tile([0.,0,1],(2,3,1));linear,_=patches(p[t],n,t,flat_faces=bad);changed={key:value.copy() for key,value in linear.items()}
        changed[2,1,0][:,2]=3;changed[1,2,0][:,2]=4;changed[1,1,1][0,2]=5
        lock_controls(changed,source,t,bad,linear);b=np.array([[.2,.3,.5]])
        np.testing.assert_allclose(evaluate(changed,np.array([0]),b),b@p[t[0]],atol=1e-15)
        np.testing.assert_array_equal(changed[2,1,0][0],changed[1,2,0][1])
