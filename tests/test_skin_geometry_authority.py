import unittest
import numpy as np
from garment_skin_mapping import geometry_addresses
from reference_surface import patches,evaluate


class SkinGeometryAuthorityTests(unittest.TestCase):
    def test_estimated_corners_follow_completed_map_but_cannot_replace_trusted_or_cut_pins(self):
        p=np.array([[10.,0,0],[12,0,0],[10,2,0],[10,4,0],[12,4,0],[10,6,0]])
        t=np.array([[0,1,2],[3,4,5]]);c,_=patches(p[t],np.tile([0.,0,1],(2,3,1)),t)
        binding=dict(bodyFace=np.array([0,0,0]),bodyBary=np.tile([1.,0,0],(3,1)),canonicalBodyCutVertex=np.array([False,False,True]))
        f,b,_=geometry_addresses(np.array([0,1,2]),np.ones(3,int),np.tile([1.,0,0],(3,1)),dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),c,c,binding,np.tile([10.,0,0],(3,1)),np.array([False,True,False]))
        np.testing.assert_array_equal(f,[1,0,0])

    def test_distinct_render_charts_cannot_move_a_physical_pin(self):
        p=np.array([[10.,0,0],[12,0,0],[10,2,0],[10,4,0],[12,4,0],[10,6,0]])
        t=np.array([[0,1,2],[3,4,5]]);c,_=patches(p[t],np.tile([0.,0,1],(2,3,1)),t)
        rf=np.array([0,1]);rb=np.array([[.5,.25,.25]]*2);binding=dict(bodyFace=np.array([0]),bodyBary=np.array([[.5,.25,.25]]))
        f,b,records=geometry_addresses(np.array([0,0]),rf,rb,dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),c,c,binding,np.array([[10.5,.5,0]]))
        np.testing.assert_array_equal(f,[0,0]);np.testing.assert_array_equal(b,binding['bodyBary'][[0,0]])
        np.testing.assert_array_equal(rf,[0,1]);np.testing.assert_array_equal(rb,[[.5,.25,.25]]*2)
        self.assertEqual(records,[])
        f,b,records=geometry_addresses(np.array([0,0]),rf,rb,dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),c,c,binding,np.array([[10.5,.5,0]]),np.array([False,False]))
        np.testing.assert_array_equal(f,[0,0]);np.testing.assert_array_equal(b,binding['bodyBary'][[0,0]])
        self.assertIn('no common physical edge',records[0]['method'])

    def test_centre_chart_boundary_is_not_mistaken_for_a_bilateral_seam(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,4,0],[1,4,0],[0,5,0]])
        t=np.array([[0,1,2],[3,4,5]]);c,_=patches(p[t],np.tile([0.,0,1],(2,3,1)),t)
        binding=dict(bodyFace=np.array([0]),bodyBary=np.array([[1.,0,0]]))
        f,b,_=geometry_addresses(np.array([0,0]),np.array([0,1]),np.array([[1.,0,0]]*2),dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),c,c,binding,np.array([[0.,0,0]]))
        np.testing.assert_array_equal(f,[0,0]);np.testing.assert_array_equal(evaluate(c,f,b),[[0.,0,0]]*2)

    def test_proven_bilateral_source_centre_stays_on_the_body_centre(self):
        p=np.array([[-2.,0,0],[-3,0,0],[-2,1,0],[2.,0,0],[3,0,0],[2,1,0],[0.,0,0],[0,1,0],[1,0,0]])
        t=np.array([[0,1,2],[3,4,5],[6,7,8]]);c,_=patches(p[t],np.tile([0.,0,1],(3,3,1)),t)
        binding=dict(bodyFace=np.array([0]),bodyBary=np.array([[1.,0,0]]))
        f,b,records=geometry_addresses(np.array([0,0]),np.array([0,1]),np.array([[1.,0,0]]*2),dict(bodyTriangles=t,mappedPosition=p,targetPosition=p),c,c,binding,np.array([[0.,0,0]]))
        np.testing.assert_allclose(evaluate(c,f,b),[[0.,0,0]]*2,atol=1e-12)
        self.assertEqual(records[0]['method'],'source-proven bilateral centre seam')
