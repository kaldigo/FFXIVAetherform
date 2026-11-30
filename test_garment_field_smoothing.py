import unittest
import numpy as np
from garment_field_smoothing import smooth

def fixture():
    p=np.array([[x,y,.03*x*x+.02*y*y] for y in range(21) for x in range(21)],float);t=[]
    for y in range(20):
        for x in range(20):
            i=y*21+x;t.extend([[i,i+1,i+21],[i+1,i+22,i+21]])
    return p,np.array(t)

class FieldSmoothingTests(unittest.TestCase):
    def test_affine_deformation_is_preserved(self):
        p,t=fixture();q=p@np.array([[1.2,.1,0],[0,.9,0],[0,.05,1.1]])+np.array([7,-3,2])
        result,_,_=smooth(p,q,t,np.ones(len(t),bool),np.zeros(len(p),bool),5,2)
        np.testing.assert_allclose(result,q,atol=1e-10)

    def test_added_ripple_reduced_and_interfaces_exact(self):
        p,t=fixture();q=p.copy();q[:,2]+=.12*np.cos(p[:,0]*2)*np.cos(p[:,1]*2)
        domain=np.ones(len(t),bool);fixed=p[:,0]<3
        result,data,report=smooth(p,q,t,domain,fixed,5,2)
        core=(p[:,0]>6)&(p[:,0]<16)&(p[:,1]>4)&(p[:,1]<16)
        self.assertLess(np.std((result-p)[core,2]),np.std((q-p)[core,2])*.4)
        np.testing.assert_array_equal(result[data['protectedVertex']],q[data['protectedVertex']])
        self.assertEqual(report['acceptedFraction'],1.)

    def test_source_shape_and_disconnected_sheets_remain(self):
        p,t=fixture();p=np.r_[p,p+[0,0,.1]];t=np.r_[t,t+len(p)//2]
        q=p.copy();q[:len(p)//2]+=np.array([0,0,2]);q[len(p)//2:]-=np.array([0,0,2])
        result,_,_=smooth(p,q,t,np.ones(len(t),bool),np.zeros(len(p),bool),5,2)
        np.testing.assert_allclose(result,q,atol=1e-10)

if __name__=='__main__':unittest.main()
