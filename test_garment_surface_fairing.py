import unittest
import numpy as np
from garment_surface_fairing import fair
from clean_reference import normals

def fixture():
    p=np.array([[x,y,.015*x*x+.01*y*y] for y in range(17) for x in range(17)],float);t=[]
    for y in range(16):
        for x in range(16):
            i=y*17+x;t.extend([[i,i+1,i+17],[i+1,i+18,i+17]])
    return p,np.array(t)

class SurfaceFairingTests(unittest.TestCase):
    def test_matching_smoothness_is_noop(self):
        p,t=fixture();v,_,_=fair(p,p,t,np.ones(len(t),bool),normals(p,t),detail_radius=3,broad_radius=8)
        np.testing.assert_allclose(v,p,atol=1e-10)

    def test_normals_are_budget_not_target_directions(self):
        p,t=fixture();q=p.copy();q[:,2]+=.15*np.cos(p[:,0]*2)*np.cos(p[:,1]*2);ref=normals(p,t)
        R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        v,_,_=fair(p,q,t,np.ones(len(t),bool),ref,detail_radius=3,broad_radius=8)
        other,_,_=fair(p,q,t,np.ones(len(t),bool),ref@R,detail_radius=3,broad_radius=8)
        np.testing.assert_allclose(v,other,atol=1e-10)

    def test_excess_detail_decreases_and_pins_hold(self):
        p,t=fixture();q=p.copy();q[:,2]+=.15*np.cos(p[:,0]*2)*np.cos(p[:,1]*2)
        v,data,report=fair(p,q,t,np.ones(len(t),bool),normals(p,t),detail_radius=3,broad_radius=8)
        np.testing.assert_array_equal(v[data['protectedVertex']],q[data['protectedVertex']])
        self.assertLess(report['excessNormalDetailAfter']['rms'],report['excessNormalDetailBefore']['rms'])
        self.assertLess(report['broadAverageMovementMaximumMm'],.05)

if __name__=='__main__':unittest.main()
