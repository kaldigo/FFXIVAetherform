import unittest
import numpy as np
from garment_multiscale_fairing import average,residual
from clean_reference import normals

def fixture():
    p=np.array([[x,y,.015*x*x+.01*y*y] for y in range(17) for x in range(17)],float);t=[]
    for y in range(16):
        for x in range(16):
            i=y*17+x;t.extend([[i,i+1,i+17],[i+1,i+18,i+17]])
    return p,np.array(t)

class MultiscaleFairingTests(unittest.TestCase):
    def test_matching_reference_noop(self):
        p,t=fixture();v,_,r=average(p,p,t,np.ones(len(t),bool),normals(p,t),lambda x:normals(x,t),radii=(3.,5.,7.),broad_radius=12.,iterations=2)
        np.testing.assert_array_equal(v,p);self.assertEqual(r['excessRmsBefore'],0.)

    def test_source_directions_are_not_morph_targets(self):
        p,t=fixture();q=p.copy();q[:,2]+=.25*np.cos(p[:,0]*1.5)*np.cos(p[:,1]*1.5);R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        args=dict(radii=(3.,5.,7.),broad_radius=12.,iterations=2)
        v,_,_=average(p,q,t,np.ones(len(t),bool),normals(p,t),lambda x:normals(x,t),**args)
        other,_,_=average(p,q,t,np.ones(len(t),bool),normals(p,t)@R,lambda x:normals(x,t),**args)
        np.testing.assert_allclose(v,other,atol=1e-10)

    def test_ripples_reduce_with_broad_shape_and_boundaries_preserved(self):
        p,t=fixture();q=p.copy();q[:,2]+=.25*np.cos(p[:,0]*1.5)*np.cos(p[:,1]*1.5)
        v,data,r=average(p,q,t,np.ones(len(t),bool),normals(p,t),lambda x:normals(x,t),radii=(3.,5.,7.),broad_radius=12.,iterations=3)
        np.testing.assert_array_equal(v[data['protectedVertex']],q[data['protectedVertex']])
        self.assertLess(r['excessRmsAfter'],r['excessRmsBefore']);self.assertLessEqual(r['broadPatchAverageMovementMaximumMm'],.25)
        history=[x['excessRms'] for x in r['history']]
        self.assertTrue(all(b<=a for a,b in zip(history,history[1:])))

if __name__=='__main__':unittest.main()
