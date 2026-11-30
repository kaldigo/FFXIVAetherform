import unittest
import numpy as np
from garment_strip_fairing import strip_average
from clean_reference import normals

def fixture():
    p=np.array([[x,y,.003*x*x+.002*y*y] for y in range(25) for x in range(25)],float);t=[]
    for y in range(24):
        for x in range(24):
            i=y*25+x;t.extend([[i,i+1,i+25],[i+1,i+26,i+25]])
    return p,np.array(t)

class StripFairingTests(unittest.TestCase):
    def test_matching_normal_detail_noop(self):
        p,t=fixture();n=normals(p,t);v,_,report=strip_average(p,p,t,np.ones(len(t),bool),n,n,length=20)
        np.testing.assert_array_equal(v,p);self.assertEqual(report['activeStripFits'],0)

    def test_ripple_reduced_and_boundaries_exact(self):
        p,t=fixture();q=p.copy();q[:,2]+=.25*np.cos(p[:,0]*1.5)*np.cos(p[:,1]*1.5)
        v,data,report=strip_average(p,q,t,np.ones(len(t),bool),normals(p,t),normals(q,t),length=20)
        np.testing.assert_array_equal(v[data['protectedVertex']],q[data['protectedVertex']])
        self.assertGreater(report['activeStripFits'],0)
        self.assertLess(report['weightedStripResidualAfter'],report['weightedStripResidualBefore'])
        self.assertLessEqual(report['broadPatchAverageMovementMaximumMm'],.25)
        core=(p[:,0]>7)&(p[:,0]<17)&(p[:,1]>7)&(p[:,1]<17)
        self.assertLess(np.std((v-p)[core,2]),np.std((q-p)[core,2]))

    def test_rotated_reference_normals_do_not_change_target(self):
        p,t=fixture();q=p.copy();q[:,2]+=.25*np.cos(p[:,0]*1.5)*np.cos(p[:,1]*1.5);ref=normals(p,t);n=normals(q,t)
        v,_,_=strip_average(p,q,t,np.ones(len(t),bool),ref,n,length=20)
        R=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        other,_,_=strip_average(p,q,t,np.ones(len(t),bool),ref@R,n,length=20)
        np.testing.assert_allclose(v,other,atol=1e-10)

    def test_source_compression_ridge_near_material_join_is_fixed(self):
        p,t=fixture();p[:,2]=.8*np.exp(-(p[:,1]-7.)**2/3.)
        domain=p[t,1].mean(1)>4.;q=p.copy();q[:,2]+=.1*np.cos(p[:,0])*np.cos(p[:,1])
        v,data,report=strip_average(p,q,t,domain,normals(p,t),normals(q,t),length=20)
        self.assertGreater(report['sourceFeatureVertices'],0)
        np.testing.assert_array_equal(v[data['sourceFeatureVertex']],q[data['sourceFeatureVertex']])

if __name__=='__main__':unittest.main()
