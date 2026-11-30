import unittest
import numpy as np
from garment_body_field import displacement


def fixture():
    p=np.array([[x,y,.05*x*x+.03*y*y] for y in range(7) for x in range(7)],float);t=[]
    for y in range(6):
        for x in range(6):
            i=y*7+x;t.extend([[i,i+1,i+7],[i+1,i+8,i+7]])
    t=np.array(t);face=np.arange(len(t));query=p[t].mean(1)
    return p,t,face,query


class CommonBodyFieldTests(unittest.TestCase):
    def test_affine_and_rigid_deformations_are_preserved(self):
        p,t,f,q=fixture();p[:,2]=0;q=p[t].mean(1);A=np.array([[1.1,.1,.03],[-.05,.9,.1],[.02,.05,1.03]]);shift=np.array([2.,3.,-1])
        d,r=displacement(p,p@A.T+shift,t,q,f,radius=4.)
        np.testing.assert_allclose(q+d,q@A.T+shift,atol=1e-10)
        p,t,f,q=fixture()
        angle=.3;R=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        d,_=displacement(p,p@R.T+shift,t,q,f,radius=4.)
        np.testing.assert_allclose(q+d,q@R.T+shift,atol=1e-10)

    def test_local_noise_reduced_without_changing_constant_body_motion(self):
        p,t,f,q=fixture();noise=.08*np.sin(np.arange(len(p))*2.8);target=p+[1.,2,3];target[:,2]+=noise
        d,_=displacement(p,target,t,q,f,radius=4.)
        self.assertLess(np.std(d[:,2]-3),np.std(noise)*.6)
        # Noise also perturbs the estimated rotation on this curved sheet;
        # tangential leakage must remain small relative to the input noise.
        np.testing.assert_allclose(d[:,:2],np.tile([1.,2],(len(q),1)),atol=1e-3)

    def test_close_disconnected_sheets_do_not_mix(self):
        p,t,f,q=fixture();count=len(p);p2=np.r_[p,p+[0,0,.1]];t2=np.r_[t,t+count];q2=np.r_[q,q+[0,0,.1]];f2=np.arange(len(t2))
        target=p2.copy();target[:count,0]+=1;target[count:,0]-=2
        d,_=displacement(p2,target,t2,q2,f2,radius=4.)
        np.testing.assert_allclose(d[:len(q),0],1,atol=1e-10)
        np.testing.assert_allclose(d[len(q):,0],-2,atol=1e-10)

    def test_shared_addresses_are_deterministic(self):
        p,t,f,q=fixture();d,_=displacement(p,p+[1,2,3],t,np.r_[q[:3],q[:3]],np.r_[f[:3],f[:3]],radius=4.)
        np.testing.assert_array_equal(d[:3],d[3:])

    def test_sparse_near_planar_support_stays_bounded(self):
        p,t,f,q=fixture();p*=20;q=p[t].mean(1);target=p.copy();target[:,2]+=.1*np.sin(np.arange(len(p)))
        d,report=displacement(p,target,t,q,f,radius=3.)
        self.assertTrue(np.isfinite(d).all())
        self.assertLess(np.linalg.norm(d,axis=1).max(),.2)
        self.assertGreaterEqual(report['minimumSamples'],12)

    def test_shared_triangle_edge_has_one_field_value(self):
        p,t,_,_=fixture();edges={}
        for f,tri in enumerate(t):
            for i,j in [[0,1],[1,2],[2,0]]:edges.setdefault(tuple(sorted(tri[[i,j]])),[]).append((f,i,j))
        face=[];bary=[]
        for hits in edges.values():
            if len(hits)!=2:continue
            for f,i,j in hits:
                face.append(f);b=np.zeros(3);b[[i,j]]=.5;bary.append(b)
        face=np.array(face);bary=np.array(bary);q=np.einsum('ni,nij->nj',bary,p[t[face]])
        target=p.copy();target[:,2]+=.3*np.sin(p[:,0]*.7)*np.cos(p[:,1]*.5)
        d,_=displacement(p,target,t,q,face,radius=4.,bary=bary)
        np.testing.assert_allclose(d[::2],d[1::2],atol=1e-10)


if __name__=='__main__':unittest.main()
