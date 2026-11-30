import unittest
import numpy as np
from garment_transfer_variation import trial


def fixture():
    p=np.array([[float(x)*2,float(y)*2,0.] for y in range(9) for x in range(9)])
    t=[]
    for y in range(8):
        for x in range(8):
            i=y*9+x;t.extend([[i,i+1,i+9],[i+1,i+10,i+9]])
    t=np.array(t);fixed=(p[:,0]==0)|(p[:,0]==16)|(p[:,1]==0)|(p[:,1]==16)
    a=dict(skinFace=list(range(len(t))),featureVertices=[],reconstructionProtectedVertices=[])
    return p,t,fixed,a,np.tile(np.eye(3),(len(p),1,1))


class TransferVariationTests(unittest.TestCase):
    def test_reduces_added_curvature_with_exact_pins_and_movement_cap(self):
        p,t,f,a,R=fixture();q=p.copy();q[:,2]=.3*np.exp(-((p[:,0]-8)**2+(p[:,1]-8)**2)/8);q[f]=p[f]
        result,d,r=trial(p,q,t,R,a,f,maximum_movement=.05)
        np.testing.assert_array_equal(result[f],q[f]);self.assertLessEqual(r['maximumMovementMm'],.050000001)
        self.assertLess(r['curvatureEnergyAfter'],r['curvatureEnergyBefore'])
        # The correction is parallel to the current normal, not a UV slide.
        self.assertLess(np.linalg.norm(np.cross(result-q,d['normal']),axis=1).max(),1e-12)

    def test_source_curvature_is_exact_noop_without_added_transfer(self):
        p,t,f,a,R=fixture();p[:,2]=np.exp(-((p[:,0]-8)**2)/10)
        result,_,r=trial(p,p,t,R,a,f)
        np.testing.assert_array_equal(result,p);self.assertEqual(r['maximumMovementMm'],0.)

    def test_clothing_and_material_join_remain_exact(self):
        p,t,f,a,R=fixture();a['skinFace']=list(range(len(t)//2));q=p.copy();q[:,2]=.2*np.sin(p[:,0])
        result,d,r=trial(p,q,t,R,a,f)
        clothing=np.unique(t[len(t)//2:]);np.testing.assert_array_equal(result[clothing],q[clothing])

    def test_invalid_lengths_rejected(self):
        p,t,f,a,R=fixture()
        with self.assertRaises(ValueError):trial(p,p,t,R,a,f,taper_mm=0)


if __name__=='__main__':unittest.main()
