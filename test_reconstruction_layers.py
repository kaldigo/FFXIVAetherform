"""Coupled source clearance must not turn into a global garment lift."""
import unittest
import numpy as np
from reconstruction_layers import constrain,gaps,samples


def fixture():
    p=np.array([[x,y,0.] for y in range(5) for x in range(5)],float);t=[]
    for j in range(4):
        for i in range(4):
            a=5*j+i;t.extend([[a,a+1,a+5],[a+1,a+6,a+5]])
    t=np.array(t);flat=np.r_[p,p+[0,0,1]];tri=np.r_[t,t+25]
    candidate=flat.copy();interior=np.array([6,7,8,11,12,13,16,17,18]);candidate[interior,2]+=.8;candidate[interior+25,2]-=.8
    fixed=np.ones(50,bool);fixed[interior]=False;fixed[interior+25]=False
    sf=np.array([np.flatnonzero((t==i).any(1))[0] for i in range(25)])
    b=np.array([np.eye(3)[np.flatnonzero(t[f]==i)[0]] for i,f in enumerate(sf)])
    w=dict(skinFace=sf,skinBary=b,clothFace=sf+32,clothBary=b,normal=np.tile([0.,0,1.],(25,1)),sourceGapMm=np.ones(25))
    return flat,tri,candidate,np.r_[np.ones(32,bool),np.zeros(32,bool)],fixed,np.tile([0.,0,1.],(50,1)),w


class LayerReconstructionTests(unittest.TestCase):
    def test_joint_solve_recovers_source_gap_and_keeps_controls_exact(self):
        flat,t,p,skin,fixed,d,w=fixture()
        q,_,report=constrain(flat,t,p,skin,fixed,d,witness_data=w,tolerance=2e-5)
        np.testing.assert_array_equal(q[fixed],p[fixed])
        self.assertGreaterEqual(gaps(q,t,w).min(),1.-4e-5)
        self.assertLess(report['maximumClearanceDeficitMm'],4e-5)
        # Both layers participate; higher cloth fidelity preserves more detail.
        self.assertLess(q[12,2],p[12,2]);self.assertGreater(q[37,2],p[37,2])
        self.assertLess(abs(q[37,2]-p[37,2]),abs(q[12,2]-p[12,2]))

    def test_clear_reconstruction_is_exact_noop(self):
        flat,t,p,skin,fixed,d,w=fixture()
        q,_,report=constrain(flat,t,flat,skin,fixed,d,witness_data=w)
        np.testing.assert_array_equal(q,flat);self.assertEqual(report['iterations'],0)

    def test_fixed_control_conflict_is_rejected(self):
        flat,t,p,skin,fixed,d,w=fixture()
        with self.assertRaisesRegex(ValueError,'conflict with fixed'):
            constrain(flat,t,p,skin,np.ones(50,bool),d,witness_data=w)

    def test_coincident_distinct_sheets_keep_distinct_samples(self):
        face,bary=samples(np.array([[0,1,2],[3,4,5]]))
        self.assertEqual(len(face),14)
        self.assertEqual(int((face==0).sum()),7)
        self.assertEqual(int((face==1).sum()),7)


if __name__=='__main__':unittest.main()
