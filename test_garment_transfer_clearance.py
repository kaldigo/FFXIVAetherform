import unittest
import numpy as np
from test_reconstruction_layers import fixture
from garment_transfer_clearance import prepare,enforce,pack,unpack
from reconstruction_layers import gaps


class TransferClearanceTests(unittest.TestCase):
    def test_solved_free_layers_can_be_frozen_by_the_next_stage(self):
        p,t,_,skin,_,direction,w=fixture();q=p.copy();q[25:,2]-=2.
        result,report=enforce(p,t,q,w,direction,np.zeros(len(p),bool))
        self.assertLessEqual((w['sourceGapMm']-gaps(result,t,w)).max(),1e-4)
        frozen,second=enforce(p,t,result,w,direction,np.ones(len(p),bool))
        np.testing.assert_array_equal(frozen,result);self.assertEqual(second['iterations'],0)

    def test_contact_without_a_releasable_skin_band_remains_a_noop(self):
        from garment_transfer_clearance import enforce_contact
        p,t,_,skin,_,direction,w=fixture()
        result,report=enforce_contact(p,t,p,w,direction,np.ones(len(p),bool),np.zeros(len(p),bool),[],np.flatnonzero(skin))
        np.testing.assert_array_equal(result,p)
        self.assertEqual(report['jointContactControls']['releasedSkinTransitionVertices'],0)

    def test_joint_contact_controls_keep_cloth_and_outside_skin_exact(self):
        from garment_transfer_clearance import enforce_contact
        p,t,_,skin,_,direction,w=fixture();inside=np.array([6,7,8,11,12,13,16,17,18])
        q=p.copy();q[inside+25,2]-=.2;before=q.copy();original_budget=w['sourceGapMm'].copy()
        contact=np.zeros(len(p),bool);contact[inside+25]=True
        result,report=enforce_contact(p,t,q,w,direction,np.ones(len(p),bool),contact,inside,np.flatnonzero(skin))
        np.testing.assert_array_equal(result[25:],q[25:])
        np.testing.assert_array_equal(result[np.setdiff1d(np.arange(25),inside)],q[np.setdiff1d(np.arange(25),inside)])
        np.testing.assert_array_equal(q,before);np.testing.assert_array_equal(w['sourceGapMm'],original_budget)
        self.assertLess((w['sourceGapMm']-gaps(result,t,w)).max(),2e-4)
        self.assertEqual(report['jointContactControls']['fixedOutsideTransitionMovementMm'],0.)

    def test_smoothed_cloth_recovers_clearance_without_moving_skin(self):
        p,t,_,skin,_,direction,w=fixture();q=p.copy();q[25:,2]-=1.5
        fixed=np.r_[np.ones(25,bool),np.zeros(25,bool)]
        result,report=enforce(p,t,q,w,direction,fixed)
        np.testing.assert_array_equal(result[:25],q[:25])
        np.testing.assert_allclose(result[:, :2],p[:, :2],atol=1e-10)
        self.assertGreaterEqual(gaps(result,t,w).min(),1.-2e-4)
        # A uniform planar sleeve stays planar under the smoothing objective.
        self.assertLess(np.ptp(result[25:,2]),2e-4)
        self.assertGreater(report['maximumDeficitBeforeMm'],1.)

    def test_clear_fit_is_exact_noop(self):
        p,t,_,skin,_,d,w=fixture();fixed=np.r_[np.ones(25,bool),np.zeros(25,bool)]
        result,report=enforce(p,t,p,w,d,fixed)
        np.testing.assert_array_equal(result,p);self.assertEqual(report['iterations'],0)

    def test_fixed_conflict_is_not_hidden(self):
        p,t,_,skin,_,d,w=fixture();q=p.copy();q[25:,2]-=2
        with self.assertRaisesRegex(ValueError,'conflicts with fixed'):
            enforce(p,t,q,w,d,np.ones(len(p),bool))

    def test_analysis_preparation_and_serialization(self):
        p,t,_,skin,_,_,_=fixture();binding=dict(bodyRotation=np.tile(np.eye(3),(len(p),1,1)),sourceAnchor=p,targetAnchor=p,uvBackedVertex=np.zeros(len(p),bool))
        prepared=prepare(p,t,dict(skinFace=np.flatnonzero(skin).tolist()),binding)
        w,d,fixed=unpack(pack(prepared))
        self.assertTrue(fixed[:25].all());self.assertFalse(fixed[25:].any())
        np.testing.assert_allclose(w['normal'],np.tile([0,0,1],(len(w['normal']),1)))
        self.assertTrue(np.all(w['sourceGapMm']>0))

    def test_no_skin_and_legacy_attachments_are_noop(self):
        p,t,*_=fixture()
        self.assertIsNone(prepare(p,t,dict(skinFace=[]),{}))
        self.assertIsNone(unpack({}));self.assertEqual(pack(None),{})

    def test_disconnected_unrelated_cloth_does_not_move(self):
        p,t,_,skin,_,d,w=fixture()
        p=np.r_[p,[[20.,0,4],[21,0,4],[20,1,4]]];t=np.r_[t,[[50,51,52]]]
        d=np.r_[d,[[0.,0,1]]*3];fixed=np.r_[np.ones(25,bool),np.zeros(28,bool)]
        q=p.copy();q[25:50,2]-=1.5
        result,_=enforce(p,t,q,w,d,fixed)
        np.testing.assert_array_equal(result[50:],q[50:])

    def test_clearance_solve_rotates_with_the_mesh(self):
        p,t,_,skin,_,d,w=fixture();q=p.copy();q[25:,2]-=1.5
        fixed=np.r_[np.ones(25,bool),np.zeros(25,bool)]
        result,_=enforce(p,t,q,w,d,fixed)
        angle=.7;R=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        rotated=dict(w);rotated['normal']=w['normal']@R.T
        other,_=enforce(p@R.T,t,q@R.T,rotated,d@R.T,fixed)
        np.testing.assert_allclose(other,result@R.T,atol=3e-4)


if __name__=='__main__':unittest.main()
