import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from movement_conversion import simplex,relative_target,fit,pack,pack_authored,orientation_guard


class MovementTests(unittest.TestCase):
    def test_interpolated_weights_are_packed_before_owned_lanes_are_locked(self):
        raw=np.array([[.2,.2,.2,.2,.1,.1],[51/255,70/255,134/255,0,0,0]])
        out,report=pack_authored(raw,np.array([4,4]),np.array([False,True]))
        np.testing.assert_allclose(out.sum(1),1);np.testing.assert_array_equal(out[1],raw[1])
        self.assertTrue(np.all(np.count_nonzero(out,axis=1)<=4))
        np.testing.assert_array_equal(out*255,np.rint(out*255))
        owned=np.array([True,True,True,True,False,False]);packed=pack(out,owned,np.array([4,4]))
        np.testing.assert_array_equal(packed,out);self.assertAlmostEqual(report['maximumDiscardedInfluenceMass'],.2)

    def test_unrepresentable_native_authored_weights_are_not_silently_pruned(self):
        with self.assertRaises(ValueError):pack_authored(np.array([[.2]*5]),np.array([4]),np.array([True]))
    def test_common_rigid_motion_and_rest(self):
        rng=np.random.default_rng(281);n=8;p=rng.normal(size=(n,3))*100;src=p+5;old=p-8;new=p-2
        r=Rotation.from_euler('xyz',[23,-12,35],degrees=True).as_matrix();rr=np.repeat(r[None],n,axis=0);eye=np.repeat(np.eye(3)[None],n,axis=0);tr=np.array([3,-8,12])
        move=lambda v:v@r.T+tr
        result=relative_target(p,old,new,src,move(src),move(old),move(new),rr,rr,eye)
        np.testing.assert_allclose(result,move(p),atol=1e-11)
        result=relative_target(p,old,new,src,src,old,new,eye,eye,rr)
        np.testing.assert_allclose(result,p,atol=1e-11)

    def test_owned_mass_capacity_and_packing(self):
        w=np.array([[.2,.2,.2,.2,.2],[.1,.2,.3,.2,.2]])
        own=np.array([False,False,False,False,True]);out=pack(w,own,np.array([3,4]))
        np.testing.assert_array_equal(out[:,own],np.rint(w[:,own]*255)/255)
        np.testing.assert_allclose(out.sum(1),1,atol=1e-12)
        self.assertTrue(np.all(np.count_nonzero(out,axis=1)<=[3,4]))

    def test_pose_fit_reaches_representable_target_and_holds_frozen(self):
        rng=np.random.default_rng(1);feat=rng.normal(size=(5,4,3,3))*20
        authored=np.tile([1.,0,0],(4,1));wanted=np.tile([0.,1,0],(4,1));wanted[3]=authored[3]
        target=np.einsum('knbi,nb->kni',feat,wanted)
        out,_=fit(feat,target,authored,np.zeros(3,bool),np.full(4,3),np.array([[0,1],[1,2],[2,3]]),np.array([False,False,False,True]),prior=0,coupling=0)
        np.testing.assert_allclose(out,wanted,atol=1/255)

    def test_masked_simplex_with_zero_body_mass(self):
        x=np.array([[4.,-2,1],[1.,2,3]]);allowed=np.array([[True,False,True],[False,False,False]])
        out=simplex(x,np.array([.6,0]),allowed)
        np.testing.assert_allclose(out.sum(1),[.6,0]);self.assertEqual(out[0,1],0)

    def test_guard_repairs_representable_fold_after_byte_packing(self):
        p=np.array([[0.,0,0],[1.,0,0],[0.,1,0]]);t=np.array([[0,1,2]])
        feat=np.zeros((1,3,2,3));feat[0,2,1,1]=-2
        w=np.array([[.5,.5],[.5,.5],[.1,.9]])
        matrices=np.tile(np.eye(3),(1,2,1,1))
        out,_=orientation_guard(p,t,feat,matrices,w,np.zeros(2,bool),np.full(3,2),np.array([True,True,False]),sweeps=30)
        q=p+np.einsum('nbi,nb->ni',feat[0],out)
        self.assertGreater(np.cross(q[1]-q[0],q[2]-q[0])[2],0)
        np.testing.assert_allclose(out.sum(1),1,atol=1e-12)
        np.testing.assert_allclose(out*255,np.rint(out*255),atol=1e-10)
        np.testing.assert_array_equal(out[:2],pack(w[:2],np.zeros(2,bool),np.full(2,2)))

    def test_pose_fit_cannot_recruit_unrelated_bone(self):
        feat=np.zeros((2,2,3,3));feat[:,:,1,0]=1;feat[:,:,2,0]=10
        authored=np.tile([1.,0,0],(2,1));target=np.zeros((2,2,3));target[:,:,0]=5
        out,_=fit(feat,target,authored,np.zeros(3,bool),np.full(2,3),np.array([[0,1]]),np.zeros(2,bool),coupling=0,prior=0,eligible=np.tile([True,True,False],(2,1)))
        np.testing.assert_array_equal(out[:,2],0)
        np.testing.assert_array_equal(out[:,1],1)


if __name__=='__main__':unittest.main()
