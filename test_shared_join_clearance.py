"""Joined curved surfaces must not acquire artificial layer thickness."""
import unittest
import numpy as np
from reconstruction_layers import shared_join_samples,witnesses
from test_reconstruction_layers import fixture


def cylinder(split_identity=False):
    # One continuous inward-facing cylinder with skin/cloth half-domains.
    # A skin point's closest cloth point can lie on the shared seam. Its
    # normal projection is positive despite there being no layer separation.
    count=16
    theta=np.arange(count)*2*np.pi/count
    p=np.array([[np.sin(a),y,np.cos(a)] for y in [0.,1.] for a in theta])
    t=[];skin=[]
    for i in range(count):
        j=(i+1)%count
        t.extend([[i,i+count,j],[j,i+count,j+count]])
        skin.extend([i<count//2]*2)
    t=np.asarray(t);skin=np.asarray(skin)
    if split_identity:
        ids=np.unique(t[~skin]);replacement=np.arange(len(p));replacement[ids]=np.arange(len(p),len(p)+len(ids))
        t[~skin]=replacement[t[~skin]];p=np.r_[p,p[ids]]
    return p,t,skin


class SharedJoinClearanceTests(unittest.TestCase):
    def test_continuous_curved_join_has_no_layer_constraints(self):
        p,t,skin=cylinder()
        w=witnesses(p,t,skin,8.)
        self.assertEqual(len(w['sourceGapMm']),0)

    def test_coincident_distinct_domains_are_not_filtered_as_welded(self):
        p,t,skin=cylinder(split_identity=True)
        w=witnesses(p,t,skin,8.)
        self.assertGreater(len(w['sourceGapMm']),0)

    def test_real_separate_layer_constraints_remain(self):
        p,t,_,skin,*_=fixture()
        w=witnesses(p,t,skin,8.)
        self.assertGreater(len(w['sourceGapMm']),0)
        np.testing.assert_allclose(w['sourceGapMm'],1.)

    def test_shared_corners_do_not_make_a_face_interior_a_join(self):
        t=np.array([[0,1,2],[1,0,3],[1,2,3],[2,0,3]])
        on_join=shared_join_samples(t,np.array([True,False,False,False]))
        result=on_join(np.array([0,0,1,1]),np.array([[.5,.5,0],[1/3]*3,[.5,.5,0],[1/3]*3]))
        np.testing.assert_array_equal(result,[True,False,True,False])


if __name__=='__main__':unittest.main()
