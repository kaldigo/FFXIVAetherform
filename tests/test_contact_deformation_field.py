import unittest
import numpy as np
from garment_boundary_spacing import rotated_offsets,project

class ContactDeformationField(unittest.TestCase):
    def test_repeated_contact_rows_do_not_bias_the_body_field(self):
        p=np.array([[0.,0,0],[1,0,0],[2,0,0],[0,0,.1],[1,0,.1],[2,0,.1]])
        v=np.array([[0,3,3,3],[1,4,4,4],[2,5,5,5],[1,3,5,5]])
        w=np.array([[1.,-1,0,0]]*3+[[1,-.5,-.5,0]])
        r=np.tile(np.eye(3),(6,1,1));fixed=np.array([True]*3+[False]*3);target=p.copy();target[1,1]=.2
        a=rotated_offsets(p,dict(vertices=v,weights=w),r,fixed,target)
        b=rotated_offsets(p,dict(vertices=np.r_[v,np.repeat(v[-1:],20,axis=0)],weights=np.r_[w,np.repeat(w[-1:],20,axis=0)]),r,fixed,target)
        np.testing.assert_array_equal(a,b[:len(a)])

    def test_curved_exact_skin_controls_do_not_impose_rigid_contact_cycle(self):
        p=np.array([[0.,0,0],[1,0,0],[2,0,0],[0,0,.1],[1,0,.1],[2,0,.1]])
        v=np.array([[0,3,3,3],[1,4,4,4],[2,5,5,5],[1,3,5,5]])
        w=np.array([[1.,-1,0,0]]*3+[[1,-.5,-.5,0]])
        contacts=dict(vertices=v,weights=w,offset=np.einsum('ni,nij->nj',w,p[v]))
        fixed=np.array([True]*3+[False]*3);target=p.copy();target[1,1]=.2
        r=np.tile(np.eye(3),(len(p),1,1));desired=rotated_offsets(p,contacts,r,fixed,target)
        t=np.array([[0,1,3],[1,4,3],[1,2,4],[2,5,4]])
        q,report=project(p,t,target,contacts,fixed,desired)
        np.testing.assert_array_equal(q[fixed],target[fixed])
        self.assertLess(report['maximumSpacingErrorMm'],.002)
        # Each exact point pair keeps its physical normal separation. The
        # redundant chord row may follow the body's new non-rigid bend.
        np.testing.assert_allclose(desired[:3,2],-.1,atol=1e-12)

    def test_unanchored_family_keeps_existing_offsets(self):
        p=np.array([[0.,0,0],[1,0,.1],[2,0,.2]])
        contacts=dict(vertices=np.array([[0,1,1,1],[1,2,2,2]]),weights=np.array([[1.,-1,0,0]]*2))
        r=np.tile(np.eye(3),(3,1,1))
        np.testing.assert_array_equal(rotated_offsets(p,contacts,r),rotated_offsets(p,contacts,r,np.zeros(3,bool),p+10))
