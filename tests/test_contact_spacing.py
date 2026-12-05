import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'runtime/refit'))
from garment_contact_contours import contact_spacing
from garment_boundary_spacing import project


class ContactSpacing(unittest.TestCase):
    def test_later_spacing_cannot_pull_a_verified_contour_apart(self):
        rest=np.array([[-1.,0.,1.],[1.,0.,1.],[0.,1.,.1],[0.,1.,.11]])
        t=np.array([[0,2,1],[0,3,1]]);candidate=rest.copy();candidate[2,2]=-.1;candidate[3,2]=.6
        policy=dict(pairs=[dict(skinVertex=[0,2,1],skinParameter=[0.,.5,1.],clothVertex=[0,3,1],clothParameter=[0.,.5,1.])])
        spacing=dict(vertices=np.array([[3,0,1,1]]),weights=np.array([[1.,-.5,-.5,0.]]),offset=np.array([rest[3]-.5*(rest[0]+rest[1])]))
        fixed=np.array([True,True,False,False]);before=rest.copy()
        coupled,evidence=contact_spacing(rest,policy,spacing)
        q,report=project(rest,t,candidate,coupled,fixed,tolerance_mm=1e-6)
        np.testing.assert_array_equal(q[:2],before[:2])
        np.testing.assert_allclose(q[2]-q[3],rest[2]-rest[3],atol=1e-6)
        self.assertGreater(q[2,2],.0999);self.assertEqual(evidence['pairedSamples'],1)
        self.assertFalse(evidence['geometryDomainsWelded'])

    def test_shared_indices_add_no_redundant_zero_constraint(self):
        empty=dict(vertices=np.empty((0,4),int),weights=np.empty((0,4)),offset=np.empty((0,3)))
        p=np.zeros((2,3));policy=dict(pairs=[dict(skinVertex=[0,1],skinParameter=[0.,1.],clothVertex=[0,1],clothParameter=[0.,1.])])
        result,report=contact_spacing(p,policy,empty)
        self.assertIs(result,empty);self.assertEqual(report['pairedSamples'],0)


if __name__=='__main__':unittest.main()
