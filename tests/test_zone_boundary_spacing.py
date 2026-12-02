"""Close construction boundaries retain spacing without welding separate sheets."""
import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'runtime/refit'))
from garment_boundary_spacing import detect,project,segment_parameters,height_rows,vector_rows

class BoundarySpacing(unittest.TestCase):
    def strips(self,gap=.2):
        p=np.array([[0.,0,0],[10,0,0],[0,5,0],[0,0,gap],[10,0,gap],[0,-5,gap]])
        return p,np.array([[0,1,2],[3,5,4]])

    def test_continuous_edges_detect_contact_between_native_samples(self):
        u,v,d=segment_parameters(np.array([[0.,0,0]]),np.array([[10.,0,0]]),np.array([[5.,-5,.1]]),np.array([[5.,5,.1]]))
        np.testing.assert_allclose([u[0],v[0],d[0]],[.5,.5,.1])

    def test_close_boundaries_are_detected_but_distant_and_coincident_sheets_are_not_joined(self):
        p,t=self.strips();c=detect(p,t,np.ones(2,bool));self.assertGreater(len(c['vertices']),0)
        for gap in [0.,3.]:
            p,t=self.strips(gap);self.assertEqual(len(detect(p,t,np.ones(2,bool))['vertices']),0)

    def test_projection_preserves_pins_and_the_existing_nonzero_gap(self):
        p,t=self.strips();c=detect(p,t,np.ones(2,bool));q=p.copy();q[3:,2]+=3;fixed=np.array([True]*3+[False]*3)
        result,report=project(p,t,q,c,fixed)
        np.testing.assert_array_equal(result[:3],p[:3]);self.assertLess(report['maximumSpacingErrorMm'],.002)
        actual=np.einsum('ni,nij->nj',c['weights'],result[c['vertices']]);np.testing.assert_allclose(actual,c['offset'],atol=.002)

    def test_conflicting_immutable_controls_are_reported(self):
        p,t=self.strips();c=detect(p,t,np.ones(2,bool));q=p.copy();q[3:,2]+=3
        with self.assertRaisesRegex(ValueError,'immutable'):project(p,t,q,c,np.ones(6,bool))

    def test_scalar_and_vector_rows_match_actual_contact_motion(self):
        p,t=self.strips();c=detect(p,t,np.ones(2,bool));direction=np.tile([0.,0,1],(6,1));height=np.arange(6)*.3
        A,r=height_rows(c,p,direction);B,s=vector_rows(c,p);delta=height[:,None]*direction
        actual=np.einsum('ni,nij->nj',c['weights'],(p+delta)[c['vertices']])-c['offset']
        np.testing.assert_allclose(A@height-r,actual.reshape(-1),atol=1e-10)
        np.testing.assert_allclose(B@delta.ravel()-s,actual.reshape(-1),atol=1e-10)

    def test_coupled_clearance_keeps_existing_cloth_contact_spacing(self):
        from reconstruction_layers import constrain,gaps
        plane=np.array([[0.,0,0],[10,0,0],[0,10,0]]);p=np.r_[plane,plane+[0,0,1],plane+[0,0,1.2]];t=np.arange(9).reshape(3,3)
        q=p.copy();q[3:,2]-=2.;fixed=np.array([True]*3+[False]*6)
        contact=dict(vertices=np.array([[3,6,6,6]]),weights=np.array([[1.,-1,0,0]]),offset=np.array([[0.,0,-.2]]))
        witness=dict(skinFace=np.array([0]),skinBary=np.full((1,3),1/3),clothFace=np.array([1]),clothBary=np.full((1,3),1/3),normal=np.array([[0.,0,1]]),sourceGapMm=np.array([1.]))
        result,w,report=constrain(p,t,q,np.array([True,False,False]),fixed,np.tile([0.,0,1],(9,1)),witness_data=witness,spacing=contact)
        np.testing.assert_array_equal(result[:3],p[:3]);self.assertGreaterEqual(gaps(result,t,w)[0],1-2e-4)
        np.testing.assert_allclose(result[3]-result[6],[0,0,-.2],atol=.002)

if __name__=='__main__':unittest.main()
