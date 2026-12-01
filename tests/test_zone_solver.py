"""Geometry counterexamples for the experimental zone constraint solver."""
import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'tools/zone-analysis'),str(root/'runtime/refit')]
from zone_solve import carry,guided_patch,triangle_frames,solve,join_carried
from zone_constraints import compile_constraints
from zone_surfaces import Source
from zone_transitions import build_transitions
from zone_layers import enforce_layers


class ZoneSolver(unittest.TestCase):
    def test_carrier_transports_offset_under_common_rigid_motion(self):
        tri=np.array([[[0.,0,0],[40,0,0],[0,40,0]]]);p=np.array([[5.,8,3],[10,7,-2]])
        R=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);shift=np.array([4.,7,9])
        q,_,_=carry(p,tri,tri@R.T+shift)
        np.testing.assert_allclose(q,p@R.T+shift,atol=1e-10)

    def test_two_point_support_uses_rotation_prior(self):
        p=np.array([[0.,0,0],[30,0,0],[0,50,7],[30,50,7]]);t=np.array([[0,1,2],[1,3,2]])
        R=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);expected=p@R.T+[9,2,3]
        q=guided_patch(p,t,expected,np.array([True,True,False,False]),np.tile(R,(4,1,1)))
        np.testing.assert_allclose(q,expected,atol=1e-8)

    def test_missing_support_declines_instead_of_inventing_attachment(self):
        p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        with self.assertRaisesRegex(ValueError,'no driver'):guided_patch(p,np.array([[0,1,2]]),p,np.zeros(3,bool),np.tile(np.eye(3),(3,1,1)))

    def test_degenerate_carrier_declines(self):
        with self.assertRaisesRegex(ValueError,'Degenerate'):triangle_frames(np.zeros((1,3,3)))

    def test_carrier_boundary_correction_keeps_hard_controls(self):
        p=np.array([[0.,0,0],[30,0,0],[0,40,0],[30,40,0]])
        fixed=np.array([True,True,False,False]);seed=p.copy();seed[:2,2]=2
        q=join_carried(p,np.array([[0,1,2],[1,3,2]]),p,seed,fixed)
        np.testing.assert_array_equal(q[fixed],seed[fixed]);self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.any(q[~fixed,2]>0))

    def test_support_curve_includes_refined_edge_corners_without_reindexing(self):
        p=np.array([[0.,0,0],[30,0,0],[0,40,0]])
        s=Source(p,np.array([[0,1,2]]),np.ones((1,1)),np.zeros(1,int),np.zeros(1,int),np.zeros(1,bool),np.array(['cloth']),['body'])
        zones=dict(sourceHash='',zones=[dict(id=0,sourceFaces=[0],areaMm2=600,support=dict(vertices=[0,1],edges=[[0,1]]))])
        mesh=dict(position=np.r_[p,[[15,0,0]]],triangles=np.array([[0,3,2],[3,1,2]]),sourceFace=np.array([0,0]),sourceBarycentric=np.array([[[1,0,0],[.5,.5,0],[0,0,1]],[[.5,.5,0],[0,1,0],[0,0,1]]]))
        out,graph,_=compile_constraints(s,zones,mesh)
        np.testing.assert_array_equal(out['triangles'],mesh['triangles']);self.assertEqual(set(graph['roots'][0]),{0,1,3})
        mesh['sourceBarycentric'][0,0,0]=.8
        with self.assertRaisesRegex(ValueError,'barycentric'):compile_constraints(s,zones,mesh)

    def test_carried_supported_sheet_gets_a_transition_band(self):
        p=np.array([[0.,0,0],[30,0,0],[0,40,0],[30,40,0]]);t=np.array([[0,1,2],[1,3,2]])
        s=Source(p,t,np.ones((2,1)),np.zeros(2,int),np.arange(2)*3,np.zeros(2,bool),np.array(['cloth']*2),['body'])
        bands,weights=build_transitions(s,dict(pairs=np.array([[0,1]]),edges=np.array([[1,2]])),np.array([0,1]),[dict(model='body-relative'),dict(model='carrier-relative',effectiveModel='supported-sheet')])
        self.assertEqual(len(bands),1);self.assertTrue(np.isfinite(weights).all())

    def test_positive_hard_join_can_keep_fitted_gap_but_penetration_declines(self):
        p=np.array([[0.,0,0],[20,0,0],[0,20,0],[2,2,1],[12,2,1],[2,12,1]])
        t=np.array([[0,1,2],[3,4,5]]);graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([],int)})
        report=dict(zones=[dict(model='skin'),dict(model='body-relative')]);fixed=np.ones(6,bool);R=np.tile(np.eye(3),(6,1,1))
        q=p.copy();q[3:,2]=.5
        result,_=enforce_layers(p,t,q,q,R,fixed,report,graph)
        np.testing.assert_array_equal(q,result)
        q[3:,2]=-1
        with self.assertRaisesRegex(ValueError,'protected witnesses'):enforce_layers(p,t,q,q,R,fixed,report,graph)


if __name__=='__main__':unittest.main()
