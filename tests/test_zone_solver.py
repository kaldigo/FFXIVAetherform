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
from zone_layers import layer_rows,hard_controls
from zone_cloth_contacts import cloth_contacts
from zone_shell_coherence import detect as detect_shells,conform as conform_shells
from zone_layer_crossings import separation_rows
from mesh_crossings import crossing_pairs
from zone_support_symmetry import support_pairs
from zone_layer_quadratic import quadratic
from scipy.sparse import eye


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
        candidate,audit=enforce_layers(p,t,q,q,R,fixed,report,graph)
        self.assertFalse(audit['accepted']);self.assertGreater(audit['protectedConflicts'],0)
        np.testing.assert_array_equal(candidate,q)

    def test_narrow_support_does_not_roll_a_long_free_panel(self):
        p=np.array([[-10.,0,0],[10,0,0],[-10,1,.01],[10,1,.01],[-10,800,0],[10,800,0]])
        t=np.array([[0,1,2],[1,3,2],[2,3,4],[3,5,4]]);known=np.array([True]*4+[False]*2);seed=p.copy();seed[2:4,2]+=.5
        q=guided_patch(p,t,seed,known,np.tile(np.eye(3),(6,1,1)))
        np.testing.assert_array_equal(q[known],seed[known])
        self.assertLess(float(np.linalg.norm(q[4:]-p[4:],axis=1).max()),2.)

    def test_hanging_panels_do_not_inherit_different_local_body_normal_tilts(self):
        p=np.array([[-200.,800,0],[200,800,0],[-200,900,0],[200,900,0],[40,800,20],[100,800,20],[40,0,20],[100,0,20],[-100,800,20],[-40,800,20],[-100,0,20],[-40,0,20]])
        t=np.array([[0,1,2],[1,3,2],[4,5,6],[5,7,6],[8,9,10],[9,11,10]])
        initial=p.copy();initial[:4,0]*=1.1;initial[4:8,0]+=7;initial[8:,0]-=7
        rotations=np.tile(np.eye(3),(12,1,1))
        for ids,angle in [(slice(4,8),.2),(slice(8,12),-.08)]:
            c,s=np.cos(angle),np.sin(angle);rotations[ids]=[[c,-s,0],[s,c,0],[0,0,1]]
        report=dict(zones=[dict(model='body-relative',models={}),dict(model='supported-sheet',models={}),dict(model='supported-sheet',models={})])
        graph=dict(faceZone=np.array([0,0,1,1,2,2]),order=[0,1,2],roots={0:np.array([],int),1:np.array([4,5]),2:np.array([8,9])})
        result,_=solve(p,t,initial,rotations,np.zeros(12,bool),report,graph)
        np.testing.assert_allclose(result,initial,atol=1e-8)
        asymmetric=initial.copy();asymmetric[4:8,0]=p[4:8,0]+8;asymmetric[8:,0]=p[8:,0]-4
        graph['pairedSupports']=[dict(zones=[1,2])];report['symmetry']=dict(planeNormal=[1.,0,0])
        paired,_=solve(p,t,asymmetric,rotations,np.zeros(12,bool),report,graph)
        np.testing.assert_array_equal(paired[[4,5,8,9]],asymmetric[[4,5,8,9]])
        # Two 800 mm cells intentionally make a coarse extension test. The
        # free-end driver should agree within 0.01 mm, not inherit the 4 mm bias.
        np.testing.assert_allclose(paired[[6,7],0]-p[[6,7],0],6.,atol=.01)
        np.testing.assert_allclose(paired[[10,11],0]-p[[10,11],0],-6.,atol=.01)
        R=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);shift=np.array([7.,2,5])
        posed,_=solve(p,t,asymmetric@R.T+shift,R@rotations,np.zeros(12,bool),report,graph)
        np.testing.assert_allclose(posed,paired@R.T+shift,atol=1e-7)
        mesh=dict(sourcePosition=p[t],sourceWeights=np.ones((6,3,1)),sourceMesh=np.repeat(np.arange(3),2),sourceMaterial=np.zeros(6,int),boneNames=np.array(['body']))
        report['symmetry']['planeOrigin']=[0.,0,0]
        for i,z in enumerate(report['zones']):z.update(id=i,sheet=i,sourceFaces=[2*i,2*i+1])
        self.assertEqual(support_pairs(mesh,report)[0]['zones'],[1,2])
        mesh['sourcePosition'][4:,:,0]-=100
        self.assertEqual(support_pairs(mesh,report),[])

    def test_layer_order_does_not_require_a_carrier_and_handles_reversed_normals(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[40,40,0],[0,0,20],[40,0,20],[0,40,20],[40,40,20]])
        t=np.array([[0,1,2],[1,3,2],[4,6,5],[5,6,7]])
        report=dict(zones=[dict(model='supported-sheet',sheet=0),dict(model='supported-sheet',sheet=1)])
        labels=np.array([0,0,1,1]);mesh=dict(position=p,triangles=t)
        contacts=cloth_contacts(mesh,labels,report)
        self.assertGreater(len(contacts['childFace']),0)
        q=p.copy();q[4:,2]=-2
        C,bound,kinds=layer_rows(p,t,q,labels,report,np.zeros(4,bool),cloth=contacts)
        self.assertTrue(np.all(bound==.01));self.assertLess(float((C@q.ravel()).min()),-1.)
        fixed=np.array([True]*4+[False]*4);graph=dict(faceZone=labels,roots={0:np.array([],int),1:np.array([],int)})
        result,audit=enforce_layers(p,t,q,q,np.tile(np.eye(3),(8,1,1)),fixed,report,graph,cloth=contacts)
        self.assertTrue(audit['accepted']);np.testing.assert_array_equal(result[:4],q[:4])
        self.assertGreaterEqual(float(result[4:,2].min()),-1e-3)
        outside=q.copy();outside[4:,0]+=100
        self.assertIsNone(layer_rows(p,t,outside,labels,report,np.zeros(4,bool),cloth=contacts))

    def test_opposite_shell_sides_keep_source_offsets_and_protected_controls(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[40,40,0],[0,0,.3],[40,0,.3],[0,40,.3],[40,40,.3]])
        t=np.array([[0,1,2],[1,3,2],[4,6,5],[5,6,7]]);labels=np.array([0,0,1,1])
        report=dict(zones=[dict(model='supported-sheet',sheet=0,areaMm2=1600),dict(model='supported-sheet',sheet=1,areaMm2=1600)])
        pairs,evidence=detect_shells(dict(position=p,triangles=t),labels,report)
        self.assertEqual(len(pairs),4);self.assertEqual(evidence[0]['coverage'],[1.,1.])
        q=p.copy();q[4:,2]+=10;fixed=np.array([True]*4+[False]*4);before=q.copy()
        result,audit=conform_shells(p,q,np.tile(np.eye(3),(8,1,1)),pairs,fixed)
        np.testing.assert_allclose(result,p,atol=1e-12);np.testing.assert_array_equal(q,before)
        self.assertFalse(audit['geometryWelded'])
        contacts=cloth_contacts(dict(position=p,triangles=t),labels,report,paired_sheets=[e['sheets'] for e in evidence]);self.assertEqual(len(contacts['childFace']),0)
        report['zones'][1]['areaMm2']=16000
        unrelated,_=detect_shells(dict(position=p,triangles=t),labels,report);self.assertEqual(len(unrelated),0)

    def test_triangle_separation_resolves_crossing_between_native_samples(self):
        p=np.array([[0.,0,0],[40,0,0],[0,40,0],[2,2,20],[30,2,20],[2,30,20]])
        t=np.array([[0,1,2],[3,4,5]]);q=p.copy();q[3:,2]=[-2,2,2]
        self.assertEqual(len(crossing_pairs(q[t],q[t],self_faces=t)),1)
        data,audit=separation_rows(p,q,t,np.array([[0,1]]));self.assertEqual(audit['sourceOrderedPairs'],1)
        graph=dict(faceZone=np.array([0,1]),roots={0:np.array([],int),1:np.array([],int)})
        report=dict(zones=[dict(model='supported-sheet'),dict(model='supported-sheet')]);fixed=np.array([True]*3+[False]*3)
        result,layer=enforce_layers(p,t,q,q,np.tile(np.eye(3),(6,1,1)),fixed,report,graph,separation=data)
        self.assertTrue(layer['accepted']);np.testing.assert_array_equal(result[:3],q[:3]);self.assertEqual(len(crossing_pairs(result[t],result[t],self_faces=t)),0)

    def test_bounded_layer_solve_retains_finite_progress_for_the_final_audit(self):
        state={};x,_,_,_=quadratic(eye(2),eye(2),np.array([1.,2.]),1e-12,1,state)
        self.assertFalse(state['converged']);self.assertTrue(np.isfinite(x).all());self.assertTrue((x>0).all())
        self.assertGreater(state['retainedViolation'],0.)

    def test_support_hypothesis_is_not_a_hard_fastening_but_body_join_is(self):
        t=np.array([[0,1,2],[2,3,4]]);report=dict(zones=[dict(model='supported-sheet'),dict(model='body-relative')])
        mask=hard_controls(t,np.array([0,1]),report,np.zeros(5,bool))
        np.testing.assert_array_equal(mask,[False,False,True,True,True])


if __name__=='__main__':unittest.main()
